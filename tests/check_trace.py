"""Checks that a recording agrees with the rules of the runtime.

Usage: check_trace.py RECORDING HARTS [--only-down HART]
       check_trace.py --run THREADS VLEN WEIGHTS <command that runs next_tokens>

With --only-down, this hart must run down tasks, and nothing else that can be limited.
With --run, runs a short text with and without recording first. The output must be the
same. If Babeltrace is installed, it must read the same events as tools/read_trace.py.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.dont_write_bytecode = True
import read_trace

TEXT = "9 30 126 194 115 120 166 97 53 24 146 10 165\n"  # a prompt of 9 tokens, then 3 more


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAILED: {message}")


def same_step(spans_of_harts, name):
    """All harts pass through the same lists and barriers, in the same order."""
    found = [[span for span in spans if span.name == name] for spans in spans_of_harts]
    check(len({len(spans) for spans in found}) == 1, f"harts have different numbers of {name}")
    check(found[0], f"no {name}")
    return list(zip(*found))


def check_barriers(spans_of_harts):
    steps = same_step(spans_of_harts, "barrier")
    for i, step in enumerate(steps):
        last_arrival = max(span.start for span in step)
        check(
            all(span.end >= last_arrival for span in step),
            f"a hart left barrier {i} before all had reached it",
        )
    return len(steps)


def check_list(number, runs, spans_of_harts):
    """One list of tasks. `runs` has the span of each hart's work on it."""
    where = f"list {number}"
    children = [
        [span for span in spans if span.parent is run] for run, spans in zip(runs, spans_of_harts)
    ]
    tasks = [span for spans in children for span in spans if span.name == "task"]
    counts = {run.values["tasks"] for run in runs}
    check(len(counts) == 1, f"{where}: harts see different lists")
    slices = defaultdict(list)
    for task in tasks:
        slices[task.values["index"]].append((task.values["slices"], task.values["slice"]))
    complete = all(
        sorted(found) == [(found[0][0], i) for i in range(found[0][0])] for found in slices.values()
    )
    check(
        complete and sorted(slices) == list(range(counts.pop())),
        f"{where}: tasks were left out or repeated",
    )

    gate_up_end = defaultdict(int)
    for task in tasks:
        if task.values["stage"] == 0:
            expert = task.values["expert"]
            gate_up_end[expert] = max(gate_up_end[expert], task.end)
    for task in tasks:
        if task.values["stage"] == 1:
            check(
                task.start >= gate_up_end[task.values["expert"]],
                f"{where}: a down task started before the gate and up tasks had ended",
            )
    return len(tasks)


def check_blocks(spans):
    blocks_of_task, first_slices = defaultdict(list), set()
    for span in spans:
        if span.name == "block":
            check(span.parent and span.parent.name == "task", "a block outside a task")
            blocks_of_task[id(span.parent)].append((span.values["offset"], span.values["bytes"]))
            first_slices |= {id(span.parent)} if span.parent.values["slice"] == 0 else set()
    check(len(blocks_of_task) == sum(span.name == "task" for span in spans), "a task has no blocks")
    for task, blocks in blocks_of_task.items():
        end = 0 if task in first_slices else min(blocks)[0]
        for offset, size in sorted(blocks):
            check(offset == end and size > 0, f"blocks don't cover the weights once: {blocks}")
            end += size


def check_rules(harts):
    spans_of_harts = [read_trace.nest(hart) for hart in harts]
    for hart, spans in zip(harts, spans_of_harts):
        check(hart.lost_events == 0, f"hart {hart.number} lost {hart.lost_events} events")
        check(all(span.end is not None for span in spans), "a span is still open")
        check_blocks(spans)
    barriers = check_barriers(spans_of_harts)
    runs = same_step(spans_of_harts, "run")
    tasks = sum(check_list(i, run, spans_of_harts) for i, run in enumerate(runs))
    same_step(spans_of_harts, "pass")
    print(f"{tasks} tasks in {len(runs)} lists and {barriers} barriers follow the rules")


def check_only_down(hart):
    spans = read_trace.nest(hart)
    stages = [span.values["stage"] for span in spans if span.name == "task"]
    check(stages and set(stages) == {1}, f"hart {hart.number} ran other tasks than down tasks")
    for span in spans:
        check(span.name != "head", f"hart {hart.number} worked on a head")
        if span.name in ("route", "merge", "normalize", "quantize", "store", "add_normalize"):
            amount = span.values.get("tokens", span.values.get("heads"))
            check(amount == 0, f"hart {hart.number} did a share of {span.name}")
    print(f"hart {hart.number} ran {len(stages)} down tasks and nothing else")


def check_babeltrace(harts, folder):
    if not shutil.which("babeltrace2"):
        print("Babeltrace is not installed, so the CTF trace was not read")
        return
    output = subprocess.run(
        ["babeltrace2", "--clock-cycles", "--no-delta", folder],
        stdout=subprocess.PIPE, text=True, check=True,
    ).stdout  # fmt: skip
    read = defaultdict(list)
    for line in output.splitlines():
        match = re.fullmatch(r"\[(\d+)\] (?:\S+ )?(\w+)_(begin|end): \{ (.*?) \}(?:, \{ (.*) \})?", line)
        check(match, f"can't read Babeltrace's output: {line}")
        time, name, edge, context, fields = match.groups()
        cpu = int(re.search(r"cpu_id = (\d+)", context)[1])
        values = dict(re.findall(r"(\w+) = (?:\( .*? : container = )?(\d+)", fields or ""))
        values = {name: int(value) for name, value in values.items()}
        read[cpu].append(read_trace.Event(int(time), name, edge == "begin", values))
    for hart in harts:
        check(read[hart.number] == hart.events, f"Babeltrace reads other events, hart {hart.number}")
    print(f"Babeltrace reads the same {sum(map(len, read.values()))} events")


def check_perfetto(harts, path):
    events = json.loads(path.read_text())["traceEvents"]
    for hart in harts:
        mine = [e for e in events if e.get("tid") == hart.number + 1 and e["ph"] != "M"]
        check([e["ph"] == "B" for e in mine] == [e.begins for e in hart.events], "JSON: events")
        check([e["ts"] for e in mine] == sorted(e["ts"] for e in mine), "JSON: times")


def check_recording(path, num_harts):
    harts = read_trace.read(path)
    check(len(harts) == num_harts, f"{len(harts)} harts instead of {num_harts}")
    check_rules(harts)
    with tempfile.TemporaryDirectory() as folder:
        ctf, perfetto = Path(folder) / "ctf", Path(folder) / "trace.json"
        subprocess.run(
            [sys.executable, ROOT / "tools/read_trace.py", path, "--ctf", ctf, "--perfetto", perfetto],
            check=True,
        )
        check_babeltrace(harts, ctf)
        check_perfetto(harts, perfetto)
    return harts


def run_and_check(recording, threads, vlen, weights, *command):
    """A VLEN of 0 is the one that the run finds."""
    command = [*command, weights, threads]
    outputs = []
    environment = {name: value for name, value in os.environ.items() if name != "MOEV_TRACE"}
    for extra in {}, {"MOEV_TRACE": str(recording)}:
        outputs.append(
            subprocess.run(
                command, input=TEXT, stdout=subprocess.PIPE, text=True, check=True,
                env=environment | extra,
            ).stdout
        )  # fmt: skip
    check(len(outputs[0].splitlines()) == 3, "next_tokens printed something else")
    check(outputs[0] == outputs[1], "recording changed the results")
    harts = check_recording(recording, int(threads))
    passes = [e for e in harts[0].events if e.span == "pass" and e.begins]
    check(
        [e.values for e in passes]
        == [{"position": p, "tokens": t} for p, t in ((0, 9), (9, 1), (10, 1))],
        "other passes than the text has",
    )
    check(vlen == "0" or all(hart.vlen == int(vlen) for hart in harts), "another VLEN")


def main():
    if sys.argv[1] != "--run":
        harts = check_recording(Path(sys.argv[1]), int(sys.argv[2]))
        if sys.argv[3:4] == ["--only-down"]:
            check_only_down(harts[int(sys.argv[4])])
        return
    with tempfile.TemporaryDirectory() as folder:
        run_and_check(Path(folder) / "trace.bin", *sys.argv[2:])


main()
