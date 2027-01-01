#!/usr/bin/env python3
"""Compares MoeV's choices with a recorded run of the same int8 weights.

The model gets the recorded tokens one after the other, and chooses a next token after
each. The recorded choices come from reference.py. Where one won clearly, MoeV has to
make the same. Elsewhere a few may differ, because MoeV rounds its float parts
differently. See docs/studies/int8-accuracy.
"""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path


def read(line):
    """The chosen token, and by how much the recorded one wins."""
    try:
        chosen, margin = line.split()
        chosen, margin = int(chosen), float(margin)
    except ValueError:
        raise SystemExit(f"FAILED: not a result: {line!r}") from None
    if not math.isfinite(margin):
        raise SystemExit(f"FAILED: not a number: {line!r}")
    return chosen, margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="what convert.py wrote")
    parser.add_argument("reference", help="what reference.py wrote for these weights")
    parser.add_argument("command", nargs="+", help="runs tests/next_tokens.c, after a --")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--vlen", help="fail if the vector length is another")
    parser.add_argument(
        "--different", type=int, default=8, help="choices that may differ, if they aren't clear"
    )
    parser.add_argument(
        "--within", type=float, help="most that the margin of any choice may differ"
    )
    parser.add_argument("--save", help="file for the results, to compare runs with each other")
    args = parser.parse_args()

    reference = json.loads(Path(args.reference).read_text())
    with open(args.weights, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != reference["weights_sha256"]:
            raise SystemExit("the reference is for other weights")
    runs, clear_margin = reference["runs"], reference["clear_margin"]
    texts = "".join(
        f"{len(run['prompt'])} {' '.join(map(str, run['prompt'] + run['next']))}\n" for run in runs
    )
    wanted = [pair for run in runs for pair in zip(run["next"], run["margin"])]

    if not wanted:
        raise SystemExit("the reference has no choices")

    command = [*args.command, args.weights, str(args.threads)] + ([args.vlen] if args.vlen else [])
    clear = clear_wrong = different = 0
    largest = 0.0
    lines = []
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:
        process.stdin.write(texts)
        process.stdin.close()
        for line in process.stdout:
            lines.append(line)
            if len(lines) > len(wanted):
                continue  # to let the program end. It fails below
            token, recorded = wanted[len(lines) - 1]
            chosen, margin = read(line)
            same = chosen == token
            is_clear = recorded > clear_margin
            clear += is_clear
            clear_wrong += is_clear and not same
            different += not same
            largest = max(largest, abs(margin - recorded))
            notes = [] if same else [f"chose {chosen}"]
            notes += ["clear"] if is_clear else []
            print(f"{len(lines)}: {token} by {margin:.6f}, recorded {recorded}", *notes, flush=True)
    count = len(lines)
    if process.returncode != 0 or count != len(wanted):
        raise SystemExit(
            f"FAILED: status {process.returncode}, {count} choices instead of {len(wanted)}"
        )
    if args.save:
        Path(args.save).write_text("".join(lines))

    print(f"{clear - clear_wrong} of {clear} clear choices are the same")
    print(f"{count - different} of all {count} are the same")
    print(f"margins differ by at most {largest:.4f}")
    if clear_wrong or different > args.different:
        raise SystemExit("FAILED: too many choices differ")
    if args.within is not None and largest > args.within:
        raise SystemExit(f"FAILED: margins may differ by {args.within}")


if __name__ == "__main__":
    main()
