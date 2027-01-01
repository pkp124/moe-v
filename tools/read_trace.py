#!/usr/bin/env python3
"""Converts a recording of MoeV for CTF tools and for Perfetto.

The recording is a copy of the trace buffer, which src/trace.c fills. --ctf writes a folder
for tools such as Babeltrace and Trace Compass, and --perfetto writes JSON that
https://ui.perfetto.dev opens. See docs/tracing.md.
"""

import argparse
import dataclasses
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# struct moev_trace_packet in src/trace.c
HEADER = struct.Struct("<II6QII")
MAGIC = 0xC1FC1FC1
STAGES = ("gate_up", "down")  # enum moev_stage

METADATA = """/* CTF 1.8 */
typealias integer {{ size = 32; align = 32; signed = false; }} := uint32_t;
typealias integer {{ size = 64; align = 32; signed = false; }} := uint64_t;

trace {{
    major = 1;
    minor = 8;
    byte_order = le;
    packet.header := struct {{ uint32_t magic; uint32_t stream_id; }};
}};

env {{ domain = "moev"; }};

clock {{ name = ticks; freq = {ticks_per_second}; }};
typealias integer {{
    size = 64; align = 32; signed = false; map = clock.ticks.value;
}} := ticks_t;

stream {{
    id = 0;
    packet.context := struct {{
        uint64_t packet_size;
        uint64_t content_size;
        ticks_t timestamp_begin;
        ticks_t timestamp_end;
        uint64_t events_discarded;
        uint64_t ticks_per_second;
        uint32_t cpu_id;
        uint32_t vlen;
    }};
    event.header := struct {{ ticks_t timestamp; uint32_t id; }};
}};
"""


class BadRecording(Exception):
    pass


@dataclasses.dataclass
class Event:
    time: int  # in ticks
    span: str
    begins: bool
    values: dict


@dataclasses.dataclass
class Hart:
    number: int
    vlen: int
    ticks_per_second: int
    first_time: int
    last_time: int
    lost_events: int
    events: list
    packet: bytes  # up to the last event


@dataclasses.dataclass
class Span:
    name: str
    values: dict
    start: int
    end: int = None  # None: still open when the recording stopped
    parent: "Span" = None


def read_spans(header=ROOT / "include/moev/trace.h"):
    """The names of all spans, each with the names of its values, in the order of their numbers."""
    found = re.findall(r"^ +SPAN\((\w+), (\d+), ([\w, ]+)\)", header.read_text(), re.MULTILINE)
    spans = [(name.lower(), values.split(", ")) for name, _, values in found]
    if not spans or any(int(f[1]) != len(s[1]) for f, s in zip(found, spans)):
        raise BadRecording(f"{header} has a list of spans that this tool can't read")
    return spans


def read_events(words, spans):
    at = 0
    while at < len(words):
        if at + 3 > len(words) or words[at + 2] >= 2 * len(spans):
            raise BadRecording(f"no event at word {at}. Is the recording from this version of MoeV?")
        number = words[at + 2]
        name, value_names = spans[number // 2]
        begins = number % 2 == 0
        count = len(value_names) if begins else 0
        values = words[at + 3 : at + 3 + count]
        if len(values) < count:
            raise BadRecording(f"the event at word {at} is cut off")
        yield Event(words[at] | words[at + 1] << 32, name, begins, dict(zip(value_names, values)))
        at += 3 + count


def read(path):
    """The harts of a recording."""
    data = Path(path).read_bytes()
    spans = read_spans()
    harts = []
    at = 0
    while at + HEADER.size <= len(data):
        magic, stream, size, content, first, last, lost, ticks, number, vlen = HEADER.unpack_from(
            data, at
        )
        if magic != MAGIC:
            break  # bytes that are left when the buffer is divided
        if (
            stream != 0
            or number != len(harts)
            or ticks == 0
            or size % 512
            or content % 32
            or not HEADER.size * 8 <= content <= size
            or at + size // 8 > len(data)
        ):
            raise BadRecording(f"the header of hart {len(harts)} is damaged")
        packet = data[at : at + content // 8]
        words = struct.unpack(f"<{(len(packet) - HEADER.size) // 4}I", packet[HEADER.size :])
        events = list(read_events(words, spans))
        harts.append(Hart(number, vlen, ticks, first, last, lost, events, packet))
        at += size // 8
    if not harts:
        raise BadRecording("nothing was recorded")
    if len({hart.ticks_per_second for hart in harts}) > 1:
        raise BadRecording("the harts have clocks of different speeds")
    return harts


def nest(hart):
    """The spans of a hart, in the order of their starts."""
    found = []
    current = None
    for event in hart.events:
        if event.begins:
            current = Span(event.span, event.values, event.time, parent=current)
            found.append(current)
        elif current is None or current.name != event.span:
            raise BadRecording(f"hart {hart.number}: {event.span} ends, but did not start last")
        else:
            current.end = event.time
            current = current.parent
    return found


def metadata(ticks_per_second):
    """Describes the recording, in CTF's own language."""
    text = METADATA.format(ticks_per_second=ticks_per_second)
    stage = "enum : uint32_t {{ {} }}".format(
        ", ".join(f'"{name}" = {i}' for i, name in enumerate(STAGES))
    )
    for i, (name, values) in enumerate(read_spans()):
        fields = " ".join(f"{stage if v == 'stage' else 'uint32_t'} {v};" for v in values)
        for number, suffix, body in ((2 * i, "begin", f" {fields} "), (2 * i + 1, "end", "")):
            text += f"\nevent {{\n    name = {name}_{suffix};\n    id = {number};\n"
            text += f"    stream_id = 0;\n    fields := struct {{{body}}};\n}};\n"
    return text


def write_ctf(harts, folder):
    folder.mkdir(parents=True, exist_ok=True)
    # A CTF reader takes every file in the folder for a stream.
    others = [f.name for f in folder.iterdir() if not re.fullmatch(r"metadata|hart\d+", f.name)]
    if others:
        raise SystemExit(f"{folder} holds other files, such as {others[0]}")
    for old in folder.iterdir():
        old.unlink()
    (folder / "metadata").write_text(metadata(harts[0].ticks_per_second))
    for hart in harts:
        # Without the unused end of the packet.
        size = struct.pack("<Q", len(hart.packet) * 8)
        (folder / f"hart{hart.number}").write_bytes(hart.packet[:8] + size + hart.packet[16:])


def title(event):
    if event.span == "task":
        stage = STAGES[event.values["stage"]] if event.values["stage"] < len(STAGES) else "?"
        return f"expert {event.values['expert']} {stage}"
    return event.span


def perfetto_events(harts):
    start = min(hart.first_time for hart in harts)

    def microseconds(ticks):
        ns = (ticks - start) * 10**9 // harts[0].ticks_per_second
        return ns / 1000

    yield {"ph": "M", "pid": 1, "name": "process_name", "args": {"name": "MoeV"}}
    for hart in harts:
        # Perfetto shows thread 0 as an idle one, so threads are numbered from 1.
        where = {"pid": 1, "tid": hart.number + 1}
        name = f"hart {hart.number}" + (f", VLEN {hart.vlen}" if hart.vlen else "")
        yield {"ph": "M", **where, "name": "thread_name", "args": {"name": name}}
        yield {"ph": "M", **where, "name": "thread_sort_index", "args": {"sort_index": hart.number}}
        open_spans = 0
        for event in hart.events:
            at = {**where, "ts": microseconds(event.time)}
            if event.begins:
                open_spans += 1
                yield {"ph": "B", **at, "name": title(event), "cat": event.span, "args": event.values}
            else:
                open_spans -= 1
                yield {"ph": "E", **at}
        for _ in range(open_spans):
            yield {"ph": "E", **where, "ts": microseconds(hart.last_time)}


def write_perfetto(harts, path):
    with open(path, "w") as f:
        f.write('{"displayTimeUnit": "ns", "traceEvents": [\n')
        f.write(",\n".join(json.dumps(event) for event in perfetto_events(harts)))
        f.write("\n]}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", help="a copy of the trace buffer")
    parser.add_argument("--ctf", type=Path, metavar="FOLDER", help="write a CTF trace")
    parser.add_argument("--perfetto", type=Path, metavar="FILE", help="write JSON for Perfetto")
    args = parser.parse_args()
    try:
        harts = read(args.recording)
        for hart in harts:
            unfinished = [span.name for span in nest(hart) if span.end is None]
            took = (hart.last_time - hart.first_time) / hart.ticks_per_second * 1e6
            print(f"hart {hart.number}: VLEN {hart.vlen}, {len(hart.events)} events in {took:.1f} us")
            if hart.lost_events:
                print(f"  {hart.lost_events} later events did not fit in the buffer")
            if unfinished:
                print(f"  recording ends inside: {' > '.join(unfinished)}")
    except BadRecording as error:
        sys.exit(f"{args.recording}: {error}")
    if args.ctf:
        write_ctf(harts, args.ctf)
    if args.perfetto:
        write_perfetto(harts, args.perfetto)


if __name__ == "__main__":
    main()
