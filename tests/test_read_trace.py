"""Checks how tools/read_trace.py reads recordings that are damaged, full or incomplete."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.dont_write_bytecode = True
import read_trace  # noqa: E402

PART = 320
USER = next(i for i, (name, _) in enumerate(read_trace.read_spans()) if name == "user")


def event(time, number, *values):
    return struct.pack(f"<QI{len(values)}I", time, number, *values)


def part(hart, events, num_harts=3, lost=0):
    """What a hart records: src/trace.c writes the same."""
    bits = (read_trace.HEADER.size + len(events)) * 8
    header = (read_trace.MAGIC, num_harts, PART * 8, bits, 10, 90, lost, 10**9, hart, 256)
    return (read_trace.HEADER.pack(*header) + events).ljust(PART, b"\0")


SPAN = event(20, 2 * USER, 7) + event(30, 2 * USER + 1)
EMPTY = bytes(PART)


class ReadTrace(unittest.TestCase):
    def convert(self, data):
        """The exit status, the output and the JSON."""
        with tempfile.TemporaryDirectory() as folder:
            recording, perfetto = Path(folder) / "run.bin", Path(folder) / "run.json"
            recording.write_bytes(data)
            run = subprocess.run(
                [sys.executable, ROOT / "tools/read_trace.py", recording, "--perfetto", perfetto],
                capture_output=True, text=True,
            )  # fmt: skip
            events = json.loads(perfetto.read_text())["traceEvents"] if perfetto.exists() else None
            return run.returncode, run.stdout + run.stderr, events

    def refused(self, data, reason):
        status, output, events = self.convert(data)
        self.assertEqual((status, events), (1, None), output)
        self.assertIn(reason, output)
        self.assertNotIn("Traceback", output)

    def test_any_hart_may_be_missing(self):
        for missing in ({0}, {1}, {2}, {0, 1}, {1, 2}):
            data = b"".join(EMPTY if h in missing else part(h, SPAN) for h in range(3))
            status, output, events = self.convert(data + bytes(40))
            self.assertEqual(status, 0, output)
            for h in range(3):
                self.assertEqual(f"hart {h}: MISSING" in output, h in missing, output)
                shown = [e["ph"] for e in events if e.get("tid") == h + 1 and e["ph"] != "M"]
                self.assertEqual(shown, [] if h in missing else ["B", "E"])

    def test_magic_number_inside_events(self):
        # At byte 64 of a part that begins with something else, where no part can start.
        data = EMPTY[:64] + struct.pack("<I", read_trace.MAGIC) + bytes(PART - 68)
        status, output, _ = self.convert(data + part(1, SPAN) + part(2, SPAN))
        self.assertEqual(status, 0, output)
        self.assertIn("hart 0: MISSING", output)

    def test_open_spans_and_lost_events(self):
        opened = event(20, 2 * USER, 1) + event(25, 2 * USER, 2)
        status, output, events = self.convert(part(0, opened, num_harts=1, lost=5))
        self.assertEqual(status, 0, output)
        self.assertIn("5 later events did not fit", output)
        self.assertIn("recording ends inside: user > user", output)
        self.assertEqual([e["ph"] for e in events if "ts" in e], ["B", "B", "E", "E"])
        self.assertEqual([e["ts"] for e in events if "ts" in e], [0.01, 0.015, 0.08, 0.08])
        self.assertIn("5 events lost", json.dumps(events))

    def test_damaged(self):
        good = part(0, SPAN) + part(1, SPAN) + part(2, SPAN)
        self.assertEqual(self.convert(good)[0], 0)
        self.refused(bytes(len(good)), "nothing was recorded")
        self.refused(b"", "nothing was recorded")
        self.refused(good[:-PART], "cut short")
        self.refused(part(0, SPAN) + part(2, SPAN) + part(1, SPAN), "hart 1 is damaged")
        self.refused(good[:8] + b"\1" + good[9:], "hart 0 is damaged")
        self.refused(part(0, event(20, 9999), 1), "no event at word 0")
        self.refused(part(0, event(20, 2 * USER), 1), "cut off")
        self.refused(part(0, event(20, 2 * USER + 1), 1), "did not start")
        self.refused(part(0, SPAN + SPAN, 1), "time goes back")


unittest.main()
