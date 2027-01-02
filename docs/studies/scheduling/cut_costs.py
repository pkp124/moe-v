#!/usr/bin/env python3
"""Shows what the cores did in recordings of `schedules.c`, to compare ways to cut tasks."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import read_trace  # noqa: E402


def main():
    print("Million cycles. Adding is the share of the time that all cores spend on tasks")
    print(f"{'recording':24}{'slices':>8}{'first to last task':>20}{'adding':>9}{'one add, cycles':>17}")
    for path in sys.argv[1:]:
        harts = read_trace.read(path)
        if any(hart.lost_events for hart in harts):
            sys.exit(f"{path}: events were lost")
        spans = [span for hart in harts for span in read_trace.nest(hart)]
        tasks = [span for span in spans if span.name == "task"]
        adds = [span for span in spans if span.name == "add_sums"]
        busy = sum(task.end - task.start for task in tasks)
        adding = sum(add.end - add.start for add in adds)
        time = max(task.end for task in tasks) - min(task.start for task in tasks)
        scale = 1e9 / harts[0].ticks_per_second  # the cores run at 1 GHz
        print(
            f"{Path(path).parent.name.split('_8n8w')[0]:24}{len(tasks):8}{time * scale / 1e6:20.2f}"
            f"{adding / busy:9.1%}{adding * scale / len(adds) if adds else 0:17.0f}"
        )


if __name__ == "__main__":
    main()
