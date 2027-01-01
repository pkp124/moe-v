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
import subprocess
from pathlib import Path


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

    command = [*args.command, args.weights, str(args.threads)] + ([args.vlen] if args.vlen else [])
    clear = clear_wrong = different = count = 0
    largest = 0.0
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:
        process.stdin.write(texts)
        process.stdin.close()
        for line, (token, recorded) in zip(process.stdout, wanted):
            chosen, margin = int(line.split()[0]), float(line.split()[1])
            count += 1
            same = chosen == token
            is_clear = recorded > clear_margin
            clear += is_clear
            clear_wrong += is_clear and not same
            different += not same
            largest = max(largest, abs(margin - recorded))
            notes = [] if same else [f"chose {chosen}"]
            notes += ["clear"] if is_clear else []
            print(f"{count}: {token} by {margin:.6f}, recorded {recorded}", *notes, flush=True)
    if process.returncode != 0 or count != len(wanted):
        raise SystemExit(f"stopped after {count} of {len(wanted)} choices")

    print(f"{clear - clear_wrong} of {clear} clear choices are the same")
    print(f"{count - different} of all {count} are the same")
    print(f"margins differ by at most {largest:.4f}")
    if clear_wrong or different > args.different:
        raise SystemExit("FAILED: too many choices differ")
    if args.within is not None and largest > args.within:
        raise SystemExit(f"FAILED: margins may differ by {args.within}")


if __name__ == "__main__":
    main()
