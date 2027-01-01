"""Compares MoeV with the recorded run of the small random model.

Usage: test_reference.py <weights file> <vector length, or 0> <command that runs next_tokens>

The model gets the recorded tokens one after the other. Where the recorded choice won
clearly, MoeV has to make the same one. To find small mistakes, MoeV's scores must also
put each recorded token as far above the others as in the recorded run, within ALLOWED.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

# About 3 times the largest difference. MoeV's bits don't change, so this can be tight.
ALLOWED = 0.003


def main():
    weights, vlen, command = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    reference = json.loads((Path(__file__).parent / "olmoe_small_reference.json").read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != reference["weights_sha256"]:
        raise SystemExit("the reference is for other weights")
    clear_margin = reference["clear_margin"]

    texts = "".join(
        f"{len(run['prompt'])} {' '.join(map(str, run['prompt'] + run['next']))}\n"
        for run in reference["runs"]
    )
    arguments = [*command, str(weights), "2"] + ([vlen] if vlen != "0" else [])
    run = subprocess.run(arguments, input=texts, stdout=subprocess.PIPE, text=True, check=True)
    lines = [line.split() for line in run.stdout.splitlines()]
    wanted = [pair for run in reference["runs"] for pair in zip(run["next"], run["margin"])]
    if len(lines) != len(wanted):
        raise SystemExit(f"{len(lines)} results instead of {len(wanted)}")

    clear = failed = 0
    largest = 0.0
    for number, ((chosen, margin), (token, recorded)) in enumerate(zip(lines, wanted)):
        change = abs(float(margin) - recorded)
        largest = max(largest, change)
        clear += recorded > clear_margin
        if change > ALLOWED or (recorded > clear_margin and int(chosen) != token):
            failed += 1
            print(f"choice {number}: {chosen} by {margin}, recorded {token} by {recorded}")
    print(f"{len(wanted)} choices, {clear} clear. Margins differ by at most {largest:.4f}")
    if failed:
        raise SystemExit(f"{failed} choices are wrong or differ by more than {ALLOWED}")


if __name__ == "__main__":
    main()
