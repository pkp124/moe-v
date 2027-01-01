"""Checks that tools/olmoe/compare.py refuses wrong results, with a program that only
prints what it is told."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

COMPARE = Path(__file__).resolve().parent.parent / "tools/olmoe/compare.py"
PRINT = "import sys; sys.stdin.read(); print(end=sys.argv[1]); sys.exit(int(sys.argv[2]))"

# 2 clear choices, and 10 that are not.
TOKENS = [7, 8, *range(20, 30)]
MARGINS = [5.0, 4.0] + [0.5] * 10


class CompareTest(unittest.TestCase):
    def passes(self, lines, *options, status=0, runs=None):
        """Runs compare.py on these results, and returns whether it accepts them."""
        with tempfile.TemporaryDirectory() as folder:
            weights, reference = Path(folder) / "weights", Path(folder) / "reference.json"
            weights.write_bytes(b"weights")
            if runs is None:
                runs = [
                    {"prompt": [1, 2], "next": TOKENS[:6], "margin": MARGINS[:6]},
                    {"prompt": [3], "next": TOKENS[6:], "margin": MARGINS[6:]},
                ]
            digest = hashlib.sha256(b"weights").hexdigest()
            reference.write_text(
                json.dumps({"weights_sha256": digest, "clear_margin": 3.0, "runs": runs})
            )
            output = "".join(line + "\n" for line in lines)
            command = [sys.executable, "-c", PRINT, output, str(status)]
            # The program gets the weights and threads as further arguments.
            run = subprocess.run(
                [sys.executable, COMPARE, weights, reference, *options, "--", *command],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertNotIn("Traceback", run.stderr)
        return run.returncode == 0

    def setUp(self):
        self.right = [f"{t} {m:.6f}" for t, m in zip(TOKENS, MARGINS)]

    def changed(self, *places):
        return [f"99 {-0.1:.6f}" if i in places else x for i, x in enumerate(self.right)]

    def test_right_results(self):
        self.assertTrue(self.passes(self.right))
        self.assertTrue(self.passes(self.right, "--within", "0.001"))

    def test_choices_that_differ(self):
        self.assertFalse(self.passes(self.changed(1)))  # a clear one
        self.assertTrue(self.passes(self.changed(*range(2, 10))))
        self.assertFalse(self.passes(self.changed(*range(2, 11))))
        self.assertFalse(self.passes(self.changed(2), "--different", "0"))

    def test_margins(self):
        near = ["7 5.002", *self.right[1:]]
        self.assertTrue(self.passes(near))
        self.assertTrue(self.passes(near, "--within", "0.003"))
        self.assertFalse(self.passes(near, "--within", "0.001"))
        for value in ("nan", "inf", "-inf"):
            self.assertFalse(self.passes([f"7 {value}", *self.right[1:]]), value)

    def test_wrong_output(self):
        self.assertFalse(self.passes([]))
        self.assertFalse(self.passes(self.right[:-1]))
        self.assertFalse(self.passes([*self.right, "30 0.5"]))
        self.assertFalse(self.passes([*self.right, "done"]))
        self.assertFalse(self.passes(["", *self.right[1:]]))
        self.assertFalse(self.passes(["seven 5.0", *self.right[1:]]))
        self.assertFalse(self.passes(self.right, status=1))
        self.assertFalse(self.passes([], runs=[]))


if __name__ == "__main__":
    unittest.main()
