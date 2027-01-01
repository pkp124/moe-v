"""Checks tools/olmoe/convert.py on a small random model.

Reads the file with its own code, written from docs/weights-file.md.
"""

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools/olmoe"))
sys.dont_write_bytecode = True
import convert


class Reader:
    def __init__(self, data):
        self.data = data
        self.at = 72

    def take(self, kind, *shape):
        self.at = (self.at + 63) // 64 * 64
        array = np.frombuffer(self.data, kind, int(np.prod(shape)), self.at)
        self.at += array.nbytes
        return array.reshape(shape)

    def floats(self, *shape):
        return self.take("<f4", *shape)

    def matrix(self, outputs, inputs):
        """The weights as floats, [output][input], with the largest error allowed."""
        scales = self.floats(outputs)
        panels = self.take("i1", (outputs + 63) // 64, inputs, 64)
        for column in range(outputs, len(panels) * 64):
            assert not panels[column // 64, :, column % 64].any(), "padding is not zero"
        assert panels.min() >= -127
        steps = np.stack([panels[o // 64, :, o % 64] for o in range(outputs)])
        return steps * scales[:, None], scales[:, None] * 0.501


class Altered:
    """A model with another config or other tensors."""

    def __init__(self, model):
        self.model, self.config, self.changed = model, model.config, {}

    def names(self):
        return self.model.names()

    def __getitem__(self, name):
        return self.changed[name] if name in self.changed else self.model[name]


class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = convert.Random()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "small.moev"
            cls.size, cls.digest = convert.write(cls.model, path)
            cls.data = path.read_bytes()

    def test_same_file_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            again = convert.write(convert.Random(), Path(folder) / "again.moev")
        self.assertEqual(again, (self.size, self.digest))
        self.assertEqual(self.digest, hashlib.sha256(self.data).hexdigest())

    def test_header(self):
        config = self.model.config
        fields = struct.unpack("<8s12If4xQ", self.data[:72])
        self.assertEqual(fields[:3], (b"MOEVOLMO", 1, 64))
        self.assertEqual(fields[3:13], (96, 80, 2, 6, 8, 2, 200, 64, 3, 0))
        self.assertAlmostEqual(fields[13], config["rms_norm_eps"], places=10)
        self.assertEqual(fields[14], len(self.data))

    def test_every_array(self):
        config, r = self.model.config, Reader(self.data)
        width, hidden = config["hidden_size"], config["intermediate_size"]
        words, experts = config["vocab_size"], config["num_experts"]
        positions, pairs = config["max_position_embeddings"], width // 6 // 2

        def same(name, array):
            np.testing.assert_array_equal(array, self.model[name + ".weight"], name)

        def near(name, outputs, inputs):
            weights, allowed = r.matrix(outputs, inputs)
            error = np.abs(weights - self.model[name + ".weight"])
            self.assertTrue((error <= allowed).all(), name)

        same("model.embed_tokens", r.floats(words, width))
        cosines, sines = r.floats(positions, pairs), r.floats(positions, pairs)
        for position in (0, 1, positions - 1):
            for pair in range(pairs):
                angle = position / 10000 ** (pair / pairs)
                self.assertAlmostEqual(cosines[position, pair], np.cos(angle), places=6)
                self.assertAlmostEqual(sines[position, pair], np.sin(angle), places=6)
        for number in range(config["num_hidden_layers"]):
            layer = f"model.layers.{number}."
            same(layer + "input_layernorm", r.floats(width))
            for name in "qkvo":
                near(f"{layer}self_attn.{name}_proj", width, width)
            same(layer + "self_attn.q_norm", r.floats(width))
            same(layer + "self_attn.k_norm", r.floats(width))
            same(layer + "post_attention_layernorm", r.floats(width))
            same(layer + "mlp.gate", r.floats(width, experts).T)
            for expert in range(experts):
                near(f"{layer}mlp.experts.{expert}.gate_proj", hidden, width)
                near(f"{layer}mlp.experts.{expert}.up_proj", hidden, width)
                near(f"{layer}mlp.experts.{expert}.down_proj", width, hidden)
        same("model.norm", r.floats(width))
        near("lm_head", words, width)
        self.assertEqual((r.at + 63) // 64 * 64, len(self.data))

    def test_rounding(self):
        rows = np.array([[127, 0.5, -0.5, 0.49, -127], [0, 0, 0, 0, 0]], np.float32)
        steps, scales = convert.to_int8(rows)
        self.assertEqual(steps.tolist(), [[127, 1, -1, 0, -127], [0, 0, 0, 0, 0]])
        self.assertEqual(scales.tolist(), [1, 0])

    def test_refuses_other_models(self):
        changes = {
            "clip_qkv": 8.0,
            "tie_word_embeddings": True,
            "num_key_value_heads": 2,
            "norm_topk_prob": True,
            "rope_scaling": {"type": "linear"},
            "model_type": "mixtral",
            "hidden_size": 90,
            "head_dim": 8,
            "rope_parameters": {"rope_type": "linear", "rope_theta": 10000.0},
            "num_experts_per_tok": 0,
            "eos_token_id": [1, 2],
            "rms_norm_eps": 0.0,
            "num_hidden_layers": 0,
            "max_position_embeddings": 0,
            "num_attention_heads": 0,
            "intermediate_size": 132105,
        }
        for name, value in [
            *changes.items(),
            ("eos_token_id", 200),
            ("rms_norm_eps", np.nan),
            ("num_attention_heads", -6),
        ]:
            with self.subTest(name, value=value), self.assertRaises(SystemExit):
                convert.check(self.model.config | {name: value})

    def refuses(self, model, message):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.moev"
            with self.assertRaisesRegex(SystemExit, message):
                convert.write(model, path)
            self.assertFalse(path.exists())

    def test_refuses_sizes_that_do_not_fit(self):
        changes = {
            "hidden_size": 192,
            "intermediate_size": 64,
            "vocab_size": 100,
            "num_hidden_layers": 1,
            "num_experts": 4,
        }
        for name, value in changes.items():
            with self.subTest(name):
                model = Altered(self.model)
                model.config = self.model.config | {name: value}
                self.refuses(model, "config")
        model = Altered(self.model)
        model.config = self.model.config | {"num_hidden_layers": 3}
        self.refuses(model, "has no model.layers.2")
        model.config = self.model.config | {"num_experts_per_tok": 9}
        self.refuses(model, "num_experts_per_tok")

    def test_refuses_values_that_are_not_numbers(self):
        for name in (
            "model.embed_tokens.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.1.mlp.experts.7.down_proj.weight",
        ):
            for value in (np.nan, np.inf):
                with self.subTest(name, value=value):
                    model = Altered(self.model)
                    model.changed = {name: self.model[name].copy()}
                    model.changed[name].flat[-1] = value
                    self.refuses(model, "not a number")

    def test_reference_is_for_this_model(self):
        """The recorded tokens of the small model belong to the file made here."""
        reference = json.loads((ROOT / "tests/olmoe_small_reference.json").read_text())
        self.assertEqual(reference["weights_sha256"], self.digest)


if __name__ == "__main__":
    unittest.main()
