#!/usr/bin/env python3
"""Converts OLMoE to the weights file that MoeV loads.

The format is described in docs/weights-file.md. Matrices become int8 in panels
of 64 outputs, with one scale for each output. Everything else stays float.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"MOEVOLMO"
VERSION = 1
HEADER = struct.Struct("<8sII10If4xQ")
ALIGN = 64
PANEL_COLS = 64


class Published:
    """The tensors of a downloaded model, read when they are needed."""

    def __init__(self, folder):
        from safetensors import safe_open

        self.open = safe_open
        self.folder = Path(folder)
        self.config = json.loads((self.folder / "config.json").read_text())
        index = json.loads((self.folder / "model.safetensors.index.json").read_text())
        self.file_of = index["weight_map"]

    def __getitem__(self, name):
        with self.open(self.folder / self.file_of[name], "np") as f:
            return f.get_tensor(name)


class Random:
    """A small model with random weights, for tests."""

    def __init__(self, seed=1):
        self.seed = seed
        self.config = {
            "model_type": "olmoe",
            "hidden_act": "silu",
            "hidden_size": 96,
            "intermediate_size": 80,
            "num_hidden_layers": 2,
            "num_attention_heads": 6,
            "num_key_value_heads": 6,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 200,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "eos_token_id": 0,
        }

    def __getitem__(self, name):
        width, hidden = self.config["hidden_size"], self.config["intermediate_size"]
        words, experts = self.config["vocab_size"], self.config["num_experts"]
        shape, size = {
            "embed_tokens": ((words, width), 1.0),
            "lm_head": ((words, width), 0.2),
            "gate": ((experts, width), 0.2),
            "gate_proj": ((hidden, width), 0.2),
            "up_proj": ((hidden, width), 0.2),
            "down_proj": ((width, hidden), 0.2),
            "q_proj": ((width, width), 0.1),
            "k_proj": ((width, width), 0.1),
            "v_proj": ((width, width), 0.1),
            "o_proj": ((width, width), 0.1),
        }.get(name.split(".")[-2], ((width,), None))
        # Its own numbers for each tensor, whatever the order they are read in.
        random = np.random.default_rng([self.seed, *name.encode()])
        if size is None:  # weights of a normalization
            return random.uniform(0.5, 1.5, shape).astype(np.float32)
        return random.uniform(-size, size, shape).astype(np.float32)


def check(config):
    """Refuses models that MoeV would compute wrongly."""
    heads = config["num_attention_heads"]
    wanted = {
        "model_type": "olmoe",
        "hidden_act": "silu",
        "num_key_value_heads": heads,
        "clip_qkv": None,
        "rope_scaling": None,
        "norm_topk_prob": False,
        "attention_bias": False,
        "tie_word_embeddings": False,
    }
    for name, value in wanted.items():
        if config.get(name, value) != value:
            raise SystemExit(f"{name} is {config[name]}, but MoeV only supports {value}")
    if config["hidden_size"] % (2 * heads):
        raise SystemExit("hidden_size must be a multiple of twice the number of heads")


def to_int8(weights):
    """Rounds each output to -127..127, half away from zero. Returns the scales too."""
    weights = weights.astype(np.float32)
    largest = np.abs(weights).max(axis=1)
    if not np.isfinite(largest).all():
        raise SystemExit("a weight is infinite or not a number")
    scales = largest / np.float32(127)
    steps = weights / np.where(scales > 0, scales, np.float32(1))[:, None]
    steps = np.trunc(steps + np.copysign(np.float32(0.5), steps))
    return np.clip(steps, -127, 127).astype(np.int8), scales


def to_panels(weights):
    """[output][input] to [panel][input][column], filled up with zeros."""
    outputs, inputs = weights.shape
    panels = -(-outputs // PANEL_COLS)
    padded = np.zeros((panels * PANEL_COLS, inputs), np.int8)
    padded[:outputs] = weights
    return padded.reshape(panels, PANEL_COLS, inputs).transpose(0, 2, 1)


def rotation_tables(positions, head_width, theta):
    """Cosines and sines, [position][pair]."""
    speeds = theta ** (-np.arange(0, head_width, 2) / head_width)
    angles = np.arange(positions)[:, None] * speeds
    return np.cos(angles), np.sin(angles)


def arrays(model):
    """Every array of the file, in order."""
    config = model.config
    matrix_names = ("gate_proj", "up_proj", "down_proj")

    def matrix(name):
        weights, scales = to_int8(model[name + ".weight"])
        return scales, to_panels(weights)

    yield model["model.embed_tokens.weight"]
    head_width = config["hidden_size"] // config["num_attention_heads"]
    yield from rotation_tables(config["max_position_embeddings"], head_width, config["rope_theta"])
    for number in range(config["num_hidden_layers"]):
        layer = f"model.layers.{number}."
        yield model[layer + "input_layernorm.weight"]
        for name in ("q", "k", "v", "o"):
            yield from matrix(f"{layer}self_attn.{name}_proj")
        yield model[layer + "self_attn.q_norm.weight"]
        yield model[layer + "self_attn.k_norm.weight"]
        yield model[layer + "post_attention_layernorm.weight"]
        yield model[layer + "mlp.gate.weight"].T  # [input][expert], see ADR 0018
        for expert in range(config["num_experts"]):
            for name in matrix_names:
                yield from matrix(f"{layer}mlp.experts.{expert}.{name}")
    yield model["model.norm.weight"]
    yield from matrix("lm_head")


def header(config, file_bytes):
    return HEADER.pack(
        MAGIC,
        VERSION,
        PANEL_COLS,
        config["hidden_size"],
        config["intermediate_size"],
        config["num_hidden_layers"],
        config["num_attention_heads"],
        config["num_experts"],
        config["num_experts_per_tok"],
        config["vocab_size"],
        config["max_position_embeddings"],
        config["eos_token_id"],
        0,
        config["rms_norm_eps"],
        file_bytes,
    )


def write(model, path):
    """Returns the size and the SHA-256 of the file."""
    check(model.config)
    path = Path(path)
    unfinished = path.with_name(path.name + ".part")
    with open(unfinished, "wb") as f:
        f.write(header(model.config, 0))
        for array in arrays(model):
            f.write(bytes(-f.tell() % ALIGN))
            kind = np.int8 if array.dtype == np.int8 else np.dtype("<f4")
            f.write(np.ascontiguousarray(array, kind).data)
        f.write(bytes(-f.tell() % ALIGN))
        size = f.tell()
        f.seek(0)
        f.write(header(model.config, size))
    with open(unfinished, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    unfinished.replace(path)
    return size, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="folder with the published files, or 'random'")
    parser.add_argument("output")
    args = parser.parse_args()
    model = Random() if args.model == "random" else Published(args.model)
    size, digest = write(model, args.output)
    print(f"{size} bytes, sha256 {digest}")


if __name__ == "__main__":
    main()
