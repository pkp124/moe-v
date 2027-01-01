"""Converts a small random model, loads it with MoeV and compares every array.

Usage: test_load.py <command that runs print_model>
"""

import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools/olmoe"))
sys.dont_write_bytecode = True
import convert


def expected(model):
    """What print_model must print, in the same order."""
    config = model.config
    sizes = (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_experts",
        "num_experts_per_tok",
        "vocab_size",
        "max_position_embeddings",
        "eos_token_id",
    )
    yield f"sizes {' '.join(str(config[s]) for s in sizes)} {np.float32(config['rms_norm_eps']):.9g}"

    def array(name, values):
        data = np.ascontiguousarray(values).tobytes()
        return f"{name} {len(data)} {zlib.crc32(data):08x}"

    def matrix(name, tensor):
        weights, scales = convert.to_int8(model[tensor + ".weight"])
        yield array(name + ".scales", scales)
        yield array(name + ".panels", convert.to_panels(weights))

    pairs = config["hidden_size"] // config["num_attention_heads"] // 2
    positions = np.arange(config["max_position_embeddings"])[:, None]
    angles = positions * config["rope_theta"] ** (-np.arange(pairs) / pairs)

    yield array("embeddings", model["model.embed_tokens.weight"])
    for number in range(config["num_hidden_layers"]):
        layer = f"model.layers.{number}."
        yield array(f"{number}.attention_norm", model[layer + "input_layernorm.weight"])
        for name in "qkvo":
            yield from matrix(f"{number}.{name}", f"{layer}self_attn.{name}_proj")
        for name in ("q_norm", "k_norm"):
            yield array(f"{number}.{name}", model[f"{layer}self_attn.{name}.weight"])
        yield array(f"{number}.cosines", np.cos(angles).astype(np.float32))
        yield array(f"{number}.sines", np.sin(angles).astype(np.float32))
        yield array(f"{number}.moe_norm", model[layer + "post_attention_layernorm.weight"])
        yield array(f"{number}.router", model[layer + "mlp.gate.weight"].T)
        for expert in range(config["num_experts"]):
            for name in ("gate", "up", "down"):
                tensor = f"{layer}mlp.experts.{expert}.{name}_proj"
                yield from matrix(f"{number}.{expert}.{name}", tensor)
    yield array("norm", model["model.norm.weight"])
    yield from matrix("output", "lm_head")


def main():
    model = convert.Random()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "small.moev"
        convert.write(model, path)
        run = subprocess.run([*sys.argv[1:], path], check=True, capture_output=True, text=True)
    lines, wanted = run.stdout.splitlines(), list(expected(model))
    for line, want in zip(lines, wanted):
        if line != want:
            raise SystemExit(f"loaded: {line}\nwanted: {want}")
    if len(lines) != len(wanted):
        raise SystemExit(f"loaded {len(lines)} arrays instead of {len(wanted)}")
    print(f"{len(lines)} lines are the same")


if __name__ == "__main__":
    main()
