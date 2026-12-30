#!/usr/bin/env python3
"""Compares OLMoE as published with the int8 version that MoeV runs (ADR 0020).

Runs the layers of transformers one at a time, so that the weights never have to
fit in memory together. See docs/studies/int8-accuracy/README.md.
"""

import argparse
import contextlib
import json
import time
from pathlib import Path

import pyarrow.parquet
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import OlmoeConfig
from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer, OlmoeRotaryEmbedding

# Which matrices are int8 in each version.
VERSIONS = {
    "published": (),
    "experts int8": ("experts",),
    "all int8": ("experts", "attention", "output"),
}


class Weights:
    def __init__(self, folder):
        self.folder = Path(folder)
        index = json.loads((self.folder / "model.safetensors.index.json").read_text())
        self.file_of = index["weight_map"]

    def __getitem__(self, name):
        with safe_open(self.folder / self.file_of[name], "pt") as f:
            return f.get_tensor(name).float()


def round_to_int8(x):
    """Rounds each row to 255 steps, with one scale for the row."""
    scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-36) / 127
    steps = x / scale
    return torch.trunc(steps + torch.copysign(torch.tensor(0.5), steps)) * scale


@contextlib.contextmanager
def int8_inputs():
    """F.linear rounds its input, one scale for each token."""
    linear = F.linear
    F.linear = lambda x, w, bias=None: linear(round_to_int8(x), w, bias)
    try:
        yield
    finally:
        F.linear = linear


def load_layer(layer, weights, number):
    prefix = f"model.layers.{number}."
    state = {}
    for name in layer.state_dict():
        if "experts" not in name:
            state[name] = weights[prefix + name]
    experts = layer.mlp.experts
    for e in range(experts.num_experts):
        name = f"{prefix}mlp.experts.{e}."
        gate, up = weights[name + "gate_proj.weight"], weights[name + "up_proj.weight"]
        experts.gate_up_proj.data[e] = torch.cat([gate, up])
        experts.down_proj.data[e] = weights[name + "down_proj.weight"]
    missing = layer.load_state_dict(state, strict=False).missing_keys
    assert set(missing) == {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}, missing


def make_int8(layer, parts):
    """Rounds the weights, and makes the matrices round their inputs."""
    if "experts" in parts:
        for w in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
            for e in range(len(w)):
                w.data[e] = round_to_int8(w.data[e])
    if "attention" in parts:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w = getattr(layer.self_attn, name).weight
            w.data = round_to_int8(w.data)


def run_layer(layer, parts, x, rotary, mask):
    originals = {}

    def patch(module):
        forward = module.forward

        def with_int8(*args):
            with int8_inputs():
                return forward(*args)

        originals[module] = forward
        module.forward = with_int8

    if "experts" in parts:
        patch(layer.mlp.experts)
    if "attention" in parts:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            patch(getattr(layer.self_attn, name))
    try:
        return layer(x, attention_mask=mask, position_embeddings=rotary)
    finally:
        for module, forward in originals.items():
            module.forward = forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="folder with the published files")
    parser.add_argument("text", help="wikitext-2-raw-v1 test file, in parquet")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=512, help="in each row")
    parser.add_argument("--layers", type=int, help="only the first ones, to try the script")
    parser.add_argument("--save", help="file for the results")
    args = parser.parse_args()

    folder = Path(args.model)
    config = OlmoeConfig.from_pretrained(folder)
    config._attn_implementation = "eager"
    weights = Weights(folder)
    text = "".join(pyarrow.parquet.read_table(args.text)["text"].to_pylist())
    ids = Tokenizer.from_file(str(folder / "tokenizer.json")).encode(text).ids
    ids = torch.tensor(ids[: args.rows * args.tokens]).view(args.rows, args.tokens)

    x = F.embedding(ids, weights["model.embed_tokens.weight"])
    states = dict.fromkeys(VERSIONS, x)
    rotary = OlmoeRotaryEmbedding(config)(x, torch.arange(args.tokens)[None])
    mask = torch.full((args.tokens, args.tokens), float("-inf")).triu(1)[None, None]
    layer = OlmoeDecoderLayer(config, 0).eval()

    used = []  # [layer][expert]: tokens that use it in the published model

    def count(module, inputs, output):
        chosen = output[2].flatten()
        used.append(torch.bincount(chosen, minlength=config.num_experts).tolist())

    for number in range(args.layers or config.num_hidden_layers):
        start = time.time()
        load_layer(layer, weights, number)
        rounded = set()
        for version, parts in VERSIONS.items():
            make_int8(layer, set(parts) - rounded)
            rounded |= set(parts)
            hook = layer.mlp.gate.register_forward_hook(count) if not parts else None
            states[version] = run_layer(layer, parts, states[version], rotary, mask)
            if hook:
                hook.remove()
        change = [
            float((states[v] - states["published"]).norm() / states["published"].norm())
            for v in VERSIONS
        ]
        print(
            f"layer {number}: change {change[1]:.4f} {change[2]:.4f}, {time.time() - start:.0f} s",
            flush=True,
        )

    layer.input_layernorm.weight.data = weights["model.norm.weight"]
    output = weights["lm_head.weight"]
    results, best = {}, {}
    for version, parts in VERSIONS.items():
        x = layer.input_layernorm(states[version])
        if "output" in parts:
            x, w = round_to_int8(x), round_to_int8(output)
        else:
            w = output
        scores = torch.stack([F.linear(row, w) for row in x])
        losses = F.cross_entropy(
            scores[:, :-1].flatten(0, 1), ids[:, 1:].flatten(), reduction="none"
        )
        top = scores.topk(2).values
        best[version] = scores.argmax(-1)
        same = best[version] == best["published"]
        if version == "published":
            margin = top[..., 0] - top[..., 1]
        results[version] = {
            "loss": float(losses.mean()),
            "right": float((best[version][:, :-1] == ids[:, 1:]).float().mean()),
            "same_choice": float(same.float().mean()),
            "same_choice_if_margin_over_1": float(same[margin > 1].float().mean()),
        }
        print(version, json.dumps(results[version]), flush=True)
    print("margin over 1:", float((margin > 1).float().mean()))
    if args.save:
        Path(args.save).write_text(
            json.dumps({"results": results, "tokens": ids.numel(), "used": used})
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
