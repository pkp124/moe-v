#!/usr/bin/env python3
"""Shows which mistakes in a model the reference run would find. See README.md."""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/olmoe"))
import convert
import reference


def compare(name, model, expected):
    clear = clear_wrong = wrong = choices = 0
    for run in expected["runs"]:
        tokens = torch.tensor([run["prompt"] + run["next"][:-1]])
        scores = model(tokens, use_cache=False).logits[0, len(run["prompt"]) - 1 :]
        for ours, theirs, margin in zip(scores.argmax(-1).tolist(), run["next"], run["margin"]):
            choices += 1
            wrong += ours != theirs
            if margin > expected["clear_margin"]:
                clear += 1
                clear_wrong += ours != theirs
    print(f"{name}: {clear_wrong} of {clear} clear, {wrong} of {choices} in all", flush=True)


def main():
    expected = json.loads((ROOT / "tests/olmoe_reference.json").read_text())
    model = reference.build(convert.Published(sys.argv[1]))
    layers = model.model.layers
    rotary = model.model.rotary_emb

    def with_hooks(name, modules, change):
        hooks = [m.register_forward_hook(lambda module, x, y: change(y)) for m in modules]
        compare(name, model, expected)
        for hook in hooks:
            hook.remove()

    compare("No mistake", model, expected)

    for layer in layers:
        layer.self_attn.scaling *= 128**0.5
    compare("Attention scores not scaled", model, expected)
    for layer in layers:
        layer.self_attn.scaling /= 128**0.5

    routers = [layer.mlp.gate for layer in layers]
    with_hooks(
        "Expert scores add up to 1",
        routers,
        lambda y: (y[0], y[1] / y[1].sum(-1, keepdim=True), y[2]),
    )
    with_hooks("Rotated the other way", [rotary], lambda y: (y[0], -y[1]))
    with_hooks("No rotation", [rotary], lambda y: (torch.ones_like(y[0]), 0 * y[1]))

    norms = [layer.self_attn.q_norm for layer in layers]
    for layer in layers:
        layer.self_attn.q_norm = torch.nn.Identity()
    compare("q not normalized", model, expected)
    for layer, norm in zip(layers, norms):
        layer.self_attn.q_norm = norm

    last = torch.tensor([1.0] * 7 + [0.0])
    with_hooks("Weakest of the 8 experts left out", routers, lambda y: (y[0], y[1] * last, y[2]))
    with_hooks("All experts of layer 7 left out", [layers[7].mlp.experts], lambda y: 0 * y)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
