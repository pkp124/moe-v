#!/usr/bin/env python3
"""Records the tokens that OLMoE chooses with MoeV's int8 weights (ADR 0020).

The model is the one of transformers. Only its matrices are replaced, by int8 ones
that are rounded as in convert.py and multiplied exactly.

MoeV rounds its float parts differently, and every such difference moves some int8
values to the next step. This script measures how much that changes the scores. A
choice counts as clear if it wins by twice the largest change.
"""

import argparse
import hashlib
import json
from pathlib import Path

import convert
import torch
from torch import nn
from transformers import OlmoeConfig, OlmoeForCausalLM
from transformers.models.olmoe.modeling_olmoe import OlmoeRotaryEmbedding

NOISE = 1e-6  # about 10 times the rounding error of a float
NOISY_RUNS = 4
SAFE = 2  # a clear choice wins by this many times the largest change


class Matrix(nn.Module):
    """An int8 matrix. The input gets one scale for each token."""

    def __init__(self, weights):
        super().__init__()
        steps, scales = convert.to_int8(weights)
        self.steps, self.scales = torch.from_numpy(steps), torch.from_numpy(scales)

    def forward(self, x):
        largest = x.abs().amax(-1, keepdim=True)
        steps = x * (127 / largest.clamp(min=1e-36))
        steps = torch.trunc(steps + torch.copysign(torch.tensor(0.5), steps))
        # Whole numbers below 2^53, so the sums are exact.
        sums = steps.double() @ self.steps.double().T
        return sums.float() * (largest / 127 * self.scales)


class Experts(nn.Module):
    def __init__(self, model, prefix, count):
        super().__init__()
        names = ("gate_proj", "up_proj", "down_proj")
        self.experts = [
            [Matrix(model[f"{prefix}{e}.{name}.weight"]) for name in names] for e in range(count)
        ]

    def forward(self, x, chosen, scores):
        y = torch.zeros_like(x)
        for e in chosen.unique().tolist():  # lowest first
            token, place = torch.where(chosen == e)
            gate, up, down = self.experts[e]
            row = down(nn.functional.silu(gate(x[token])) * up(x[token]))
            y.index_add_(0, token, row * scores[token, place, None])
        return y


def build(source):
    """The model of transformers with int8 matrices."""
    config = OlmoeConfig(**source.config)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = OlmoeForCausalLM(config)
    model.model.rotary_emb = OlmoeRotaryEmbedding(config)
    for number, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{number}."
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, Matrix(source[f"{prefix}self_attn.{name}.weight"]))
        layer.mlp.experts = Experts(source, prefix + "mlp.experts.", config.num_experts)
        print(f"layer {number} loaded", flush=True)
    model.lm_head = Matrix(source["lm_head.weight"])
    for name, value in list(model.named_parameters()):
        module = model.get_submodule(name.rpartition(".")[0])
        module.weight = nn.Parameter(torch.from_numpy(source[name].copy()), requires_grad=False)
    return model.eval()


def generate(model, prompt, count):
    """The chosen tokens, and the scores that each was chosen by."""
    cache, given, tokens, scores = None, prompt, [], []
    for _ in range(count):
        out = model(torch.tensor([given]), cache=cache, use_cache=True)
        cache = out.past_key_values
        scores.append(out.logits[0, -1])
        given = [int(scores[-1].argmax())]
        tokens += given
    return tokens, torch.stack(scores)


def noisy_scores(model, prompt, tokens, seed):
    """The same scores, with a small random error after each layer."""
    random = torch.Generator().manual_seed(seed)

    def disturb(module, inputs, output):
        return output * (1 + NOISE * torch.randn(output.shape, generator=random))

    hooks = [layer.register_forward_hook(disturb) for layer in model.model.layers]
    out = model(torch.tensor([prompt + tokens[:-1]]), use_cache=False)
    for hook in hooks:
        hook.remove()
    return out.logits[0, len(prompt) - 1 :]


def win(scores, tokens):
    """By how much the score of each token is above the best other one."""
    tokens = torch.tensor(tokens)[:, None]
    others = scores.scatter(1, tokens, -torch.inf).amax(1)
    return scores.gather(1, tokens)[:, 0] - others


def record(model, prompt, count):
    """A run, and how much noise changes by how much its choices win."""
    tokens, scores = generate(model, prompt, count)
    margin = win(scores, tokens)
    changes = [
        win(noisy_scores(model, prompt, tokens, seed), tokens) - margin
        for seed in range(NOISY_RUNS)
    ]
    run = {"prompt": prompt, "next": tokens, "margin": [round(float(m), 3) for m in margin]}
    return run, torch.cat(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="folder with the published files, or 'random'")
    parser.add_argument("prompts", help="JSON file with a list of texts, or of token lists")
    parser.add_argument("weights", help="what convert.py wrote. Only its checksum is used")
    parser.add_argument("output")
    parser.add_argument("--count", type=int, default=16, help="tokens to generate")
    args = parser.parse_args()

    small = args.model == "random"
    with open(args.weights, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    source = convert.Random() if small else convert.Published(args.model)
    convert.check(source.config)
    prompts = json.loads(Path(args.prompts).read_text())
    if not small:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(f"{args.model}/tokenizer.json")
    model = build(source)
    runs, changes = [], []
    for prompt in prompts:
        text = {}
        if isinstance(prompt, str):
            text["text"] = prompt
            prompt = tokenizer.encode(prompt).ids
        run, change = record(model, prompt, args.count)
        if not small:
            text["next_text"] = tokenizer.decode(run["next"])
        runs.append(text | run)
        changes.append(change)
        print(json.dumps(runs[-1]), flush=True)

    changes = torch.cat(changes)
    typical, largest = float(changes.square().mean().sqrt()), float(changes.abs().max())
    clear = SAFE * largest
    margins = [m for run in runs for m in run["margin"]]
    print(f"noise changes margins by {typical:.3f}, at most {largest:.3f}")
    print(f"{sum(m > clear for m in margins)} of {len(margins)} choices are clear")
    lines = ",\n".join(json.dumps(run) for run in runs)
    Path(args.output).write_text(
        f'{{"weights_sha256": "{digest}",\n"clear_margin": {clear:.3f},\n"runs": [\n{lines}\n]}}\n'
    )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
