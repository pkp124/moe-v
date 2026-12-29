# 0006. A synthetic model first, then OLMoE-1B-7B

**Status:** Accepted, 2026-12-29

## Context

gem5 is too slow for a full model. A real model is still needed to show that the design works.

## Options

| Option | For | Against |
| --- | --- | --- |
| **Synthetic, then OLMoE-1B-7B** | Fast tests first, then a fully open MoE with small experts | Real output comes late |
| Synthetic only | Runs on gem5 from start to finish | Doesn't show real expert popularity or text |
| OLMoE from the start | Real from day one | At least 7 minutes per token on gem5 |
| Granite 3.1 1B-A400M | Smaller, so faster | Fewer experts, so it tests scheduling less |
| A larger MoE | Closer to current models | Too slow and too big for simulation |

**Why:** the synthetic model finds mistakes in seconds. OLMoE then adds the uneven expert load that scheduling has to handle: its busiest expert can get [more than seven times the average](https://arxiv.org/pdf/2503.05066).

## Decision

Start with a tiny synthetic model of 2 layers and 8 experts, with 2 active per token. Then run [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0125/blob/main/config.json) in int8, followed by int4.

## Consequences

- OLMoE has 64 experts per layer with 8 active, and no shared expert. Experts are about 68% of the weights used per token.
- There is no real text output until OLMoE runs.
- [Granite 3.1 1B-A400M](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct) is the fallback if OLMoE is too slow.
