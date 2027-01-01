# 0020. OLMoE outside the experts: int8 matrices, float for the rest

**Status:** Accepted, 2026-12-30

## Context

MoeV has the MoE layer. To run [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0125/blob/main/config.json) it also needs the parts around it ([issue 24](https://github.com/pkp124/moe-v/issues/24)). They must give the same bits on every target.

```mermaid
flowchart LR
    t["Token"] --> e["Embedding"] --> n1
    subgraph layer["16 layers"]
        n1["Normalize"] --> a["Attention<br/>16 heads"] --> p1((+)) --> n2["Normalize"] --> m["MoE layer<br/>(built)"] --> p2((+))
    end
    p2 --> n3["Normalize"] --> o["Output layer<br/>50,304 scores"] --> b["Best score:<br/>next token"]
```

Inside attention:

```mermaid
flowchart LR
    x["Input"] --> q["q matrix"] --> qn["Normalize"] --> qr["Rotate by<br/>position"] --> s["Scores against all<br/>earlier keys, times<br/>1 / sqrt(128)"]
    x --> k["k matrix"] --> kn["Normalize"] --> kr["Rotate by<br/>position"] --> kc[("Keys")] --> s
    x --> v["v matrix"] --> vc[("Values")] --> w
    s --> sm["Softmax"] --> w["Weighted sum<br/>of values"] --> om["o matrix"]
```

Weights read for each generated token:

| Part | Million weights | Share |
| --- | --- | --- |
| Experts | 805 | 68% |
| Attention matrices | 268 | 23% |
| Output layer | 103 | 9% |
| Router | 2 | 0.2% |

## Options

**Attention matrices and output layer**

| Option | Cycles per layer for the attention matrices, from L1, VLEN 256 and 1024 | Seconds per token on QEMU, one thread | All weights |
| --- | --- | --- | --- |
| **int8, with the kernels of the experts** | 3.5 M and 1.5 M | 6.6 and 6.7 | About 7.3 GB |
| Float | 17 M and 10 M | 8.2 and 8.8 | About 8.4 GB |

These are calculated from measured speeds. QEMU's speed varied by up to 50% between runs, so its difference is not certain, but the one in cycles is large. For comparison, the experts of a layer take 10.5 and 4.6 million cycles for one token. Float would be more accurate, but by little: see the consequences.

**Rounding in the rest: normalization, rotation, attention scores, softmax**

| Option | For | Against |
| --- | --- | --- |
| **Float, with the functions of the MoE layer** | Nearly all of it exists. At 256 tokens it is 17 million multiplications per token, 1.4% of the total | Keys and values take 262 kB for each token |
| int8 keys and values | A quarter of that memory | One more place that loses accuracy, and new kernels |

**Sharing the work between cores**

| Option | For | Against |
| --- | --- | --- |
| **Panels of the matrices as tasks in the shared list, and heads taken from a counter** | Uses the runtime that exists. Faster on several cores | A little more code than one core |
| One core does everything but the experts | Least code | A third of the weights would be read by one core while the others wait |

**Weights file**

| Option | For | Against |
| --- | --- | --- |
| **Our own flat file, already in panels** | Mapped into memory and used in place. Loading only checks a header and sets pointers, so firmware can do it too | Other tools can't read it |
| Safetensors | A standard | Needs a JSON parser in C, and doesn't align data to cache lines |
| GGUF | A standard in llama.cpp | A larger parser, and its int8 format is not our layout |

**Text**

| Option | For | Against |
| --- | --- | --- |
| **Prompts stored as token numbers, and text made by a script** | No code in C | The program itself can't take text |
| Tokenizer in C | Text in, text out | Needs Unicode rules and a vocabulary of 50,000 entries, and tests nothing about MoeV |

## Decision

1. **The q, k, v, o and output matrices are int8** with one scale for each output, and use the panels and kernels of the experts. Inputs get one scale for each token, as in the MoE layer.
2. **Everything else is float.** The embedding is a float table too: int8 would save 0.3 GB of 7.3.
3. **Square roots are allowed** next to `+ - * /`. IEEE 754 defines their result exactly, so they give the same bits on every target. Compilers must use the instruction, not a C library (`-fno-math-errno`).
4. **The converter computes the sines and cosines** for all 4,096 positions and stores them with the weights (2 MB). They then need no code and can't differ between targets.
5. **Keys are stored as `[head][input][position]`** and values as `[head][position][input]`. Scores for all earlier positions are then added up at once, one input after the other, as the router does ([ADR 0018](0018-float-parts.md)).
6. **Scores are multiplied by 1 / sqrt(128)** after they are added up and before softmax, where 128 is the number of values in a head. This order is part of the design, because another one gives other bits.
7. **All cores share the work**: matrix panels through the shared list, and heads through a counter.
8. **Weights are one flat file in the final layout.** Prompts are stored as token numbers.

**Why:** the matrices hold nearly all of the work, and the int8 path for them is built, fast and exact. The rest is small, so the simplest version that keeps the same bits is enough.

## Consequences

- Attention needs one new vector function, for the rotation. Its scores and sums use the router's sum, which gets a distance between rows and a factor as arguments.
- With weights in DRAM, attention for the first token takes 6.6 million cycles on a core with VLEN 256 and 5.8 with VLEN 1024. Reading the weights limits both, as it does for the experts. With 255 earlier tokens it takes 1.2 and 1.0 million more ([measurements](../studies/olmoe-parts/README.md#attention-on-gem5)).
- Computing several prompt tokens at once needs no mask. Each token only reads as many positions as came before it, and itself.
- The sums of squares in normalization are added in order. That is four rows of 2,048 values for each layer and token. gem5 measures 1.9 cycles for each value at VLEN 256 and 0.6 at VLEN 1024, with 1,024 values in L1.
- **Accuracy:** int8 could have lost too much. Models with this kind of feed-forward layer have a few tokens with very large values. [A study](https://arxiv.org/pdf/2405.14428) found that one scale for all tokens suffers from them, but that one scale for each token, as here, loses almost nothing. For OLMoE, the int8 model chooses the same next token as the published one in 93% of the cases, and its loss goes from 2.44 to 2.47 ([study](../studies/int8-accuracy/README.md)).
- The reference run and MoeV round differently in float. Through the int8 steps this changes scores by more than expected, so MoeV has to make the same choice wherever the reference wins clearly, and in at least 120 of all 128 cases ([study](../studies/int8-accuracy/README.md#the-reference-run)).
- On QEMU with 4 threads, OLMoE takes about 2 seconds for each token. It makes 125 of 128 choices like the reference, and all clear ones.
- The full model needs a 7.3 GB file, so CI runs a small random model through the same code.

## Evidence

[studies/olmoe-parts](../studies/olmoe-parts/README.md) and [studies/int8-accuracy](../studies/int8-accuracy/README.md). The structure follows [the model's code in transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/olmoe/modular_olmoe.py).
