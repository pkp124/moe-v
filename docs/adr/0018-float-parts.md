# 0018. Vector code for the float parts, one version for every VLEN

**Status:** Accepted, 2026-12-29

## Context

Around the int8 matrices, a layer has float parts: the router, `silu`, scaling, quantizing and adding results. They were scalar code. With one OLMoE-sized token on one narrow and one wide core, they and the copying of inputs took at least 30% of the time ([issue 21](https://github.com/pkp124/moe-v/issues/21)). They must keep giving the same bits on every target.

```mermaid
flowchart LR
    q["Quantize inputs"] --> gu["int8:<br/>gate and up"]
    r["Router and<br/>softmax"] --> gu
    gu --> s["Scale, silu,<br/>multiply, quantize"] --> d["int8:<br/>down"] --> a["Scale, add<br/>results"]
```

## Options

**How to write the vector code**

| Option | For | Against |
| --- | --- | --- |
| **Intrinsics, one version for every VLEN** | One file to keep right. The best LMUL is nearly the same at VLEN 256 and 1024 | Up to about 10% slower than with the best LMUL for each length |
| Intrinsics, one version for each VLEN | Each can be tuned | Twice the code, for little speed |
| Plain C, vectorized by the compiler | Least code | Speed depends on the compiler, and it can't reorder sums without changing the bits |

**Layout of the router's weights.** Cycles for each weight, first from DRAM and then for the next token:

| Option | VLEN 256 | VLEN 1024 | Against |
| --- | --- | --- | --- |
| `[expert][input]`, as before, with strided loads | 33, then 30 | 13, then 8.7 | Every weight is in another cache line |
| **`[input][expert]`, with prefetching** | 1.0, then 0.8 | 1.0, then 0.5 | The model converter has to transpose the router |

## Decision

1. **Write the float parts once with RVV intrinsics, for every VLEN.** Plain C stays as the reference, and for cores without vectors. They sit behind one table of functions, as the int8 kernels do.
2. **Store the router as `[input][expert]`.**

**Why:** the int8 kernels need a version for each VLEN because they keep the sums of several tokens in registers. The float parts don't, so one version is enough. The router adds up all experts at once, one input after the other. This keeps the order of every sum, and so its bits, and reads memory in order.

## Consequences

- One OLMoE-sized token takes 19% fewer cycles on a narrow core, 24% on a wide one and 30% on both together. `silu` went from 127 cycles for each value to 9 and 3.
- Multiply and add stay two instructions. A merged one is faster but rounds once, so x86 without it would give other bits.
- Copying the inputs of 8 tokens next to each other now costs nothing that can be measured, so the int8 kernels keep their interface.
- The scalar router is slower than before: 17 cycles for each weight instead of 12. Only cores without vectors use it.
- The choice of experts, the zeroing of sums and the grouping of tokens are still scalar.

## Evidence

[studies/float-parts](../studies/float-parts/README.md), and `kernel_speed` in the gem5 tests.
