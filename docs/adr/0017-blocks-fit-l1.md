# 0017. On caches, cut weight panels into blocks that fit L1

**Status:** Accepted, 2026-12-29. Replaces the block size for caches in [ADR 0014](0014-tiling-and-transfers.md) and [ADR 0016](0016-kernels-prefetch.md), where a block may fill the core's share of L2. Blocks for scratchpads stay as they are.

## Context

A weight panel of OLMoE is 128 kB or 64 kB. With 8 cores on one L2, that is more than a core's share, so the runtime refused such a schedule ([issue 18](https://github.com/pkp124/moe-v/issues/18)). A panel has to be cut in depth.

The size of the blocks also sets the speed. A kernel goes through the weights once for every 2 tokens (VLEN 256) or 8 tokens (VLEN 1024). If the block doesn't fit in L1, every pass has to fetch the weights again.

```mermaid
flowchart LR
    subgraph p["Panel, 128 kB"]
        b1["Block 1<br/>16 kB"]
        b2["Block 2"]
        b3["..."]
    end
    b1 -- "first tokens:<br/>fetch and multiply" --> l1["L1"]
    l1 -- "other tokens:<br/>multiply only" --> s[("Sums of all tokens,<br/>256 bytes each")]
```

## Options

Million cycles on gem5 for 3 tasks of 128 kB for each core, with weights that start in DRAM:

| System | Tokens | Whole panel, as today | 8 kB | **16 kB, half of L1** | 32 kB, all of L1 |
| --- | --- | --- | --- | --- | --- |
| 1 narrow | 1 | 0.141 | 0.147 | 0.140 | 0.139 |
| | 8 | 0.825 | 0.725 | 0.719 | 0.793 |
| | 32 | 3.32 | 2.77 | 2.76 | 3.12 |
| 1 wide | 1 | 0.124 | 0.128 | 0.121 | 0.119 |
| | 8 | 0.334 | 0.346 | 0.337 | 0.336 |
| | 32 | 1.32 | 1.28 | 1.28 | 1.44 |
| 1 + 1 | 1 | 0.143 | 0.149 | 0.144 | 0.142 |
| | 8 | 0.559 | 0.488 | 0.481 | 0.530 |
| | 32 | 2.23 | 1.85 | 1.84 | 2.09 |
| 8 + 8 | 1 | 0.905 | 0.867 | 0.829 | 1.055 |
| | 8 | 1.21 | 1.26 | 1.30 | 1.26 |
| | 32 | 2.85 | 2.64 | 2.65 | 2.56 |

The first column prefetches in every pass. The others prefetch only in the first.

Two sizes of block, one for L2 and a smaller one for L1, would add nothing: once a block is in L1, no pass reads L2 for weights.

## Decision

**On caches, a block fills at most half of the core's L1.** The other half is for inputs and sums. The kernel prefetches only in its first pass over a block.

**Why:**

1. **It is the fastest size, or within 1.5% of it, on one and two cores.** One narrow and one wide core take 18% less time with 32 tokens.
2. **It needs no second level of cutting**, and no room in L2.
3. **Every panel can run on every core**, however many share an L2.

## Consequences

- With 128 tokens, the layer model puts the shared list at 1.15 times the ideal time instead of 1.19, just at the limit of step 3.
- **On 8 + 8 cores with 8 tokens it is 8% slower than whole panels.** The likely reason is that cores read the same DRAM banks at the same time, which [issue 26](https://github.com/pkp124/moe-v/issues/26) deals with. With [ADR 0019](0019-start-apart.md), 16 kB is the best size there as well, or within 2% of it.
- Kernels add to existing sums, so callers set them to zero first. A new argument says in which passes to prefetch.
- With many tokens, a wide core does 10.0 multiply-adds per cycle, against 10.9 when everything stays in L1. Inputs and sums that come from L2 explain about half of that. The rest is not explained.
- Blocks are a multiple of two inputs, because kernels take inputs in pairs.
- A schedule can still set another block size.

## Evidence

`block_size.c`, its results and the model are in [studies/scheduling](../studies/scheduling/README.md). It reads inputs in place. The layer first copies the inputs of each token, which cost up to 15% on a wide core until [ADR 0018](0018-float-parts.md).
