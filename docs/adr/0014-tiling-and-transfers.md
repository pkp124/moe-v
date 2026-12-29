# 0014. Tile experts by weight block, and fetch one block ahead

**Status:** Proposed, 2026-12-29

## Context

One OLMoE expert is 6.3 MB in int8, more than a core's L1, L2 or scratchpad can hold. It has to be cut into tiles, and the tiles have to move between memory levels in time. The cut also sets the size of the tasks in [ADR 0013](0013-scheduling.md).

## Options: how to cut

Results are from the layer model, with 1.00 as the best possible time. In brackets: weight bytes read from DRAM, compared with reading each weight once.

| Option | 1 token | 32 tokens | 128 tokens | 512 tokens |
| --- | --- | --- | --- | --- |
| Whole experts | 2.91 | 2.62 | 2.67 | 2.71 |
| Slices of 16 tokens, each using the whole expert | 2.91 | 1.73 | 1.40 (1.5x) | 1.19 (4.5x) |
| **Weight blocks, each used by all of the expert's tokens** | 1.03 | 1.11 | 1.04 | 1.02 |

gem5 agrees. A narrow and a wide core multiplied 48 tokens by one 2 MB matrix in 12.2 million cycles with weight blocks. Slices of 8 tokens took 22.8 million, and slices of 4 took 24.3 million.

## Options: how to move weights

| Option | 1 token | 32 tokens | 128 tokens | Needs |
| --- | --- | --- | --- | --- |
| Caches only | 5.72 | 5.41 | 2.40 | Nothing |
| Hardware stride prefetcher | 1.26 | 1.40 | 1.13 | A prefetcher in the system |
| DMA, started when the core is ready for the task | 1.26 | 1.27 | 1.08 | Scratchpad and DMA |
| **DMA, one block ahead** | 1.03 | 1.11 | 1.04 | Scratchpad for two blocks |
| DMA, two blocks ahead | 1.03 | 1.11 | 1.04 | Scratchpad for three blocks |

A full plan made in advance, as [DORY](https://arxiv.org/pdf/2008.07127) does for fixed networks, is not possible: the work depends on which experts the tokens choose. DORY does show that fetching ahead can hide the transfer time completely.

## Decision

**Cut every expert by weight block.** A block is one 64-wide panel, 128 kB for OLMoE's gate and up matrices. If a block is larger than half of a core's fast memory, cut it in depth too. Fast memory is the core's scratchpad, or its share of L2.

```mermaid
flowchart LR
    e["Expert<br/>6.3 MB"] --> g["gate, up<br/>16 panels each"]
    e --> d["down<br/>32 panels"]
    g --> t["Task<br/>one or more panels x all tokens"]
    d --> t
    t --> k["Kernel<br/>a few tokens at a time"]
```

**Keep each kind of data at a fixed level:**

| Level | Holds | Moved by |
| --- | --- | --- |
| DRAM | All weights | |
| Shared L3, if there is one | Inputs and results of the experts in use | Caches |
| Scratchpad or L2 | Two weight blocks: the current one and the next | DMA or prefetch, one block ahead |
| L1 | The tokens being multiplied and their sums | Caches |
| Vector registers | Running sums | Kernel |

**Only the runtime moves data, through one function**, `fetch(block)`. What it does depends on the system file:

| The system has | `fetch` does |
| --- | --- |
| Scratchpad and DMA | Starts a DMA copy into the free half |
| Caches only | Prefetches the block into L2 with `prefetch.r`, unless hardware already does |

```mermaid
sequenceDiagram
    participant M as DRAM
    participant F as Fast memory
    participant C as Core
    Note over F: half 1 holds block A
    C->>F: compute on block A
    M->>F: block B into half 2
    C->>F: compute on block B
    M->>F: block C into half 1
```

**Only weights go through DMA.** Inputs and results stay in the caches, which keep themselves coherent between cores.

**Why:**

1. **Weight blocks read every weight once.** Token slices read the same expert again for each slice. They also make tasks of 6.3 MB, too large to balance or to hold on chip.
2. **One block ahead is enough.** It recovers most of the time that cores wait for DRAM. A second block ahead costs more scratchpad and gains 1% at best.
3. **Weights are read-only.** With a DMA that isn't coherent ([ADR 0011](0011-dma.md)), they need one cache clean after loading. Copying results by DMA would need cache work every time.

## Consequences

- Weight blocks write separate columns, so no two tasks write the same result.
- Down tasks need all the gate and up results of their expert, so an expert has two stages.
- Cutting a block in depth needs a kernel that adds to existing sums, and an even cut depth. The first two-core system doesn't need it with gate, up and down panels of 128 kB or less.
- Without a prefetcher or DMA, one token runs almost 6 times slower than it could. A prefetcher in the simulated system, or `prefetch.r`, should come before any scheduling study.
- Blocks are not cut again for L1. That would gain up to 25% on a wide core without a prefetcher, but about 1% with one.

## Evidence

The model assumes 36 GB/s of usable DRAM bandwidth, 16 bytes per cycle for each copy, and core speeds measured on gem5. The DMA device doesn't exist yet, so its results are predictions. Model, programs and results are in [studies/scheduling](../studies/scheduling/README.md).
