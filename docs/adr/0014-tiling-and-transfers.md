# 0014. Tile experts by weight block, and fetch one block ahead

**Status:** Accepted, 2026-12-29. Changes one consequence of [ADR 0009](0009-memory-levels.md): only the block size follows the size of L2, not the task size. Block size and blocks ahead are settings of the schedule ([ADR 0015](0015-schedule-separate.md)), and this record sets their defaults. [ADR 0016](0016-kernels-prefetch.md) replaces prefetching one block ahead on caches: kernels prefetch a few rows ahead instead, and a block may fill the core's whole share of L2. [ADR 0017](0017-blocks-fit-l1.md) then replaces the block size on caches: half of L1.

## Context

One OLMoE expert is 6.3 MB in int8, more than a core's L1, L2 or scratchpad can hold. It has to be cut into tiles, and the tiles have to move between memory levels in time. The cut also sets the size of the tasks in [ADR 0013](0013-scheduling.md).

## Options: how to cut

Results are from the layer model, with 1.00 as the best possible time. In brackets: weight bytes read from DRAM, compared with reading each weight once.

| Option | 1 token | 32 tokens | 128 tokens | 512 tokens |
| --- | --- | --- | --- | --- |
| Whole experts | 2.91 | 2.67 | 2.53 | 2.51 |
| Slices of 16 tokens, each using the whole expert | 2.91 | 1.75 | 1.30 (1.5x) | 1.10 (4.5x) |
| Slices of 16 tokens, cut by weight block as well | 1.03 | 1.12 | 1.01 (1.5x) | 1.00 (4.5x) |
| **Weight blocks, each used by all of the expert's tokens** | 1.03 | 1.12 | 1.01 | 1.01 |

On gem5, a narrow and a wide core multiplied 48 tokens by one 2 MB matrix in 12.2 million cycles with weight blocks. Slices of 8 tokens took 22.8 million, and slices of 4 took 24.3 million.

## Options: how to move weights

| Option | 1 token | 32 tokens | 128 tokens | Needs |
| --- | --- | --- | --- | --- |
| Caches only | 5.72 | 5.40 | 2.25 | Nothing |
| Hardware stride prefetcher | 1.26 | 1.41 | 1.09 | A prefetcher in the system |
| DMA, started when the core is ready for the task | 1.26 | 1.29 | 1.05 | Scratchpad and DMA |
| **Prefetch into L2, one block ahead** | 1.03 | 1.12 | 1.01 | L2 space for two blocks |
| **DMA, one block ahead** | 1.03 | 1.12 | 1.01 | Scratchpad for two blocks |
| DMA, two blocks ahead | 1.03 | 1.12 | 1.01 | Scratchpad for three blocks |

**Fetching ahead gives the gain, not the DMA itself.** The prefetch row assumes that software prefetch moves data as fast as gem5's stride prefetcher. Measurements on gem5 don't reach that, so [ADR 0016](0016-kernels-prefetch.md) replaces this option.

A full plan made in advance, as [DORY](https://arxiv.org/pdf/2008.07127) does for fixed networks, is not possible: the work depends on which experts the tokens choose. DORY does show that fetching ahead can hide the transfer time completely.

## Decision

**Cut every expert into tasks of one weight panel each**, used by all of the expert's tokens. A panel is 64 columns wide: 128 kB in OLMoE's gate and up matrices, 64 kB in down.

**A core fetches a panel in blocks that fit half of its own fast memory.** Fast memory is the core's scratchpad, or its share of L2. If the whole panel fits, it is one block. If not, the core that claimed the task cuts the panel in depth and works through the blocks in order. Block size is therefore each core's own matter, and the task stays the same for every core.

| Core | Fast memory | Half | A 128 kB panel is |
| --- | --- | --- | --- |
| Narrow, alone on a 256 kB L2 | 256 kB | 128 kB | 1 block |
| Narrow, one of 8 on a 256 kB L2 | 32 kB | 16 kB | 8 blocks |
| Wide, one of 8 on a 512 kB L2 | 64 kB | 32 kB | 4 blocks |

```mermaid
flowchart LR
    e["Expert<br/>6.3 MB"] --> g["gate, up<br/>16 panels each"]
    e --> d["down<br/>32 panels"]
    g --> t["Task<br/>one panel x all tokens"]
    d --> t
    t --> b["Blocks<br/>as large as this core can hold twice"]
    b --> k["Kernel<br/>a few tokens at a time"]
```

**Keep each kind of data at a fixed level:**

| Level | Holds | Moved by |
| --- | --- | --- |
| DRAM | All weights | |
| Shared L3, if there is one | Inputs and results of the experts in use | Caches |
| Scratchpad or L2 | Two weight blocks: the current one and the next | DMA or prefetch, one block ahead |
| L1 | The tokens being multiplied and their sums | Caches |
| Vector registers | Running sums | Kernel |

**Only the runtime moves data, through one function**, `fetch(block)`. What it does depends on the core's memory in the system file:

| The core has | `fetch` does |
| --- | --- |
| Scratchpad and DMA | Starts a DMA copy into the free half |
| Caches only | Prefetches the block with `prefetch.r`, from the Zicbop extension. This is useful even with a hardware prefetcher, which can't know which task comes next |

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

1. **Weight blocks read every weight once.** Slices of tokens that are also cut by weight block are as fast in the model, but read up to 4.5 times as much from DRAM. That is wasted traffic and energy. With a quarter of the assumed DRAM bandwidth it also costs time: 1.31 against 1.10 at 128 tokens.
2. **One block ahead is enough.** It recovers most of the time that cores wait for DRAM. A second block ahead needs more memory and gains nothing measurable.
3. **Weights are read-only.** With a DMA that isn't coherent ([ADR 0011](0011-dma.md)), they need one cache clean after loading. Copying results by DMA would need cache work every time.

## Consequences

- Each task writes its own columns, so no two tasks write the same result.
- Down tasks need all the gate and up results of their expert, so an expert has two stages.
- Cutting a panel in depth needs a kernel that adds to existing sums, and an even cut depth. The first two-core system doesn't need it, but there two blocks fill the narrow core's whole L2. If inputs then push weights out, smaller blocks are needed after all.
- With 16 cores and one token, a DMA with 2 channels raises the time from 1.03 to 1.15. Four channels are enough.
- If one expert's tokens make its tasks too long, they can be sliced by tokens too, at the cost of reading its weights again.
- Without a prefetcher or DMA, one token takes almost 6 times as long as it could. A prefetcher in the simulated system, or `prefetch.r`, should come before any scheduling study.
- Blocks are not cut again for L1. That would gain up to 25% on a wide core without a prefetcher, but about 1% with one.

## Evidence

The tables above come from a model that assumed 36 GB/s of usable DRAM bandwidth. The simulated system reaches about 11. With that number the order of the options stays the same, except that slices cut by weight block fall behind weight blocks at 128 tokens (1.08 against 1.02). [The new results](../studies/scheduling/results-model.txt) replace the tables. The model also assumes 16 bytes per cycle for each copy, and core speeds measured on gem5. The DMA device doesn't exist yet, so its results are predictions. Model, programs and results are in [studies/scheduling](../studies/scheduling/README.md).
