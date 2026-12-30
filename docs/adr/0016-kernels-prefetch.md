# 0016. On caches, kernels fetch weights a few rows ahead

**Status:** Accepted, 2026-12-29. Replaces one part of [ADR 0014](0014-tiling-and-transfers.md): prefetching one block ahead into L2. Tasks of one weight panel, and fetching one block ahead by DMA, stay as they are. [ADR 0017](0017-blocks-fit-l1.md) limits prefetching to the first pass over a block, and makes blocks fit half of L1. With [ADR 0019](0019-start-apart.md), kernels also prefetch the first rows of a block before they start.

## Context

ADR 0014 has a core prefetch the whole next block into L2 before it starts on the current one. On gem5 that was much slower than the model assumed ([issue 19](https://github.com/pkp124/moe-v/issues/19)), for three reasons:

1. **The next block is evicted before it is used.** Two 128 kB blocks fill the narrow core's 256 kB L2. Fetching block C evicts what was used longest ago, which is B, the block needed next. 78% of the weights had to come from L3 again.
2. **Weights in L2 are still slow.** An in-order core waits for each load. With one token it runs at 2.0 multiply-adds per cycle from L2, against 3.7 from L1.
3. **Prefetching a block does not run in the background.** L1 can wait for 16 lines at a time. After that the core stops, for about 30,000 cycles per 128 kB block. One token's arithmetic takes about 35,000.

## Options

Million cycles for tasks of 128 kB that start in DRAM. There are 8 tasks for each core, or 3 with 16 cores.

| Option | 1 narrow, 1 token | 1 narrow, 8 tokens | 1 + 1, 1 token | 1 + 1, 8 tokens | 8 + 8, 1 token | 8 + 8, 8 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Nothing ahead | 2.77 | 5.01 | 2.78 | 4.01 | 1.56 | 2.27 |
| One block ahead (ADR 0014) | 1.55 | 3.90 | 1.19 | 2.51 | 1.62 | 3.03 |
| One block ahead, blocks of 64 kB | 0.90 | 3.13 | 0.85 | 2.01 | | |
| Hardware stride prefetcher | 0.45 | 1.92 | 0.40 | 1.25 | 0.91 | 1.15 |
| **Kernel fetches 16 rows ahead** | 0.36 | 2.17 | 0.36 | 1.37 | 1.02 | 1.20 |
| Kernel fetches ahead, and one block ahead | 0.56 | 2.42 | 0.53 | 1.52 | 1.22 | 1.84 |

A DMA would also avoid all three problems, but the device doesn't exist yet.

## Decision

**Vector kernels prefetch the weights 16 rows (1 kB) ahead of the row they are working on.** The default schedule fetches no block ahead.

```mermaid
flowchart LR
    d[("DRAM, L3 or L2")] -- "prefetch.r<br/>row k + 16" --> l1["L1"] -- "load<br/>row k" --> v["Multiply"]
```

**Why:**

1. **It is the fastest option for one token** that needs no extra hardware, and close to the stride prefetcher with 8.
2. **It needs no room in L2 for a second block**, so nothing is evicted before it is used.
3. **It works from every level.** Speed is almost the same with weights in L2, L3 or DRAM, except that the wide core with one token is 18% slower from DRAM.

The distance is not critical. With one token, 32 rows are 3% to 4% slower than 16 on one or two cores, and 64 rows 12% to 16%. 8 rows are too few there. On 16 cores, 16 to 64 rows are within 9% of each other, and with one token 8 rows were the fastest (0.89 million cycles against 1.02).

## Consequences

- **Weights that are already in L1 are multiplied 12% to 23% slower**, probably because each prefetch takes a turn on the memory port. Panels of 64 kB or more never fit in L1.
- With many tokens, later passes over a panel pay this too. The model puts the shared list at 1.19 times the ideal time with 128 tokens, above the 1.15 that step 3 asks for. Cutting blocks to fit L1 and prefetching only in the first pass should remove most of it ([issue 18](https://github.com/pkp124/moe-v/issues/18)). Whether to keep 1.15 is for Phani to decide in [issue 9](https://github.com/pkp124/moe-v/issues/9).
- A cache only needs room for one block, so `blocks_ahead` is 0 there. The setting stays for DMA.
- A kernel that reads from a scratchpad needs no prefetch.
- Each panel's prefetches run 1 kB past its end, which is up to 2% more reading. A prefetch never faults.
- Cores without the Zicbop extension ignore the instruction, and run at the speed of "nothing ahead".
- **DRAM bandwidth is now the limit for few tokens on many cores.** 16 cores reach 11 bytes per cycle, but less than half of that when they read at the same offset in blocks 256 kB apart, probably because their reads then fall in the same DRAM banks. With 2 kB of space between panels ([issue 26](https://github.com/pkp124/moe-v/issues/26)), the 8 + 8 system needed 0.58 million cycles instead of 1.02 with one token, and 0.81 instead of 1.20 with 8.

## Evidence

Programs, results and model are in [studies/scheduling](../studies/scheduling/README.md). All times are from gem5's MinorCPU, so use them to compare options only.
