# 0009. Caches first, scratchpads later

**Status:** Accepted, 2026-12-29

## Context

The system should have several levels of memory. Caches need no change to kernels. Scratchpads need explicit copies, and in riscv they currently sit on the system bus, where every core can reach them.

## Options

| Option | For | Against |
| --- | --- | --- |
| **Caches first, scratchpads later** | Kernels and runtime can be tested before any copy code exists | The best on-chip memory is idle at first |
| Scratchpads from the start | Tests the final design early | Needs the DMA device, private scratchpads in gem5 and copy code before the first result |
| Caches only | Simplest | Waits on DRAM: a VLEN 1024 core ran one token at 0.4 multiply-adds per cycle from DRAM, against 5.5 from L1 |

**Why:** it separates two kinds of mistakes. When scratchpads arrive, results can be compared with a version that already works.

## Decision

Start with L1, L2, an optional shared L3 and DRAM. Let the system file describe scratchpads from the start, and add kernels that use them in a later step.

## Consequences

- The fastest on-chip memory is unused at first.
- The size of weight blocks follows L2 size, read from the generated header ([ADR 0014](0014-tiling-and-transfers.md)).
- Core speed must be measured at each memory level, not once per core.

## Evidence

Cycles to read 512 kB of int8 weights repeatedly on gem5's MinorCPU:

| Cores | No L3 | 2 MB L3 | Saved |
| --- | --- | --- | --- |
| One VLEN 256 | 4.65 million | 3.59 million | 23% |
| One VLEN 1024 | 1.56 million | 1.42 million | 9% |
| Both, shared queue | 1.26 million | 1.00 million | 21% |

The narrow core had a 256 kB L2 and the wide core 512 kB. The wide core was 1.7 times as fast with weights in L1, but 3 times as fast here without L3.
