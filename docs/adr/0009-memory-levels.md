# 0009. Caches first, scratchpads later

**Status:** Accepted, 2026-12-29

## Context

The system should have several levels of memory. Caches need no change to kernels. Scratchpads need explicit copies, and in riscv they currently sit on the system bus, where every core can reach them.

## Decision

Start with L1, L2, an optional shared L3 and DRAM. Let the system file describe scratchpads from the start, and add kernels that use them in a later step.

## Consequences

- The fastest on-chip memory is unused at first.
- Task size follows L2 size, read from the generated header.
- Core speed must be measured at each memory level, not once per core.

## Evidence

Cycles to read 512 kB of int8 weights repeatedly on gem5's MinorCPU:

| Cores | No L3 | 2 MB L3 | Saved |
| --- | --- | --- | --- |
| One VLEN 256 | 4.65 million | 3.59 million | 23% |
| One VLEN 1024 | 1.56 million | 1.42 million | 9% |
| Both, shared queue | 1.26 million | 1.00 million | 21% |

The narrow core had a 256 kB L2 and the wide core 512 kB. The wide core was 1.7 times as fast with weights in L1, but 3 times as fast here without L3.
