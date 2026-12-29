# 0003. Pinned workers and one shared task queue

**Status:** Accepted, 2026-12-29. Replaced by [ADR 0013](0013-scheduling.md), which compares more options.

## Context

RVV does not allow a thread with live vector state to move between cores with different VLENs ([specification](https://docs.riscv.org/reference/isa/v20260120/unpriv/v-st-ext.html)). Experts also receive very different numbers of tokens, and a longer VLEN does not reliably mean a faster core.

## Decision

Pin one worker to each core. Split experts into tasks, put them in one shared queue with the largest first, and let idle workers take the next task. No vector register stays live between tasks.

## Consequences

- Moving work between VLENs is safe, because only tasks move.
- Wrong speed estimates do little harm.
- The queue is a point of contention. Measure it as core counts grow.

## Evidence

Cost model of one OLMoE layer with 128 tokens on 8 narrow and 8 wide cores. A perfect split is 1.00. The columns give a wide core's speed relative to a narrow one.

| Policy | 0.7× | 1.4× | 3.8× |
| --- | --- | --- | --- |
| Equal number of experts per core | 2.12 | 2.02 | 3.89 |
| Experts tied to a class | 1.12 | 1.12 | 1.20 |
| Fixed plan, speeds wrong by 30% | 1.29 | 1.42 | 1.64 |
| **Shared queue** | 1.06 | 1.06 | 1.13 |

The model assumes skewed expert popularity and ignores memory limits.
