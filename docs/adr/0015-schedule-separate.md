# 0015. Keep schedules out of the system file

**Status:** Accepted, 2026-12-29

## Context

Users should be free to decide how work runs on a system. Scheduling choices, such as tile sizes, core affinity and fetching ahead, are easy to mix into the system file, because they depend on the hardware. One system can run many schedules, though, and one schedule can suit many systems.

## Options

| Option | For | Against |
| --- | --- | --- |
| Scheduling fields in the system file | One file | A new schedule looks like new hardware, and the simulated system would be rebuilt for it |
| Choices spread through the runtime | Nothing to design | Changing the schedule means editing several places |
| **One struct and one function in the runtime** | Every choice sits in one place, and code can do anything | Changing it means compiling again |
| A schedule IR, in a file of its own | The most flexible, and can be changed and checked without code | There is no runtime yet, so its contents would be a guess |

**Why:** the struct gives the separation now at little cost. Two or three schedules that really run will show what an IR has to express. The IR is planned in [issue 16](https://github.com/pkp124/moe-v/issues/16).

## Decision

**The system file describes hardware only.** The test: would the field change if the same chip ran a different schedule? If yes, it doesn't belong there.

| System file | Schedule |
| --- | --- |
| Cores, VLEN, memories, latencies, addresses | Which cores may run which task |
| Hardware prefetchers (no field yet) | Software prefetch, and how many blocks to fetch ahead |
| DMA engines, their channels, what they reach and who can program them | What is copied, and when |
| Size of L2 or scratchpad | Size of a weight block, order of tasks |

The `simulation` section stays. It sets up the simulator and says nothing about scheduling.

**The scheduling choices sit in one struct in the runtime.** How an expert is cut into tasks, and that only weights are copied, stay fixed for now. The exact fields are settled with the first runtime, including how `state` is set up after routing:

```c
typedef struct moev_schedule {
    uint32_t block_bytes;         /* 0: fast memory / (blocks_ahead + 1) */
    uint32_t blocks_ahead;        /* blocks fetched before they are needed */
    enum moev_order order;        /* mixed, largest first, or as listed */
    const uint64_t *expert_harts; /* a mask of allowed harts per expert, or NULL for any */

    /* Hands out the next task for a hart, or NULL when there are none. Replaceable. */
    const moev_task *(*next_task)(const struct moev_schedule *schedule, void *state, uint32_t hart);
} moev_schedule;
```

```mermaid
flowchart LR
    sys["System file<br/>hardware only"] --> hdr["Generated header"] --> rt["Runtime"]
    sch["Schedule<br/>struct + next_task"] --> rt
    rt --> k["Kernels"]
```

**The first schedule** uses a shared list in mixed order ([ADR 0013](0013-scheduling.md)) and the tiling of [ADR 0014](0014-tiling-and-transfers.md).

**A schedule can change speed, never results.** The runtime keeps these fixed for every schedule:

- Tasks wait for the tasks they depend on.
- Each result has one writer, and expert results are added in expert order.
- There is one copy of the weights, in 64-wide panels.
- No vector register stays live between tasks.

## Consequences

- Kernels and the system file never change for a new schedule.
- Any valid schedule must give the same bits, which is also how to test one.
- The runtime must refuse a schedule whose blocks don't fit: `blocks_ahead` + 1 blocks have to fit in the core's fast memory. Otherwise a DMA copy could overwrite weights that are still in use.
- A schedule can still make a run hang. To prevent that, every task needs at least one allowed core, `next_task` must hand out every task exactly once, and every worker must get all its gate and up tasks before any down task. The runtime should check the first, and tests must cover the others.
- One shared counter only works if any core may run any task. With `expert_harts`, `next_task` needs a list for each group of cores.
- Work passed directly from core to core (pipelining) doesn't fit these fields. If it is needed, start the IR earlier.
- Some of this will be reworked when the IR arrives. The change should stay inside this one part of the runtime.
