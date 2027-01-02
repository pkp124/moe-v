# 0022. Describe schedules with rules that are applied after routing

**Status:** Accepted, 2027-01-01, for the scope. The runtime applies rules. The [design of schedule policies](https://github.com/pkp124/moe-v/issues/16#issuecomment-8293713162) was accepted on 2027-01-02. [tools/policy.py](../policies.md) reads policy files. Cores can share a panel ([ADR 0023](0023-slices.md)). Parallel list building is still to come. Builds on [ADR 0015](0015-schedule-separate.md), and replaces its `expert_harts` masks.

## Context

- Users should control how work is cut, placed, ordered and fetched. Today that means changing a C struct, and writing a C function for anything that depends on how busy an expert is.
- The tokens choose the experts, so the work of a layer is unknown until routing. After routing, all of it is known.
- A [survey](../studies/schedule-languages/README.md) of seven MoE frameworks found settings, built-in policies and maps of where experts live. None documents a way for users to write their own rules for sharing out a layer's expert work after routing.

Requirements:

- A schedule makes sense on a diverse range of systems, and doesn't contain details of one of them. 512 cores with HBM is one example, and a single core is another.
- A user can make small changes, such as one core or one processor that runs only one kind of task.

## Options

| Option | For | Against | Used by |
| --- | --- | --- | --- |
| Settings and named schedules | Least work, and hard to misuse | Every new idea needs C code | vLLM, StarPU |
| **Rules after routing, plus a C function** | Short, uses the real token counts, and can be checked before a run. The C function covers the rest | Needs a small language and a checker | Mapple's rules on top of Legion |
| A full language for tasks and data movement | The most freedom, including pipelines between cores | Much more to design, and its extra speed is unproven | STeP |
| A plan made before the run | Full control of tiling | Doesn't know how many tokens each expert gets | Halide, Timeloop |

## Decision

**A schedule is a file of its own, called a schedule policy, with rules that are applied after routing. A C function can replace the rules.**

```mermaid
flowchart LR
    y["Schedule file<br/>rules"] --> r
    t["Routing<br/>tokens per expert"] --> r["Apply the rules<br/>to the tasks"]
    r --> w["Cores take tasks<br/>while running"]
    f["C function"] -. "instead of rules" .-> w
```

- The first version covers how work is cut into blocks, placed, ordered and fetched ahead.
- Pipelining between cores comes later.
- Schedules still change speed, never results (ADR 0015).

**Why:**

1. **Rules can use what matters.** Token counts decide which tasks are large, and they are only known after routing. Plans made in advance already lost on gem5: a fixed split by core speed took 34% longer than the shared list ([ADR 0013](0013-scheduling.md)).
2. **They contain the simpler option.** A named schedule is a file with rules.
3. **They don't rule out the full language.** It can follow if pipelining proves useful.

## Consequences

- The gain is control and portability more than speed. With 128 tokens on 8 + 8 cores, the best schedule tried is 3% faster than the default.
- There must be a good default, so that people who only bring a model never need a schedule file.
- A checker has to refuse schedules that name missing cores, leave tasks without a core, or use blocks that don't fit.
- The schedules compared in ADR 0013 should all be possible without C code for each. That is the test of the first version.
- Kernels don't change, and the system file still describes hardware only. It has to allow more cores, and HBM as a kind of memory.
- One task per weight panel is too coarse for 512 cores. In [the layer model](../studies/scheduling/results-many-cores.txt), 128 tokens take 2.24 times the best possible time, and 1.04 times if each panel is cut in four. Schedules must be able to split panels between cores.
- One shared list, built by one core, has to become one that many cores can share and build together.

## The rules in the runtime

Rules are constant C tables in [schedule.h](../../include/moev/schedule.h):

| Table | Says |
| --- | --- |
| `moev_list` | Which tasks belong to a list, their order, how they are cut, and whether a divided list shares out work or experts |
| `moev_take` | Which part of which list a core takes from, from which end, and whether it then helps with the other parts |
| `moev_hart_rules` | What a core takes, in order, its speed, its blocks, and its limit |
| `moev_only` | A limit to kinds of work, to some experts, or both. It can have conditions, and a core can have several |

- Tasks are sorted in groups that are equal: one matrix of one expert. Sorting 64 experts means sorting 192 groups instead of 4,096 tasks.
- Cores that share a part have the same part number. The runtime doesn't know why they share it: a tool can number parts by core, cluster, processor or memory.
- A core can take from a list twice, first its own part and later those of others. It can then finish all work near it before it helps.
- Each part of a list has one counter, on its own cache line. A core that only looks whether a part is empty doesn't write to it.
- All seven schedules that [ADR 0013](0013-scheduling.md) compared can be written as tables.
- A limit also covers a core's share of routing, normalizing and adding results. Core 0 still makes the task lists and finds the best score of a model, whatever its limit.
- At least one core must be allowed to do each of these shared jobs, and one the heads of attention. Otherwise the run is refused.
- A `next_task` function still works, with or without rules. With rules, the runtime reports tasks that it gave to a core that may not run them.

Million cycles for one layer of OLMoE's size on gem5 with 8 + 8 cores, from `schedules.c` in the [scheduling study](../studies/scheduling/README.md), with one random draw for each row:

| Tokens | Before rules existed | Built-in schedule now | One mixed list, as rules |
| --- | --- | --- | --- |
| 1 | 4.98 | 4.97 (-0.1%) | 5.02 (+0.8%) |
| 8 | 23.69 | 23.79 (+0.4%) | 23.65 (-0.2%) |
| 32 | 39.00 | 39.23 (+0.6%) | 39.01 (0.0%) |
