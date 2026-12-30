# 0013. Claim tasks in order from one shared list

**Status:** Accepted, 2026-12-29, as the first schedule, and [compared on gem5](#comparison-on-gem5) on 2026-12-30. Others can replace it ([ADR 0015](0015-schedule-separate.md)). Replaces [ADR 0003](0003-shared-task-queue.md).

## Context

- Experts get very different amounts of work. In OLMoE the busiest can get [more than seven times the average](https://arxiv.org/pdf/2503.05066).
- Core speeds differ, and by an amount that depends on where the data is.
- A thread can't move between VLENs, so every option pins one worker to each core and moves tasks instead.
- Data must be fetched before a task runs, so a worker has to know its next task early ([ADR 0014](0014-tiling-and-transfers.md)).
- **After routing, every task of the layer is known.** Nothing is discovered while it runs.

## Options

| Option | How it works | Used by |
| --- | --- | --- |
| Equal split | Every core gets the same amount of work in advance | Simple parallel loops |
| Planned split | Work is divided in advance by measured core speed | [BLIS on big.LITTLE](https://arxiv.org/pdf/1506.08988), static version |
| **Shared list** | Tasks are sorted once. Each worker takes the next one by adding 1 to a shared counter | [KTransformers](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf) (shared queue), [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ggml-cpu.c) (counter for each expert) |
| Work stealing | Each worker has its own queue and takes from another's when it is empty | Cilk, many task libraries |
| A list per processor | A shared list for each processor. An empty one takes from the other | Systems with memory attached to each processor |

Time for one OLMoE layer on 8 narrow and 8 wide cores, where 1.00 is the best possible. These are model results, and differences below about 0.03 mean nothing. They assumed more DRAM bandwidth than the simulated system has. With the measured bandwidth the shared list in mixed order is still among the fastest ([new results](../studies/scheduling/results-model.txt)):

| Option | 1 token | 32 tokens | 128 tokens | 128 tokens, wide cores 3.8x as fast |
| --- | --- | --- | --- | --- |
| Equal split | 1.03 | 1.75 | 1.68 | 2.40 |
| Planned split, speeds known exactly | 1.02 | 1.21 | 1.01 | 1.01 |
| Planned split, speeds 10% off | 1.02 | 1.22 | 1.15 | 1.17 |
| Planned split, speeds 30% off | 1.02 | 1.55 | 1.48 | 1.58 |
| Shared list, largest first | 1.03 | 1.21 | 1.01 | 1.01 |
| **Shared list, mixed order** | 1.03 | 1.12 | 1.01 | 1.02 |
| Work stealing, largest first | 1.03 | 1.18 | 1.01 | 1.02 |
| Work stealing, mixed order | 1.03 | 1.13 | 1.01 | 1.02 |
| A list per processor, mixed order | 1.03 | 1.10 | 1.01 | 1.01 |

"Off" means that narrow cores are believed to be that much faster than they are, and wide cores that much slower.

**The shared list, work stealing and a list per processor are equally fast.** The choice between them rests on cost and simplicity.

Cycles to get one task, measured on gem5 without the timer's own 14 cycles:

| Method | 2 cores, with work between claims | 16 cores, a claim every 1,350 cycles or more | 16 cores, all at once |
| --- | --- | --- | --- |
| **Shared counter** | 39 | 19 | 80 |
| Shared queue with a lock | 47 | 706 | 2,875 |
| Work stealing, own queue | 19 | 20 | 20 |
| Work stealing, taking from another | 13 | 52 | 95 |

## Decision

Use one shared list with an atomic counter, not a queue with a lock.

**Why:**

1. **Static plans are out.** They match the best only when core speeds are known exactly. Errors of 10% already cost about 15%, and a core's speed changes with where its data is.
2. **Work stealing gains nothing here.** Its strengths are tasks that appear while running, cheap access to a worker's own queue, and data left in that worker's cache. Our tasks are all known up front. The shared counter costs under 100 cycles even when 16 cores compete, while a task on a 128 kB block takes over 20,000. And each block of weights is used by one task per layer, so nothing useful is left in a cache.
3. **The shared list is the simplest to test.** It has one counter, and every run hands out tasks in the same order. A stealing queue needs memory fences that are [easy to get wrong](https://bura.brunel.ac.uk/bitstream/2438/11594/1/Fulltext.pdf).

How it runs:

```mermaid
flowchart LR
    r["Routing<br/>tokens per expert"] --> l["List<br/>1. gate and up tasks, mixed order<br/>2. down tasks, mixed order"]
    l --> c(["Counter + 1"])
    c --> w["Worker<br/>runs one task,<br/>fetches data for the next"]
    w --> c
    w --> m["Add the results<br/>in expert order"]
```

- **Mixed order** alternates tasks that have many tokens with tasks that have few. Tasks with many tokens keep cores busy, and tasks with few keep DRAM busy, so running both at once uses the two together. Largest first, as in ADR 0003, does one and then the other.
- A worker that fetches by DMA claims one task ahead, so its data can arrive in time. On caches it claims none ahead ([ADR 0016](0016-kernels-prefetch.md)). A claimed task is never taken back.
- A down task waits until its expert's gate and up tasks are done, tracked by one counter for each expert. Every task waits only for tasks earlier in the list, and workers run theirs in list order, so they can't block each other forever.
- Handing out tasks stays behind one function, `next_task`, so another method can be tried without touching tasks or kernels.

## Comparison on gem5

One layer of OLMoE's size on 8 + 8 cores, with the real runtime and kernels ([issue 9](https://github.com/pkp124/moe-v/issues/9)). Million cycles from the first task to the last. In brackets: compared with the ideal time, which is every core always multiplying at its speed from L1, or DRAM always busy.

| Schedule | 1 token | 32 tokens | 128 tokens |
| --- | --- | --- | --- |
| **Shared list, mixed order** | **4.58 (1.02)** | **36.7 (1.11)** | **70.9 (1.38)** |
| Shared list, largest first | 4.64 (1.03) | 38.3 (1.16) | 74.3 (1.45) |
| Two ends: wide cores take the largest tasks, narrow cores the smallest | 4.61 (1.03) | 36.4 (1.10) | 68.9 (1.34) |
| Own list from the planned split, then help others | 4.63 (1.03) | 37.6 (1.13) | 73.3 (1.43) |
| Planned split, by measured core speed | 5.75 (1.28) | 47.9 (1.45) | 94.7 (1.84) |
| Same work for each core | 4.58 (1.02) | 46.1 (1.39) | 134.6 (2.62) |
| Same number of experts for each core | 7.67 (1.71) | 60.2 (1.82) | Not measured |

- **The shared list is the right choice.** With 128 tokens it takes 47% less time than the same work for each core, and 25% less than a planned split. With one token, the same work for each core is as fast, and the same number of experts is slow because all 8 experts go to the 8 narrow cores.
- **Plans fail because speeds aren't fixed.** The planned split assumes that a wide core does 2.3 times the work of a narrow one. With the shared list it was 2.0 with 128 tokens, and about 1 with one token, when every core waits for DRAM. The plan uses the speeds with 8 tokens in every case. Cores with a list of their own also seem to do their small tasks at the same time, and then all wait for DRAM together.
- **Mixed order beats largest first** by 4% to 5% with 32 and 128 tokens. The model expected 2% and 10%. A second random draw of experts with 32 tokens gave the same 4%.
- **Scheduling costs almost nothing.** With the shared list, cores wait 0.1% to 0.2% of the time for the last task, and spend 0.04% to 0.3% taking tasks:

| Cores | 1 + 1 | 2 + 2 | 4 + 4 | 8 + 8 |
| --- | --- | --- | --- | --- |
| Time spent taking tasks, 1 token | 0.31% | 0.28% | 0.18% | 0.10% |
| Cycles for each call of `next_task`, with the timer's own 14 | 110 | 115 | 131 | 134 |

**With 128 tokens the shared list still takes 1.38 times the ideal time, not the 1.15 that was the goal.** The whole layer takes 1.47 times the ideal. The time goes to work inside the tasks, which every schedule has. This comes from a separate run with timers:

| Where 71.2 million cycles go, average for each core | Million cycles |
| --- | --- |
| Multiplying, at the speed from L1 | 52.6 |
| Multiplying slower than that, because weights, inputs and sums come from further away | 8.1 |
| Copying inputs next to each other | 4.2 |
| Setting sums to zero | 2.0 |
| Float parts: scaling, `silu`, and multiplying gate by up | 3.0 |
| Everything else, such as waiting for gate and up tasks | 1.3 |

The model missed this because it assumes that inputs and results are free. The first row is more than the ideal of 51.4, because the narrow cores did a larger share than their speed suggests.

**Two ends is 3% faster** with 128 tokens and 1% with 32, but 1% slower with one. Narrow cores do the small tasks, which wait for DRAM anyway. It is not the default, because it has to know which cores are fast, and it has been measured on one system only.

## Consequences

- Scheduling matters most for prompts. With a single token, DRAM is the limit, and every method that lets cores help each other comes within a few percent. So does the same work for each core.
- With 32 tokens, DRAM is the limit, and the shared list still takes about 11% more than the ideal time.
- To get closer to the ideal time, the tasks have to get faster, not the schedule ([issue 34](https://github.com/pkp124/moe-v/issues/34)).
- **Move to a list per processor** if claims take more than 1% of the time, or if memory becomes attached to processors. **Move to work stealing** if tasks start to appear while others run.

## Evidence

The model and the gem5 programs are in [studies/scheduling](../studies/scheduling/README.md). `schedules.c` there is the comparison on gem5.
