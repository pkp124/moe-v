# 0013. Claim tasks in order from one shared list

**Status:** Accepted, 2026-12-29, as the first schedule. Others can replace it ([ADR 0015](0015-schedule-separate.md)). Replaces [ADR 0003](0003-shared-task-queue.md).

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

## Consequences

- Scheduling matters for prompts. With a single token, DRAM is the limit and every method comes within a few percent.
- Around 32 tokens, about 12% is still lost, because compute and DRAM are both near their limit. Mixed order is a model result and should be tested on gem5.
- **Move to a list per processor** if claims take more than 1% of the time, or if memory becomes attached to processors. **Move to work stealing** if tasks start to appear while others run.

## Evidence

The model and the gem5 programs are in [studies/scheduling](../studies/scheduling/README.md). The scheduling study repeats the comparison on gem5 with the real runtime.
