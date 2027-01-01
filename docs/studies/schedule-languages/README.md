# What other systems let users schedule

A survey of documentation and papers from 2027-01-01, made to decide the scope of schedule policies, first called the schedule IR ([issue 16](https://github.com/pkp124/moe-v/issues/16)). The decision is in [ADR 0022](../../adr/0022-schedule-rules.md).

**None of the MoE frameworks checked here documents a way for users to write their own rule for sharing out a layer's expert work once the tokens have chosen their experts.** They offer settings, built-in policies and maps of where experts live. Scheduling languages do offer full control over tiling, but most fix the plan before the run, when nobody knows yet how many tokens each expert gets.

**Chosen scope (2027-01-01):** rules that are applied after routing, plus a C function for anything the rules can't say.

The gain is control and portability more than speed. On the simulated 8 + 8 core system, the best schedule tried is only 3% faster than the default with 128 tokens.

## What a MoeV user can change today

| Area | Free to change | Fixed for now |
| --- | --- | --- |
| System | Cores, vector length, caches, DRAM, in one YAML file | Handwritten int8 kernels exist for VLEN 256 and 1024. Copying into scratchpads is not built. All processors share one memory |
| Model | Sizes, layers, number of experts, experts per token, in one weights file | The structure of OLMoE, with int8 matrices |
| Schedule | Block size, blocks fetched ahead, task order, start offset, allowed cores for each expert, or a C function that hands out tasks | One task is one 64-wide weight panel with all of its expert's tokens |

The schedule is a [C struct](../../../include/moev/schedule.h), so changing it means compiling again. Cores are allowed by expert number, not by how busy the expert is. A rule such as "busy experts go to wide cores" therefore needs C code.

Every valid schedule gives the same output bits. That makes it safe to open scheduling up to users: a bad schedule can be slow or refused, but not wrong.

## MoE frameworks

| Framework | Where experts live | How a layer's work is shared out | Tile sizes |
| --- | --- | --- | --- |
| [vLLM](https://docs.vllm.ai/en/v0.33.0/serving/expert_parallel_deployment/) | Number of spare expert copies, and how often to rebalance. One documented policy | Built in. Users can replace the [request scheduler](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/), which works on whole requests, not experts | Not documented |
| [SGLang](https://docs.nvidia.com/dynamo/archive/0.7.1/backends/sglang/expert-distribution-eplb.html) | A starting map from a file, then periodic rebalancing | A choice of built-in methods. [One](https://lmsys.org/blog/2026-06-26-waterfill-lplb) solves a small optimization for every layer and batch, using the real token counts | Not documented |
| [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/1.4.0rc6/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.html) | **A full map in YAML**: which expert sits in which slot, for each layer. Or automatic | Built in | [Most tokens per MoE call](https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/MoeConfig.html) |
| [KTransformers](https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/kt-kernel/experts-sched-Tutorial.md) | CPU or GPU, by one of four named strategies. [YAML rules](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf) match parts of the model by name | Built-in queue on the CPU. Users can set how many experts finish late | Built in, sized to fit L2 |
| [llama.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/cli/README.md) | CPU or GPU, by a pattern on tensor names, plus a GPU cache for experts | Built in. Users can set threads, core masks, and the CPU's share of cache misses | Batch size only |
| [Tenstorrent TT-NN](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.sparse_matmul.html) | Memory placement for each tensor | A mask made at run time skips unused experts. The plan itself is fixed | **[Full tile plan](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.MatmulMultiCoreReuseMultiCastProgramConfig.html)**: blocks, sub-blocks, output per core and which cores |
| [DALI](https://arxiv.org/html/2602.03495v1) (research) | A GPU cache that follows recent use, with settings for its size and window | Gives each expert to CPU or GPU by estimated time, after routing | Not described |

- **"Scheduling" mostly means where experts live.** That matters when each node has its own memory and moving an expert is expensive. In MoeV every core can read every weight, so there is nothing to place until memory is attached to processors.
- **Sharing work dynamically does pay off.** KTransformers reports up to 1.83 times faster prompt processing from its task queue, and little effect when generating single tokens. MoeV's own measurements show the same pattern.
- **Some options change the answers.** In KTransformers, late experts feed a later layer. With six of them, average LiveBench accuracy dropped by 0.5%.
- **Mixed vector lengths are still unusual.** On SpacemiT's K3, with VLEN 256 and 1024 cores, mainline Linux [uses only the VLEN 256 cores](https://lpc.events/event/20/contributions/2479/attachments/2178/4814/LPC2026-Heterogeneous-RISC-V-Cores-in-Linux-SpacemiT-202610.pdf). With the vendor's kernel, users pin programs to the others by hand.

## Schedule and tiling languages

| System | What the user writes | Can it react to token counts? | Worth borrowing |
| --- | --- | --- | --- |
| [Halide](https://halide-lang.org/docs/tutorial/lesson_24_async.html) | Tiling, threads and double buffers, apart from the algorithm | No, loops are planned at compile time | Double buffering as one scheduling word |
| [MLIR transform dialect](https://arxiv.org/html/2409.03864v2) | A script that tiles and rewrites code, with sizes as parameters | Not covered in the paper | Checks between steps, and parameters that a tuner can search |
| [Exo 2](https://arxiv.org/pdf/2411.07211) | Python functions built from about 46 checked steps | No, it lacks control that depends on values | Users can add their own scheduling operations |
| [Timeloop](https://timeloop.csail.mit.edu/previous_versions/timeloop-accelergy-v3/timeloop/input-formats/mapping) | YAML with loop order, tile sizes and what each memory keeps | No, a fixed mapping | A mapping file apart from the hardware file, checked against its capacities |
| [Stream](https://arxiv.org/html/2212.10612v2) | Hardware and model. It searches for the mapping itself | Not covered, shapes are fixed | Searching for a schedule automatically |
| [Legion](https://legion.stanford.edu/tutorial/custom_mappers.html) and [Mapple](https://arxiv.org/html/2507.17087v2) | Functions or short rules for where tasks and data go | Yes, the runtime calls them | **Short rules on top of a code interface.** Mapple needs about 14 times less code than Legion's C++ |
| [StarPU](https://git.microlab.ntua.gr/exa2pro/starpu-max/raw/ft_checkpoint/doc/doxygen/chapters/320_scheduling.doxy) | The name of a policy, in an environment variable | Yes, tasks are placed while running | Named policies, some using measured speeds and transfer times |
| [STeP](https://arxiv.org/html/2511.07776v2) (research) | A dataflow program whose tile sizes can vary at run time | **Yes, built for it** | Tiles that follow the token count |
| [sched_ext](https://docs.kernel.org/7.3/scheduler/sched-ext.html) in Linux | A scheduler loaded into the running kernel | Yes | Only a name is required, and errors or stalls fall back to the default |

- **STeP is the closest match for tiling.** In simulation, tiles that follow the token count ran Mixtral 1.65 times faster with the same on-chip memory. MoeV already does this in one direction, because each task takes all the tokens of its expert.
- **Legion is the closest match for the interface.** It also promises that the user's choices change speed, not results.

## What MoeV could offer

```mermaid
flowchart LR
    b["<b>Before the batch</b><br/>known: model, system,<br/>expert use in earlier runs<br/><br/>expert maps, Halide, MLIR,<br/>Timeloop, Tenstorrent"]
    a["<b>After routing</b><br/>known: tokens per expert,<br/>every task of the layer<br/><br/>SGLang and DALI, built in<br/>MoeV schedule rules"]
    w["<b>While tasks run</b><br/>known: which cores are free,<br/>and real speeds<br/><br/>KTransformers, StarPU,<br/>MoeV's shared list"]
    b --> a --> w
```

| Kind of control | Example | What is known about its value | Suggested |
| --- | --- | --- | --- |
| Cut by weights | Block size | Large. In the layer model, whole experts take 2.5 times as long as weight panels | First version |
| Split into smaller tasks | A panel cut by tokens or by depth, for several cores | No gain on 16 cores. On 512 cores, whole panels take [twice as long as needed](../scheduling/results-many-cores.txt) in the model | First version |
| Place | Busy experts on wide cores | Large if done badly. A fixed split by core speed takes 34% longer than the shared list | First version, as a preference that idle cores may ignore |
| Order | Narrow cores start with the small tasks | Small: 3% to 5% | First version |
| Fetch | Blocks copied ahead into a scratchpad | Large in the model, but the copying is not built yet | First version in the file, useful once scratchpads work |
| Pipeline | One core makes gate and up results, another does down | Not measured | Later. Needs named tasks and buffers between cores |
| Copies of experts | Busy experts stored in two memories | None while all cores share one memory | When memory is attached to processors |
| Late or skipped experts | Use some results a layer later | Faster elsewhere, but changes the answers | Leave out |
| Loops inside kernels | Unrolling, register use | Belongs to the kernels | Leave out |

MoeV's numbers are for 128 tokens on 8 narrow and 8 wide cores, from [ADR 0013](../../adr/0013-scheduling.md) and [ADR 0014](../../adr/0014-tiling-and-transfers.md).

## Scope options

| Option | Users can | For | Against |
| --- | --- | --- | --- |
| Settings and named schedules | Pick a schedule and set its numbers in a file | Least work, and hard to misuse | Much like the existing frameworks. New ideas need C code |
| **Rules after routing, plus a C function** (chosen) | Write short rules that use token counts, core types and memory sizes | Fills the gap, can be checked before a run, and the C function covers the rest | Needs a small language and a checker |
| A full language for tasks and data movement | Describe every task, buffer and transfer, including pipelines | The most freedom | Much more to design, and its extra speed is unproven |

The chosen option can grow towards the full language if pipelining proves useful. Its design is worked out in [issue 16](https://github.com/pkp124/moe-v/issues/16).

## Limits

- The frameworks were not run, and their source code was not searched, so "not documented" does not mean impossible.
- Speedups are the authors' own, on their own hardware. They can't be compared with each other or with MoeV.
- The SGLang settings come from NVIDIA's Dynamo documentation and the StarPU ones from a copy of its manual, so both may lag behind the current versions.
- MoeV's numbers come from gem5 and a layer model, not from a real chip.
