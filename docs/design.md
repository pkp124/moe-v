# MoeV design

MoeV runs mixture of experts (MoE) models on RISC-V systems whose cores have different vector lengths (VLEN). Each expert is split into small tasks that any core can take. Threads never move, one copy of the weights serves every core, and each VLEN has its own kernels.

Decisions and their reasons are in the [ADRs](adr/README.md).

## System view

```mermaid
flowchart LR
    yaml["System description<br/>(YAML)"] --> gen["Generator"]
    gen --> gem5["gem5 system"]
    gen --> hdr["C header:<br/>core classes, memory levels"]
    gen --> ld["Linker memory map"]
    gen --> qemu["QEMU options,<br/>one process per VLEN"]
    hdr --> rt["MoeV runtime"]
    sch["Schedule<br/>struct + next_task"] --> rt
    ld --> fw["Bare-metal firmware"]
    rt --> fw
    k["Kernels, one variant per VLEN"] --> fw
    fw --> gem5
```

The runtime and kernels know nothing about gem5. They see only the generated header.

The system description holds hardware only. Scheduling choices sit in the schedule, which can be replaced without touching kernels or the system file, and never changes results. See [ADR 0015](adr/0015-schedule-separate.md).

## Concepts

| Concept | Meaning | Rule |
| --- | --- | --- |
| Core class | Cores with the same VLEN and measured speed | `vlenb` is checked on every core at start-up |
| Worker | One thread pinned to one core | Never changes core |
| Panel tensor | Weights stored in panels of 64 columns | The layout never names a VLEN |
| Kernel | One name, with a variant per core class | Same inputs give the same output bits |
| Schedule | Settings for order, blocks and fetching, or rules that say which cores take which tasks | Changes speed, never results |
| Task | One panel of an expert's weights, applied to all its tokens | No vector register survives past its end |

## Running one MoE layer

```mermaid
flowchart TB
    r["1. Route<br/>choose the active experts for each token"] --> g["2. Cut each active expert<br/>into weight panels: one task per panel"]
    g --> q[["3. Shared list<br/>gate and up tasks, then down tasks"]]
    q --> n["Narrow workers<br/>VLEN 256"]
    q --> w["Wide workers<br/>VLEN 1024"]
    n --> m["4. Merge<br/>in expert order"]
    w --> m
    d[("One copy of the weights,<br/>64-wide panels")] -.-> n
    d -.-> w
```

This is the built-in schedule. Workers take the next task by adding 1 to a shared counter, so a slower core simply takes fewer. A worker with a scratchpad fetches one block ahead, so a DMA can copy the weights while it computes (later step). Here every task is one block:

```mermaid
sequenceDiagram
    participant L as Shared list
    participant W as Worker
    participant F as Scratchpad
    W->>L: claim task B
    W->>F: fetch the weights of B
    W->>W: compute task A
    W->>L: claim task C
    W->>F: fetch the weights of C
    W->>W: compute task B
```

On a core with caches, the kernel does this itself: it prefetches the weights a few rows ahead of the row it is working on. See [ADR 0016](adr/0016-kernels-prefetch.md).

- **Prompt processing** is limited by compute, so an even spread of work matters most.
- **Generating one token** is limited by memory bandwidth, so fetching ahead matters most.
- Both use the same tasks: one panel of weights, applied to all tokens of that expert. Every weight is read from DRAM once.

Tasks write separate columns, and expert results are added in expert order, so floating-point results don't depend on which core finished first.

Before the tasks, the cores divide the tokens to choose experts and quantize the inputs. Afterwards they divide the tokens again to add the expert results. The core that finishes an expert's last gate or up task multiplies the two and quantizes the result for the down tasks.

### Schedules with rules

A schedule can have rules instead of the one shared list. The runtime applies them after routing, when it knows how many tokens each expert has:

```mermaid
flowchart LR
    t["Groups of<br/>equal tasks"] --> l["Lists, by conditions<br/>on tokens, load, kind, ..."] --> p["Parts, each shared by<br/>some cores or by all"] --> w["Each core takes from its<br/>own parts, and can help others"]
    o["Limits: kinds of work and<br/>experts for a core"] --> w
```

A limit holds even if the core has nothing else to do. A core that is limited to down tasks also routes no tokens and adds no results. Some work is not covered by limits. Core 0 makes the task lists, and in a whole model it also quantizes the input of the output matrix and finds the best score. The core that finishes an expert's last gate or up task prepares its down tasks. Rules are C tables, checked before every run. [tools/policy.py](policies.md) makes them from a policy file. See [schedule.h](../include/moev/schedule.h) and [ADR 0022](adr/0022-schedule-rules.md).

Rules can also cut a task into slices, so that several cores work on one panel. A slice has some of the weights and all tokens, or all weights and some of the tokens. In the first case, the cores add their sums in the memory of the results, and the last one turns them into results. The built-in schedule doesn't cut tasks. See [ADR 0023](adr/0023-slices.md).

**The same bits everywhere.** The layer gives the same bits for every schedule, VLEN and target:

- The matrices are int8, with one scale for each output, and their sums are exact.
- The rest uses only `+ - * /` and square roots in single precision, in a fixed order. `exp` is MoeV's own, because C libraries differ.
- A value that is infinite or not a number, or becomes so on the way, makes the layer return an error.
- Compilers may not merge a multiply and an add on their own (`-ffp-contract=off`).

Against double precision with weights that were not quantized, the error on small random layers is 1% to 2%. The float parts use the vector unit, with one version for every VLEN and a scalar one that gives the same bits. See [ADR 0018](adr/0018-float-parts.md). See also [ADR 0013](adr/0013-scheduling.md) for the scheduling options and [ADR 0014](adr/0014-tiling-and-transfers.md) for tiling and transfers.

## Running OLMoE

Step 4 adds the parts around the MoE layer. `moev_model_forward()` in `moev/model.h` turns token numbers into the next token. CI runs a small random model with it, and the README explains how to run the published one.

```mermaid
flowchart LR
    f[("Weights file,<br/>mapped into memory")] -.-> d
    t["Token numbers"] --> e["Embedding"] --> d["16 layers:<br/>attention, then MoE,<br/>normalized before each"] --> o["Output layer"] --> n["Next token"]
    n --> e
    d <--> c[("Keys and values of<br/>earlier tokens")]
```

The attention matrices and the output layer are int8 and share the kernels and the task list of the experts. The rest is float, with square roots as the only new operation. See [ADR 0020](adr/0020-olmoe-outside-experts.md) and [the weights file](weights-file.md).

Every core calls `moev_model_forward()`. Between the parts, each core takes an equal share of the tokens, unless a rule excludes it: it adds the last result to them and normalizes them for the next part. A run has two schedules, because the numbers of the experts mean something else outside the MoE layers:

| Schedule | Its experts are |
| --- | --- |
| `moe_schedule` | The experts of the model |
| `matrix_schedule` | The matrices q, k, v, o and the output matrix, as numbers 0 to 4. Rules name them by kind instead. This schedule also covers the work between the parts |

A limit in one schedule doesn't count for the other. To keep a core to one kind of work, limit it in both.

The keys and values of all layers have one length. It grows only when a whole run succeeds, so a run that fails can be repeated.

The small model has the structure of OLMoE, and its choices are compared with the code of transformers. MoeV makes the same choice in all clear cases, and how far each choice wins differs by at most 0.0011 ([`tools/olmoe/compare.py`](../tools/olmoe/compare.py)).

All cores compute attention together, and wait for each other after each step:

```mermaid
flowchart LR
    a["Quantize<br/>the tokens"] --> b[["q, k and v matrices"]] --> c["Normalize<br/>q and k"] --> d["Rotate, and store<br/>keys and values"] --> e(["Heads: scores,<br/>softmax, sum"]) --> f["Quantize<br/>the results"] --> g[["o matrix"]] --> h["Check for<br/>overflow"]
```

| Shape | How the work is divided |
| --- | --- |
| Double border | Panels of the matrices, from the shared list. A schedule sees q, k, v and o as the experts 0 to 3 |
| Round | The next head of the next token, from a counter |
| Other steps | Equal shares of the tokens, for cores that may do them. Keys and values are stored by head, so that cores also share a single token |

Attention gives the same bits for every schedule and target, and for any number of tokens at once. Against double precision with weights that were not quantized, the error on a small random layer is 1.2%.

## Weight layout

Register grouping (LMUL) lets a narrow core cover the same 64 columns as a wide one:

```mermaid
flowchart LR
    p["Panel row:<br/>64 int8 weights"] --> a["VLEN 256<br/>LMUL 2"]
    p --> b["VLEN 1024<br/>LMUL 1/2"]
    a --> a16["int16 sums<br/>LMUL 4"] --> a32["int32 sums<br/>LMUL 8"]
    b --> b16["int16 sums<br/>LMUL 1"] --> b32["int32 sums<br/>LMUL 2"]
```

A single int8 layout works without waste while the largest VLEN is at most 4 times the smallest. See [ADR 0002](adr/0002-shared-weight-layout.md).

## Memory levels

```mermaid
flowchart TB
    subgraph narrow["Narrow core, VLEN 256"]
        nl1["L1: tokens, sums and<br/>the current block"] --- nl2["L2: sums of the task"]
    end
    subgraph wide["Wide core, VLEN 1024"]
        wl1["L1: tokens, sums and<br/>the current block"] --- wl2["L2: sums of the task"]
        tcm["Scratchpad: current and next block<br/>(later step)"]
    end
    nl2 --- l3["Shared L3, optional: inputs and results"]
    wl2 --- l3
    l3 --- dram[("DRAM: all weights")]
    tcm --- dram
```

The runtime is told how much fast memory each core has: its scratchpad or half of its L1, taken from the generated header. It cuts each task into blocks that fit there: one block in L1, or two in a scratchpad, where the next one is fetched ahead. All tokens of the task go through one block before the next one starts, so only the first tokens wait for the weights. See [ADR 0017](adr/0017-blocks-fit-l1.md). Each core starts at another place in its panels, so that cores rarely read the same DRAM bank at the same time. See [ADR 0019](adr/0019-start-apart.md). Copying into scratchpads is not built yet, so the firmware only counts caches. Expert code never mentions them. See [ADR 0009](adr/0009-memory-levels.md).

A DMA engine will fill the scratchpads while cores compute. It does not see cached data, so the copy functions clean and invalidate cache lines. See [ADR 0011](adr/0011-dma.md).

## Tracing

```mermaid
flowchart LR
    tp["Trace points in the<br/>runtime and the layers"] --> b[("Buffer, one part<br/>for each core")]
    ln["Linker:<br/>place and size"] -.-> b
    b -- "copy of the memory" --> t["tools/read_trace.py"]
    t --> ctf["CTF folder:<br/>Babeltrace, Trace Compass"]
    t --> pf["JSON:<br/>Perfetto"]
```

Trace points mark the start and end of passes, layers, tasks, blocks and waits. A program without a buffer records nothing. See [how to trace](tracing.md) and [ADR 0021](adr/0021-tracing.md).

## Prototype steps

```mermaid
flowchart LR
    s1["1. Kernels and layout<br/>one core"] --> s2["2. Runtime<br/>1 narrow + 1 wide"]
    s2 --> s3["3. Scheduling study<br/>more cores"]
    s3 --> s4["4. OLMoE-1B-7B<br/>on QEMU"]
```

| Step | Passes when |
| --- | --- |
| 1 | Kernel output matches scalar code exactly on QEMU and gem5, including odd sizes |
| 2 | The synthetic model gives the same bits with one core, one class and both classes |
| 3 | The shared list beats an equal split and stays within 15% of the ideal time, with 128 tokens and weights fetched by the kernels |
| 4 | Next-token choices match a reference run of the same quantized model wherever it wins clearly, and in at least 120 of 128 cases ([why](studies/int8-accuracy/README.md#the-reference-run)) |

Steps 1, 2 and 4 pass. Step 3 passes in part: the shared list takes 47% less time than an equal split with 128 tokens, but 1.38 times the ideal time. The time is lost inside the tasks, not by the schedule ([ADR 0013](adr/0013-scheduling.md#comparison-on-gem5)). The synthetic model in `tests/synthetic_model.c` processes a prompt of 12 tokens and then generates 5, one at a time. It gives the same bits on six gem5 systems, from one core to two of each VLEN, and on x86 and QEMU. In step 4, OLMoE makes all 63 clear choices and 125 of all 128 like the reference, with the same results at VLEN 256 and 1024.

## Known limits

- gem5 cycle counts compare options. They don't predict a real chip.
- Each layer waits for its slowest task, so tasks must stay small.
- The scheduling estimates assume a skewed spread of expert popularity. In OLMoE the busiest expert of a layer gets 3.5 times the average, over 8,192 tokens ([study](studies/int8-accuracy/README.md#how-unevenly-experts-are-used)).
