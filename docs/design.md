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
    ld --> fw["Bare-metal firmware"]
    rt --> fw
    k["Kernels, one variant per VLEN"] --> fw
    fw --> gem5
```

The runtime and kernels know nothing about gem5. They see only the generated header.

## Concepts

| Concept | Meaning | Rule |
| --- | --- | --- |
| Core class | Cores with the same VLEN and measured speed | `vlenb` is checked on every core at start-up |
| Worker | One thread pinned to one core | Never changes core |
| Panel tensor | Weights stored in panels of 64 columns | The layout never names a VLEN |
| Kernel | One name, with a variant per core class | Same inputs give the same output bits |
| Task | An expert plus a range of tokens or panels | No vector register survives past its end |

## Running one MoE layer

```mermaid
flowchart TB
    r["1. Route<br/>choose the active experts for each token"] --> g["2. Group and split<br/>tokens per expert, cut into tasks"]
    g --> q[["3. Shared queue<br/>largest task first"]]
    q --> n["Narrow workers<br/>VLEN 256"]
    q --> w["Wide workers<br/>VLEN 1024"]
    n --> m["4. Merge<br/>in expert order"]
    w --> m
    d[("One copy of the weights,<br/>64-wide panels")] -.-> n
    d -.-> w
```

Workers pull tasks, so a slower core simply takes fewer:

```mermaid
sequenceDiagram
    participant Q as Shared queue
    participant N as Narrow worker
    participant W as Wide worker
    participant M as Merge
    N->>Q: take task
    Q-->>N: expert 3, tokens 0-15
    W->>Q: take task
    Q-->>W: expert 3, tokens 16-31
    W->>M: result in its own buffer
    W->>Q: take task
    Q-->>W: expert 7, tokens 0-15
    N->>M: result in its own buffer
    W->>M: result in its own buffer
    Note over M: starts when every task is done
```

- **Prompt processing** is limited by compute. Split large experts by token range and use every core.
- **Generating one token** is limited by memory bandwidth. Split the active experts by panel, and add cores only until bandwidth is full.

Each result goes to its own buffer and is added in expert order, so floating-point results don't depend on which core finished first.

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
        nl1["L1: one panel block"] --- nl2["L2: panels of one task"]
    end
    subgraph wide["Wide core, VLEN 1024"]
        wl1["L1: one panel block"] --- wl2["L2: panels of one task"]
        tcm["Scratchpad: next panels<br/>(later step)"]
    end
    nl2 --- l3["Shared L3, optional: experts in use"]
    wl2 --- l3
    l3 --- dram[("DRAM: all weights")]
    tcm --- dram
```

The runtime reads the levels from the generated header and sizes tasks to fit. Expert code never mentions them. See [ADR 0009](adr/0009-memory-levels.md).

A DMA engine will fill the scratchpads while cores compute. It does not see cached data, so the copy functions clean and invalidate cache lines. See [ADR 0011](adr/0011-dma.md).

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
| 3 | The shared queue beats an equal split and stays within 15% of the ideal time |
| 4 | Next-token choices match a reference run of the same quantized model |

## Known limits

- gem5 cycle counts compare options. They don't predict a real chip.
- Each layer waits for its slowest task, so tasks must stay small.
- The scheduling estimates assume a skewed spread of expert popularity. OLMoE's real spread is not measured yet.
