# 0007. Keep MoeV in its own repository

**Status:** Accepted, 2026-12-29

## Context

MoeV builds on the simulator platform in [riscv](https://github.com/pkp124/riscv), which is Apache 2.0, the same licence as MoeV. ulir-kernels is AGPL 3.0.

## Options

| Option | For | Against |
| --- | --- | --- |
| **Its own repository** | Own licence, tests and history | Changes that touch the simulator need two pull requests |
| Inside riscv | One pull request for everything | Mixes a runtime with a simulation platform that others can use alone |
| Inside ulir-kernels | Close to generated kernels | AGPL 3.0, and depends on a reuse decision that isn't made |

**Why:** MoeV uses riscv through its system file and generator only, so the two can change separately.

## Decision

Create a separate MoeV repository that pins a version of riscv. Simulator changes go into riscv.

```mermaid
flowchart LR
    m["MoeV<br/>runtime, kernels, tests, docs"] -->|pinned version| r["riscv<br/>gem5 and QEMU platform"]
    m -.->|optional, later| u["ulir-kernels"]
```

## Consequences

- The two licences are not mixed by accident.
- A change that spans both repositories needs two pull requests.
