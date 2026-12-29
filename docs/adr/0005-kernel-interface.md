# 0005. Small kernel interface, handwritten RVV first

**Status:** Accepted, 2026-12-29

## Context

[ulir-kernels](https://github.com/pkp124/ulir-kernels) generates RVV kernels, but whether to reuse it is undecided. Its int8 and int4 kernels read weights row by row, not in panels.

## Options

| Option | For | Against |
| --- | --- | --- |
| **Own interface, handwritten RVV intrinsics** | Fits the shared layout. Few kernels are needed | We tune them ourselves |
| ulir-kernels | Generates variants for each VLEN | Reads weights row by row, AGPL 3.0, and reuse is undecided |
| Kernels from an inference library such as ggml or XNNPACK | Mature | Each brings its own weight layout and expects an operating system |
| Plain C, vectorized by the compiler | No intrinsics | LMUL per VLEN can't be controlled, and the shared layout depends on it |

**Why:** the weight layout decides how a kernel reads memory, so kernels written for another layout can't be used unchanged. The interface keeps the other sources possible.

## Decision

Define a small kernel interface. Fill it first with handwritten RVV intrinsics. Generated kernels can be added later behind the same interface.

```mermaid
flowchart TB
    e["Expert code"] --> i["Kernel interface<br/>name + layout + core class"]
    i --> h["Handwritten RVV"]
    i -.-> u["ulir-kernels<br/>(optional, later)"]
```

## Consequences

- The runtime does not depend on ulir-kernels.
- Every kernel, whatever its source, must pass the same exact-match tests.
- Some kernel work may be repeated.
