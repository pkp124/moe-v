# 0005. Small kernel interface, handwritten RVV first

**Status:** Accepted, 2026-12-29

## Context

[ulir-kernels](https://github.com/pkp124/ulir-kernels) generates RVV kernels, but whether to reuse it is undecided. Its int8 and int4 kernels read weights row by row, not in panels.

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
