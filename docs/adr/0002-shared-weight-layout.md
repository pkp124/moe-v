# 0002. One copy of the weights in 64-wide panels

**Status:** Accepted, 2026-12-29

## Context

Each VLEN would ideally have its own weight layout. Storing one copy per core class doubles weight memory. Tying each expert to one class avoids that, but limits which core can take a task.

## Decision

Store int8 weights once, in panels of 64 columns. Each core class uses LMUL to cover 64 columns.

```mermaid
flowchart LR
    min["Smallest VLEN: 256<br/>P at most 256 / 4 = 64"] --> p(["P = 64"])
    max["Largest VLEN: 1024<br/>P at least 1024 / 16 = 64"] --> p
```

The upper bound comes from int32 sums at LMUL 8. The lower bound keeps a wide core's int16 registers full.

## Consequences

- Any core can run any task, and memory holds the weights once.
- **The layout suits VLENs up to 4 times apart.** Whether a wider spread will be needed is not confirmed. If it is, revisit this decision, because the wide class would need its own copy.
- Kernels and the weight converter both depend on this layout, so changing it later is costly.
- Weights must stay within -127 to 127, because kernels add two products in int16 before widening. Inputs may use all of int8.
- A panel can be at most 132,104 inputs deep before an int32 sum could overflow.
- P must be a named constant in the layout type, not a number repeated in kernels.

## Evidence

Results matched scalar code exactly with VLEN 256, 512 and 1024 sharing one buffer on QEMU, and with 256 and 1024 on gem5. Speed with weights in L1, on gem5's MinorCPU, in multiply-adds per cycle:

| Panel width | VLEN 256 | VLEN 1024 |
| --- | --- | --- |
| 32 | 2.7 | 3.2 |
| **64** | 3.5 | 5.8 |

Tying experts to a class cost about 5% to 6% in the scheduling model. Revisit this decision if a class-specific layout proves more than about 6% faster.
