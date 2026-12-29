# 0002. One copy of the weights in 64-wide panels

**Status:** Accepted, 2026-12-29

## Context

Each VLEN would ideally have its own weight layout. Storing one copy per core class doubles weight memory. Tying each expert to one class avoids that, but limits which core can take a task.

## Options

Speed is for VLEN 1024 with 8 tokens on gem5 without a prefetcher, in multiply-adds per cycle.

| Option | Weight memory | VLEN 1024, from L1 / L2 | Any core can run any task |
| --- | --- | --- | --- |
| Shared, 32 wide | 1x | Not measured with the current kernels. Slower than 64 with the first ones | Yes |
| **Shared, 64 wide** | 1x | 11.3 / 8.5 | Yes |
| Shared, 128 wide | 1x | 13.2 / 11.8 | No. VLEN 256 would need int32 sums at LMUL 16, which RVV doesn't have, so it would have to work on half panels |
| One copy per VLEN | 2x, about 6.4 GB more for OLMoE's experts in int8 | 13.2 / 11.8 | Yes |
| Each expert stored for one processor only | 1x | 13.2 / 11.8 | No. About 5% to 6% was lost in the first scheduling model |

**Why:** 64 is the only width that fits both VLENs at full register use without a second copy. It costs the wide cores 14% of their speed from L1 and 28% from L2. With a stride prefetcher that becomes 13% and 6%. Below L2, gem5's stride prefetcher helped the 64-wide panels but not the 128-wide ones, which may be a limit of that prefetcher. Phani confirmed 64 on 2026-12-29, after seeing these measurements.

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

Results matched scalar code exactly with VLEN 256, 512 and 1024 sharing one buffer on QEMU, and with 256 and 1024 on gem5. The width was first chosen with simple test kernels. Their speed with weights in L1, on gem5's MinorCPU, in multiply-adds per cycle:

| Panel width | VLEN 256 | VLEN 1024 |
| --- | --- | --- |
| 32 | 2.7 | 3.2 |
| **64** | 3.5 | 5.8 |

Tying experts to a class cost about 5% to 6% in the scheduling model. The current kernels are faster, which is why the options table has higher numbers. They come from [studies/layout-width](../studies/layout-width/README.md).
