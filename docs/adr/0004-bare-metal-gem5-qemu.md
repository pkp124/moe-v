# 0004. Run bare metal on gem5, with QEMU for quick checks

**Status:** Accepted, 2026-12-29

## Context

Mainline Linux leaves a core offline if its VLEN differs from the first core's ([smpboot.c](https://github.com/torvalds/linux/blob/master/arch/riscv/kernel/smpboot.c)). QEMU is fast but gives every core in a process the same VLEN, and it has no timing. gem5 supports a VLEN per core and models timing, but it is slow.

## Decision

Run bare metal on gem5 for mixed-VLEN and timing work. Use QEMU for correctness, with one process per VLEN sharing memory.

## Consequences

```mermaid
flowchart LR
    c["Change"] --> q["QEMU<br/>exact results, seconds"]
    q --> g["gem5<br/>exact results and timing"]
    g --> r["Real hardware<br/>later, vendor kernel"]
```

- gem5 ran at 0.3 to 0.6 million instructions per second, so it suits the synthetic model and single OLMoE layers.
- One OLMoE token takes roughly 8 seconds on QEMU, but at least 7 minutes on gem5. Both are estimates.
- The runtime must not depend on an operating system.
