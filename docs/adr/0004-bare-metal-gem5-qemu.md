# 0004. Run bare metal on gem5, with QEMU for quick checks

**Status:** Accepted, 2026-12-29

## Context

Mainline Linux leaves a core offline if its VLEN differs from the first core's ([smpboot.c](https://github.com/torvalds/linux/blob/master/arch/riscv/kernel/smpboot.c)). QEMU is fast but gives every core in a process the same VLEN, and it has no timing. gem5 supports a VLEN per core and models timing, but it is slow.

## Options

| Option | Mixed VLEN in one system | Timing | Speed |
| --- | --- | --- | --- |
| **gem5, bare metal** | Yes | Yes | 0.3 to 0.6 million instructions per second |
| gem5, Linux | No, mainline Linux leaves the second VLEN offline | Yes | Slower, because Linux must boot first |
| QEMU | No, one VLEN per process | No | Seconds per test |
| Spike or Renode, which riscv also supports | Not tried | No | Fast enough for tests |
| SpacemiT K3 board | Yes, with the vendor's kernel | Real | Real, but the hardware can't be changed |

**Why:** only gem5 without an operating system gives mixed VLENs, timing and a configurable system together. QEMU is added because gem5 is too slow for every test.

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
