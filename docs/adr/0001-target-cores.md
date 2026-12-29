# 0001. Target VLEN 256 and 1024 cores, RVV only

**Status:** Accepted, 2026-12-29

## Context

MoeV targets RVV cores with configurable VLEN. A concrete mix is needed to design and test against. The [SpacemiT K3](https://cdn-resource.spacemit.com/file/chip/K3/k3_datasheet_en.pdf) already combines eight VLEN 256 cores with eight VLEN 1024 cores.

## Options

| Option | For | Against |
| --- | --- | --- |
| **VLEN 256 + 1024, RVV only** | Exists in a chip. The 4 times spread tests the hard case | Leaves matrix units unused |
| Same VLEN on every core | One kernel, no layout question | Doesn't test the goal, which is mixed cores |
| Any VLEN from 128 to 1024 | Covers more chips | No single weight layout serves an 8 times spread well ([ADR 0002](0002-shared-weight-layout.md)) |
| Add matrix extensions now | Fastest on the K3's wide cores | Vendor-specific, not in gem5, and needs a second weight layout |

**Why:** it is the only mix that is both available in hardware and hard enough to prove the model works.

## Decision

Design for VLEN 256 and VLEN 1024 cores that share DRAM. Version 1 has RVV kernels only.

## Consequences

- Results can later be compared with real hardware.
- Matrix extensions are unused. On K3, the wide cores were much faster with them than with generic RVV code ([benchmark](https://dev.to/gounthar/benchmarking-llamacpp-on-spacemit-k3-risc-v-ai-cores-vs-standard-rvv-part-4-10mc)).
- Adding matrix kernels later probably needs a second copy of the weights for those cores.
