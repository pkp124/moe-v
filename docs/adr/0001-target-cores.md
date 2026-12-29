# 0001. Target VLEN 256 and 1024 cores, RVV only

**Status:** Accepted, 2026-12-29

## Context

MoeV targets RVV cores with configurable VLEN. A concrete mix is needed to design and test against. The [SpacemiT K3](https://cdn-resource.spacemit.com/file/chip/K3/k3_datasheet_en.pdf) already combines eight VLEN 256 cores with eight VLEN 1024 cores.

## Decision

Design for VLEN 256 and VLEN 1024 cores that share DRAM. Version 1 has RVV kernels only.

## Consequences

- Results can later be compared with real hardware.
- Matrix extensions are unused. On K3, the wide cores were much faster with them than with generic RVV code ([benchmark](https://dev.to/gounthar/benchmarking-llamacpp-on-spacemit-k3-risc-v-ai-cores-vs-standard-rvv-part-4-10mc)).
- Adding matrix kernels later probably needs a second copy of the weights for those cores.
