# Architecture decision records

Each record covers one decision. It gives the context, compares the options that could work, states the choice and why it was made, and lists what follows from it. Numbers say whether they were measured or modelled. To change an accepted decision, add a new record that replaces it.

| ADR | Decision | Status |
| --- | --- | --- |
| [0001](0001-target-cores.md) | Target VLEN 256 and 1024 cores, RVV only | Accepted |
| [0002](0002-shared-weight-layout.md) | One copy of the weights in 64-wide panels | Accepted |
| [0003](0003-shared-task-queue.md) | Pinned workers and one shared task queue | Replaced by 0013 |
| [0004](0004-bare-metal-gem5-qemu.md) | Run bare metal on gem5, with QEMU for quick checks | Accepted |
| [0005](0005-kernel-interface.md) | Small kernel interface, handwritten RVV first | Accepted |
| [0006](0006-models.md) | A synthetic model first, then OLMoE-1B-7B | Accepted |
| [0007](0007-separate-repository.md) | Keep MoeV in its own repository | Accepted |
| [0008](0008-system-description.md) | Extend riscv's YAML as the system description | Accepted |
| [0009](0009-memory-levels.md) | Caches first, scratchpads later | Accepted |
| [0010](0010-first-system.md) | Start with one core, then one of each VLEN | Accepted |
| [0011](0011-dma.md) | Non-coherent DMA engines and one system address map | Accepted |
| [0012](0012-ids.md) | Explicit processor, core and memory ids | Accepted |
| [0013](0013-scheduling.md) | Claim tasks in order from one shared list | Accepted |
| [0014](0014-tiling-and-transfers.md) | Tile experts by weight block, and fetch one block ahead | Accepted, partly replaced by 0016 and 0017 |
| [0015](0015-schedule-separate.md) | Keep schedules out of the system file | Accepted, partly replaced by 0022 |
| [0016](0016-kernels-prefetch.md) | On caches, kernels fetch weights a few rows ahead | Accepted, partly replaced by 0017 |
| [0017](0017-blocks-fit-l1.md) | On caches, cut weight panels into blocks that fit L1 | Accepted |
| [0018](0018-float-parts.md) | Vector code for the float parts, one version for every VLEN | Accepted |
| [0019](0019-start-apart.md) | Each core starts at another place in its panel | Accepted |
| [0020](0020-olmoe-outside-experts.md) | OLMoE outside the experts: int8 matrices, float for the rest | Accepted |
| [0021](0021-tracing.md) | Record traces in CTF, in a buffer from the linker | Accepted |
| [0022](0022-schedule-rules.md) | Describe schedules with rules that are applied after routing | Accepted |
| [0023](0023-slices.md) | Cut a panel between cores by depth, or by tokens if a policy says so | Accepted |
