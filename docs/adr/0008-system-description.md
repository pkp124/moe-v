# 0008. Extend riscv's YAML as the system description

**Status:** Accepted, 2026-12-29

## Context

The hardware platform must be built from a description file, and must grow from one or two cores to many. riscv already builds gem5 clusters from YAML, but with fixed cache latencies, one DRAM type, and no L3.

## Options

| Option | For | Against |
| --- | --- | --- |
| **Extend riscv's YAML** | gem5 clusters are already built from it | Existing files need a small conversion |
| A new format in MoeV | A clean start | Two descriptions of the same platform to keep in step |
| gem5 Python files | Nothing to build | Firmware and QEMU can't read them |
| Devicetree | A standard that Linux and QEMU know | Has no place for simulator settings or latencies, and is harder to write by hand |

**Why:** one file must drive the simulator, the firmware and the memory map. Only the YAML can do that without a second description.

## Decision

Extend that YAML and generate everything from it, instead of starting a new format.

```yaml
schema: 2
name: moev_1n1w

cores:
  narrow: { count: 1, isa: rv64gcv, vlen: 256 }
  wide:   { count: 1, isa: rv64gcv, vlen: 1024 }

memory:
  l1:   { kind: cache, per: core,   size: 32kB, latency: 2, next: l2 }
  l2:   { kind: cache, per: class,  size: { narrow: 256kB, wide: 512kB }, latency: 10, next: l3 }
  l3:   { kind: cache, per: system, size: 2MB, latency: 30, next: dram }
  tcm:  { kind: scratchpad, per: core, cores: [wide], size: 256kB, latency: 2 }
  dram: { kind: dram, type: LPDDR5_6400, channels: 2, base: 0x80000000, size: 1GB }

simulation:
  gem5: { cpu: MinorCPU, clock: 1GHz }
```

Latencies are in cycles. Hardware and simulator settings stay in separate sections. Scheduling choices never go in this file ([ADR 0015](0015-schedule-separate.md)). [ADR 0011](0011-dma.md) adds addresses and DMA engines, and [ADR 0012](0012-ids.md) adds ids.

### Generated header

The runtime sees the platform only through `moev_platform.h`. Its arrays follow the order in the YAML file. Sizes are in bytes and latencies in cycles.

```c
#define MOEV_NUM_CLASSES 2
#define MOEV_NUM_HARTS   2
#define MOEV_NUM_LEVELS  5

enum moev_mem_kind  { MOEV_MEM_CACHE, MOEV_MEM_SCRATCHPAD, MOEV_MEM_DRAM };
enum moev_mem_scope { MOEV_PER_CORE, MOEV_PER_CLASS, MOEV_PER_SYSTEM };

typedef struct {
    const char *name;        /* "narrow" */
    uint32_t vlen_bits;      /* 256 */
    uint32_t first_hart;     /* harts of a class are contiguous */
    uint32_t num_harts;
} moev_core_class;

typedef struct {
    const char *name;        /* "l2" */
    enum moev_mem_kind  kind;
    enum moev_mem_scope scope;
    uint32_t latency_cycles; /* 0 if not given */
    int32_t  next;           /* index of the next level, or -1 */
    uint64_t base;           /* 0 for caches */
    uint64_t size[MOEV_NUM_CLASSES]; /* per class, 0 if absent */
} moev_mem_level;

extern const moev_core_class moev_classes[MOEV_NUM_CLASSES];
extern const moev_mem_level  moev_levels[MOEV_NUM_LEVELS];
```

The `extern` tables live in a generated `moev_platform.c`. At start-up, each hart checks that `vlenb * 8` equals its class's `vlen_bits`, and stops with an error if not.

## Consequences

- Scaling up means changing a count.
- Existing riscv platform files need a small conversion.
- The generator must reject a VLEN that gem5 does not accept. Today that error is ignored.
