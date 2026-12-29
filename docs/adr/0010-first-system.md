# 0010. Start with one core, then one of each VLEN

**Status:** Accepted, 2026-12-29

## Context

Work should start with one or two cores and scale later. Mixing VLENs needs at least two.

## Options

| Option | For | Against |
| --- | --- | --- |
| **One core, then 1 + 1, then more** | Each stage adds one new problem | Scaling problems show late |
| Start with 1 + 1 | One stage fewer | Kernel and sharing bugs appear together |
| Start with 8 + 8, like the K3 | Realistic from the start | Slow to simulate, hard to debug |

**Why:** a failure at any stage points at what that stage added.

## Decision

```mermaid
flowchart LR
    a["1 core<br/>tune kernels"] --> b["1 narrow + 1 wide<br/>test mixing"] --> c["More of each<br/>test scaling"]
```

The program stays the same at every size. Only the system file changes.

## Consequences

- The two-core system is the smallest that can show whether the design works.
- Queue contention and shared-bandwidth limits only appear at the third stage.
