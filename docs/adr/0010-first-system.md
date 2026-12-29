# 0010. Start with one core, then one of each VLEN

**Status:** Accepted, 2026-12-29

## Context

Work should start with one or two cores and scale later. Mixing VLENs needs at least two.

## Decision

```mermaid
flowchart LR
    a["1 core<br/>tune kernels"] --> b["1 narrow + 1 wide<br/>test mixing"] --> c["More of each<br/>test scaling"]
```

The program stays the same at every size. Only the system file changes.

## Consequences

- The two-core system is the smallest that can show whether the design works.
- Queue contention and shared-bandwidth limits only appear at the third stage.
