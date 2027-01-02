# 0023. Cut a panel between cores by depth, or by tokens if a policy says so

**Status:** Accepted, 2027-01-02. Builds on [ADR 0022](0022-schedule-rules.md)

## Context

A task is one panel of weights for all tokens of its expert ([ADR 0014](0014-tiling-and-transfers.md)). That is too large for many cores: in [the layer model](../studies/scheduling/results-many-cores.txt), 512 cores and 128 tokens take 2.24 times the best possible time. So a policy can say how large a task may be, and several cores can work on one panel.

- Results must keep the same bits.
- The cut is chosen after routing, because it depends on how much work is left.

## Options

| Option | Weights are read | Afterwards | Also works for one token |
| --- | --- | --- | --- |
| **By depth:** each slice has some inputs, and all tokens | Once | Cores add their int32 sums | Yes |
| By tokens: each slice has all weights, and some tokens | Once for each slice | Nothing | No |
| By columns: narrower panels | Once | Nothing | Yes, but 64 columns already are the fewest that keep a wide core's registers full ([ADR 0002](0002-shared-weight-layout.md)) |

```mermaid
flowchart LR
    subgraph depth["By depth"]
        a["Core 0<br/>inputs 0 to 1023"] --> s["Sums, in the memory<br/>of the results"]
        b["Core 1<br/>inputs 1024 to 2047"] --> s
        s --> r["The last core<br/>makes the results"]
    end
    subgraph tokens["By tokens"]
        c["Core 0<br/>tokens 0 to 7"] --> r0["Results 0 to 7"]
        d["Core 1<br/>tokens 8 to 15"] --> r1["Results 8 to 15"]
    end
```

## Decision

**Tasks are cut by depth, unless the policy says `by: tokens`. The built-in schedule doesn't cut.**

- The sums are kept where the results go, because both take 4 bytes. Each task has a lock. The first core stores its sums, the next ones add theirs, and the last one adds the stored sums to its own and makes the results.
- A task has at most 16 slices. By depth, `until` leaves at least 8 kB of weights to a slice, which takes much longer than adding its sums.

**Why:**

1. **Memory bandwidth is what many cores run out of first**, and only cuts by depth don't read weights again.
2. **They work for one token**, where the others can't cut anything.
3. **int32 sums are exact**, so their order makes no difference.
4. **Cuts by tokens stay possible**, because they need no lock and no adding. They can win when the weights of a slice stay in a cache that the cores share.

## Measured

One layer of OLMoE's size on gem5 with 8 + 8 cores, one mixed list, and recording on. From `schedules.c` and `cut_costs.py` in the [scheduling study](../studies/scheduling/README.md):

| Tokens | Cut | Slices run | Million cycles for the tasks | Adding sums, share of the cores' time |
| --- | --- | --- | --- | --- |
| 1 | None | 512 | 4.74 | |
| 1 | `until: share_left <= 1/2` | 687 | 4.75 | 0.3% |
| 1 | `parts: 4` | 2048 | 4.90 | 2.4% |
| 32 | None | 3776 | 37.28 | |
| 32 | `until: share_left <= 1/2` | 3951 | 37.32 | 0.1% |
| 32 | `until: share_left <= 1/2`, by tokens | 3776 | 37.30 | |
| 32 | `parts: 4` | 15104 | 39.31 | 4.8% |

- On 16 cores, cuts gain nothing: there are enough tasks to keep the cores busy to the end. `until` costs almost nothing there, because it cuts few tasks.
- Adding the sums of one slice takes 900 cycles with one token and 1,900 with 32. Cutting everything in four therefore costs 3% to 5%.
- By tokens, no task that `until` wanted to cut had more than 8 tokens, so nothing was cut.
- The gain on hundreds of cores is not measured on gem5 yet, because its systems have at most 16.
- The built-in schedule takes 0.5% longer for a layer with one token than before this change (4.99 against 4.96 million cycles).

## Consequences

- `next_task` returns a slice instead of a task. `{.task = t}` is a whole task, so existing functions need a small change.
- The runtime finds slices that are missing, repeated or cut in two ways, as it does for tasks.
- A list with cuts is stored in the order in which its tasks are handed out. That takes longer to make than a list without cuts. It is still made by one core.
- Recordings show the slice of each task, and the time for adding sums.
