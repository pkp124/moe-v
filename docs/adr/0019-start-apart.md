# 0019. Each core starts at another place in its panel

**Status:** Proposed

## Context

Panels lie one after another in memory, 64 kB or 128 kB each. The DRAM of the simulated systems has 16 banks in each of 2 channels, and the pattern repeats every 32 kB. So cores that start a panel at the same time read the same bank, but different rows of it, and have to wait for each other ([issue 26](https://github.com/pkp124/moe-v/issues/26)).

```mermaid
flowchart TB
    subgraph before["All start at the beginning"]
        a0["Core 0"] --> k0["Bank 0"]
        a1["Core 1"] --> k0
        a2["Core 2"] --> k0
    end
    subgraph after["Starts apart"]
        b0["Core 0"] --> l0["Bank 0"]
        b1["Core 1"] --> l1["Bank 5"]
        b2["Core 2"] --> l2["Bank 10"]
    end
```

gem5 confirms this with 16 cores and one token. Space between the panels halves the wait for a DRAM read, from 203 to 107 ns, while the amount read stays the same. Without space, but with a controller that changes bank at every line, most of the slowdown goes away as well.

## Options

Million cycles on 8 + 8 cores, for 3 tasks of 128 kB for each core in blocks of 16 kB:

| Option | 1 token | 8 tokens | 32 tokens | Cost |
| --- | --- | --- | --- | --- |
| Nothing | 0.852 | 1.20 to 1.29 | 2.69 | |
| 2 kB of space between panels | 0.582 | 0.783 | Not measured | 1.6% to 3.2% more memory for weights, and a weights file that suits one kind of DRAM |
| **Each core starts at another place, a little over 10 kB apart** | 0.579 | 0.730 | 1.98 | One more block for most tasks |
| Another address mapping in the system file | 0.642 | Not measured | Not measured | A real chip's mapping is fixed |

Two ways to start apart were left out. Random places would make runs hard to repeat. Another order of tasks would only help until the cores drift.

## Decision

**Hart h starts every task h * 10368 bytes into its weights, and does the part before that last.** The distance is a setting of the schedule, `start_apart`, and 0 turns it off.

**Why:**

1. **It is the fastest option**, and it needs no memory.
2. **It is a scheduling choice.** The weights and the system file don't change ([ADR 0015](0015-schedule-separate.md)).
3. **Results can't change**, because the sums are exact integers.

**Why 10368 bytes:** 10 kB is 5 steps of 2 kB, the part of a row of banks that one bank holds. 5 and 16 have no common factor, so 16 cores start in 16 different banks. The other 128 bytes keep them from staying in step. With 8 tokens, all distances from 6 kB to 14 kB are within 6% of each other, but 2 kB is 29% slower.

## Consequences

- One token through a layer of OLMoE's size takes 26% less time on 8 + 8 cores: 5.7 million cycles instead of 7.7.
- With one token, 16 cores read 10.9 bytes per cycle. `dram_speed.c` reaches 11.2 at most.
- One or two cores of each kind gain nothing. The difference is about 1% either way.
- Blocks of 16 kB stay the default ([ADR 0017](0017-blocks-fit-l1.md)). Blocks of 32 kB are 2% faster with 8 tokens, but 15% slower with 32.
- The first block of a task is no longer always at offset 0. Code that runs blocks must use `moev_block.done`.
- The best distance depends on the DRAM. A chip that spreads its banks in another way may need another one, or none.

## Evidence

`start_apart.c`, its results and how to run it are in [studies/scheduling](../studies/scheduling/README.md).
