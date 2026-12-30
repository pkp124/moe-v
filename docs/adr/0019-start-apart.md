# 0019. Each core starts at another place in its panel

**Status:** Accepted, 2026-12-30

## Context

Panels lie one after another in memory, 64 kB or 128 kB each. The DRAM of the simulated systems has 2 channels with 16 banks each. 4 kB of addresses lie in one bank of both channels, and the pattern repeats every 64 kB. So cores that start a panel at the same time read the same bank, but different rows of it, and have to wait for each other ([issue 26](https://github.com/pkp124/moe-v/issues/26)).

```mermaid
flowchart TB
    subgraph before["All start at the beginning"]
        a0["Core 0"] --> k0["Bank 0"]
        a1["Core 1"] --> k0
        a2["Core 2"] --> k0
    end
    subgraph after["Starts apart"]
        b0["Core 0"] --> l0["Bank 0"]
        b1["Core 1"] --> l1["Bank 2"]
        b2["Core 2"] --> l2["Bank 5"]
    end
```

gem5 confirms this with 16 cores and one token. Space between the panels halves the wait for a DRAM read, from 203 to 107 ns, while the amount read stays the same. Without space, but with a controller that changes bank 8 times as often, most of the slowdown goes away as well.

## Options

Million cycles on 8 + 8 cores, for 3 tasks of 128 kB for each core in blocks of 16 kB, before kernels prefetched their first rows:

| Option | 1 token | 8 tokens | 32 tokens | Cost |
| --- | --- | --- | --- | --- |
| Nothing | 0.852 | 1.20 to 1.29 | 2.69 | |
| 2 kB of space between panels | 0.582 | 0.783 | Not measured | 1.6% to 3.2% more memory for weights, and a weights file that suits one kind of DRAM |
| **Each core starts at another place, a little over 10 kB apart** | 0.579 | 0.730 | 1.98 | One more block for most tasks |
| Another address mapping in the system file | 0.642 | Not measured | Not measured | A real chip's mapping is fixed |

Two ways to start apart were left out. Random places would make runs hard to repeat. Another order of tasks would only help until the cores drift.

## Decision

**Hart h starts every task h * 10368 bytes into its weights, and does the part before that last.** The distance is a setting of the schedule, `start_apart`, and 0 turns it off.

**Kernels also prefetch the first 16 rows of a block before they start.** Until now they only asked for rows further on, so the first ones were always late. Starting in the middle of a panel makes such a late start happen twice for each task.

**Why:**

1. **It is the fastest option**, and it needs no memory.
2. **It is a scheduling choice.** The weights and the system file don't change ([ADR 0015](0015-schedule-separate.md)).
3. **Results can't change**, because the sums are exact integers.

**Why 10368 bytes:** it was chosen by measuring. With 8 tokens, all distances from 6 kB to 14 kB are within 6% of each other, while 2 kB is 29% slower and 18 to 26 kB are 9% to 12% slower. With one token, all distances from 4 kB on are within 6%. Starting in different banks is not the whole explanation: with 4 kB, all 16 cores start in different banks, but with 8 kB they start in only 8, and that is faster. The rest is not explained.

## Consequences

- Million cycles for one token through a layer of OLMoE's size, with weights of its own for each expert:

  | Cores | Before | Starts apart | Starts apart, first rows prefetched |
  | --- | --- | --- | --- |
  | 1 + 1 | 9.88 | 10.38 | **9.68** |
  | 8 + 8 | 7.67 | 5.69 | **5.61** |

- With one token, 16 cores read 11.1 bytes per cycle. `dram_speed.c` reaches 11.2 at most.
- On 1 + 1 cores, starting at the beginning would be 1% faster still. One or two cores don't get in each other's way.
- On many cores, `start_apart` = 0 is now slower than before: 8.59 million cycles for the layer on 8 + 8 cores, probably because all cores ask for their first rows at once.
- Blocks of 16 kB stay the default ([ADR 0017](0017-blocks-fit-l1.md)). Blocks of 32 kB are 2% faster with 8 tokens, but 15% slower with 32. This was measured before kernels prefetched their first rows.
- The first block of a task is no longer always at offset 0. Code that runs blocks must use `moev_block.done`.
- The best distance depends on the DRAM. A chip that spreads its banks in another way may need another one, or none.

## Evidence

`start_apart.c`, its results and how to run it are in [studies/scheduling](../studies/scheduling/README.md).
