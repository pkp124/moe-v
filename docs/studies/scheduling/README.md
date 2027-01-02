# Scheduling, tiling and transfers

The evidence for [ADR 0013](../../adr/0013-scheduling.md), [ADR 0014](../../adr/0014-tiling-and-transfers.md), [ADR 0016](../../adr/0016-kernels-prefetch.md), [ADR 0017](../../adr/0017-blocks-fit-l1.md), [ADR 0019](../../adr/0019-start-apart.md) and [ADR 0023](../../adr/0023-slices.md).

| File | What it does |
| --- | --- |
| `layer_model.py` | Models one OLMoE layer on 8 + 8 cores. `python3 layer_model.py` needs NumPy and takes about a minute |
| `results-model.txt` | Its output |
| `many_cores.py` | Uses the model for up to 512 cores with HBM, to see how small tasks must be. Takes about 10 seconds |
| `results-many-cores.txt` | Its output |
| `portable_split.py` | Uses the model to try one rule for the size of tasks on eight very different systems. Takes about 15 seconds on 4 cores |
| `results-portable-split.txt` | Its output |
| `policy_model.py` | A faster model with clusters, several memories, and counters that cores queue for. Without those costs it agrees with `layer_model.py` within 2% |
| `policies.py` | Tries four ideas from load balancers in it, on nine systems. Takes about a minute on 4 cores |
| `results-policies.txt` | Its output |
| `validate_policies.py` | Compares the model with gem5 for the seven schedules below, and the default policy with random ones. Takes about a minute on 4 cores |
| `results-validate-policies.txt` | Its output |
| `claim_cost.c` | Bare-metal program that times a shared counter, a locked queue and a work-stealing queue |
| `tiling.c` | Bare-metal program that multiplies one matrix in token slices, then in weight blocks |
| `fetch_ahead.c` | Bare-metal program that runs tasks through the runtime, with and without fetching the next one ahead |
| `block_size.c` | Bare-metal program that runs tasks cut into blocks of several sizes |
| `start_apart.c` | Bare-metal program that runs tasks with the harts starting apart, or with space between panels |
| `schedules.c` | Bare-metal program that runs a whole layer of OLMoE's size with one of seven schedules, or with cut tasks |
| `cut_costs.py` | Compares recordings of `schedules.c`: how many slices the cores ran, and how long adding sums took |
| `results-cuts.txt` | Its output, for `SCHEDULE=7` with `SHARE_LEFT=50`, the same with `BY_TOKENS=1`, or `SLICES=4` |
| `ideal_time.py` | The best possible times for the runs of `schedules.c` |
| `dram_speed.c` | Bare-metal program that measures the DRAM bandwidth that all cores reach together |
| `8n8w.yaml` | The 16-core system |
| `results-gem5.txt` | Output of the C programs on gem5 26.0 |

To run the C programs, copy them to `firmware/` and `8n8w.yaml` to `systems/`, add these lines to `firmware/CMakeLists.txt`, then use the `gem5` preset:

```cmake
moev_add_system(8n8w)
moev_add_firmware_test(claim_cost SYSTEMS 1n1w 8n8w)
moev_add_firmware_test(tiling SYSTEMS 1n1w)
moev_add_firmware_test(fetch_ahead SYSTEMS 1n 1n1w 8n8w)
moev_add_firmware_test(dram_speed SYSTEMS 1n 1n1w 8n8w)
moev_add_firmware_test(block_size SYSTEMS 1n 1w 1n1w 8n8w)
moev_add_firmware_test(start_apart SYSTEMS 1n1w 2n2w 8n8w)
moev_add_firmware_test(schedules SYSTEMS 1n1w 8n8w)
foreach(system IN ITEMS 1n1w 8n8w)
  target_link_libraries(schedules_${system} PRIVATE MoeV::moe)
endforeach()
```

`fetch_ahead.c` lists its settings at the top. Set `MOEV_ROWS_AHEAD` for the whole build, with `CFLAGS=-DMOEV_ROWS_AHEAD=0` in front of `cmake --preset gem5 --fresh`. CMake ignores it in a build folder that is already set up. Set the others with `target_compile_definitions` on the `fetch_ahead_<system>` targets. `start_apart.c` has its settings at the top as well, and runs one case at a time. The whole layer on 8 + 8 cores is `layer_speed.c` in [float-parts](../float-parts/README.md), built with `OWN_WEIGHTS=1`. The results for one wide core come from a copy of `1n.yaml` with VLEN 1024 and 512 kB of L2, and those for a larger L2 from a copy with only the L2 changed.

`schedules.c` has its settings at the top. On 8 + 8 cores, gem5 needs 4 minutes for one token, half an hour for 32 and one to two hours for 128, so raise CTest's limit of 15 minutes with `set_tests_properties`. Each build leaves an object file of 400 MB. `cut_costs.py` needs recordings, so give these programs a buffer with `moev_add_trace_buffer(<target> 8388608)`. With `SMALL=1` the layer is small and has real weights, and every schedule must print the same checksum.

## What the model assumes

- 64 experts with 8 active, in int8. Expert popularity is skewed so that the busiest expert gets 5.5 times the average with 128 tokens. This is a guess at OLMoE's real spread, based on [published measurements](https://arxiv.org/pdf/2503.05066).
- Core speeds measured on gem5 at 1 GHz with weights in L1 ([layout-width](../layout-width/README.md)). Weights that have arrived in L2 or a scratchpad are assumed to be as fast: 4.8 multiply-adds per cycle on VLEN 256 and 11.3 on VLEN 1024 with 8 or more tokens, and 3.7 and 5.5 with one.
- 11 GB/s of usable DRAM bandwidth, shared equally between copies. 16 cores reach that on gem5 when they read at different offsets, and 4.5 when all read at the same offset. One copy gets at most 16 GB/s by DMA (an assumption), 7.1 with a stride prefetcher and 0.44 without. The last two come from gem5 measurements.
- Kernels that prefetch multiply while their weights arrive, at the speeds measured from DRAM: 3.9 multiply-adds per cycle on VLEN 256 and 9.8 on VLEN 1024 with 8 tokens, and 2.9 and 3.3 with one. The ideal time still uses the speeds from L1.
- Kernels that prefetch only once for each 16 kB block reach 4.4 and 9.3 for the first 8 tokens and 4.6 and 10.0 for later ones, or 2.8 and 3.2 with one token (`block_size.c`).
- Down tasks use two 64 kB panels at once. Table 5 of the results shows that this size hardly matters.
- Reading inputs, writing results and merging are free. Two cores that read the same weights both load DRAM.
- DMA has a channel for every core unless the table says otherwise.
- Every result is an average of 6 random layers, or 4 for block sizes.

## Limits

- The model leaves out inputs, results and float parts, so its times are too close to the ideal: 1.15 for the shared list with 128 tokens, against 1.38 on gem5.
- `schedules.c` gives experts the same skew as the model, with one or two random draws. For "same number of experts", experts are dealt out by number, starting with the narrow cores. The large layer has weights of zero, so quantizing gate times up takes a shortcut, which makes that small part look cheaper than it is.
- The ideal time depends on the speeds from L1, which differ by up to 3% between builds.
- For kernels that prefetch, the model spreads the DRAM reads over the whole task, but a kernel reads DRAM only in its first pass. It is therefore too optimistic when many cores run a few tokens: 0.58 million cycles for the 8-token case of `fetch_ahead.c` on 8 + 8 cores, against 0.81 on gem5 with space between panels.
- In `claim_cost.c`, no owner uses its queue while others steal from it, so real stealing costs more than shown.
- `policy_model.py` orders policies like gem5 if cores can help each other, within 3%. It is much too kind to policies without help: with one token it sees no difference where gem5 measured 26% and 67%.
- gem5's MinorCPU and cache model are not a real chip. Use the numbers to compare options only.
