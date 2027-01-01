# Float parts of the layer

The evidence for [ADR 0018](../../adr/0018-float-parts.md), measured on gem5 26.0.

| Bare-metal program | What it times |
| --- | --- |
| `layer_speed.c` | One token through a layer with the shape of OLMoE's: 2048 inputs, 1024 hidden values, 64 experts and 8 of them active |
| `router_layout.c` | The router with both layouts, and with prefetching |
| `copy_cost.c` | An int8 panel with its inputs copied or read in place |

To run them, copy them to `firmware/`, and `../scheduling/8n8w.yaml` to `systems/` for 8 + 8 cores, add these lines to `firmware/CMakeLists.txt`, then use the `gem5` preset:

```cmake
moev_add_system(8n8w)
moev_add_firmware_test(layer_speed SYSTEMS 1n 1w 1n1w 8n8w)
moev_add_firmware_test(router_layout SYSTEMS 1n 1w)
moev_add_firmware_test(copy_cost SYSTEMS 1n 1w)
foreach(system IN ITEMS 1n 1w 1n1w 8n8w)
  target_link_libraries(layer_speed_${system} PRIVATE MoeV::moe)
endforeach()
foreach(system IN ITEMS 1n 1w)
  target_include_directories(router_layout_${system} PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_include_directories(copy_cost_${system} PRIVATE "${PROJECT_SOURCE_DIR}/src")
endforeach()
set_source_files_properties(router_layout.c PROPERTIES COMPILE_OPTIONS -march=rv64gcv)
```

By default, all experts in `layer_speed.c` share one set of weights, 6 MB in all. That is larger than the L3 of the systems with one or two cores. `8n8w` has 8 MB of L3, so it needs `OWN_WEIGHTS=1`, which gives each expert its own weights. `START_APART` sets how far apart harts start ([ADR 0019](../../adr/0019-start-apart.md)).

## Whole layer, one token

Million cycles, with weights in DRAM:

| Cores | Scalar float parts | Vector float parts | Less |
| --- | --- | --- | --- |
| 1 narrow | 24.4 | 19.7 | 19% |
| 1 wide | 21.0 | 16.0 | 24% |
| 1 narrow + 1 wide | 13.1 | 9.2 | 30% |

The scalar column is the layer as it was before, with the old router layout.

## Each function

Cycles for each value, with data in L1. `kernel_speed` prints these in every run of the gem5 tests. `route` is now called `sum_rows`, because attention uses it too.

| Function | Scalar, VLEN 256 core | Vector, VLEN 256 | Vector, VLEN 1024 |
| --- | --- | --- | --- |
| `scale` | 17.5 | 2.0 | 1.0 |
| `silu` | 127 | 8.6 | 3.2 |
| `quantize` | 48 | 1.9 | 0.7 |
| `multiply` | 11.0 | 1.3 | 0.4 |
| `add_scaled` | 15.0 | 1.4 | 0.4 |
| `route`, for each weight | 17.4 | 1.0 | 0.6 |
| `softmax` | 130 | 6.3 | 3.4 |
| `copy` | 0.9 | 0.2 | 0.2 |

## LMUL

Cycles for each value with early versions of three functions, from throwaway code that is not kept here. The best LMUL is the same for both lengths, or close to it.

| Function | VLEN | LMUL 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| `silu`, 64 values | 256 | 16.8 | 9.2 | **5.8** | 6.0 |
| | 1024 | 4.6 | 2.5 | **2.5** | 3.1 |
| `add_scaled`, 1024 values | 256 | 1.9 | 1.3 | 1.2 | **1.2** |
| | 1024 | 0.5 | 0.4 | 0.4 | **0.4** |
| `route`, 64 experts | 256 | 1.6 | 0.9 | 0.6 | **0.5** |
| | 1024 | 0.4 | 0.2 | 0.2 | **0.2** |

These versions didn't prefetch.

## Router layout

Cycles for each weight, with 64 experts and 2048 inputs. The first number is with the router in DRAM, the second for the next token.

| Layout | VLEN 256 | VLEN 1024 |
| --- | --- | --- |
| `[expert][input]`, strided loads | 33, 30 | 13, 8.7 |
| `[input][expert]` | 9.7, 4.0 | 5.8, 0.7 |
| `[input][expert]`, prefetch 2 rows (512 bytes) ahead | 1.6, 0.8 | 1.6, 0.5 |
| **`[input][expert]`, prefetch 4 rows (1 kB) ahead** | 1.0, 0.8 | 1.0, 0.5 |
| `[input][expert]`, prefetch 16 rows (4 kB) ahead | 1.1, 0.8 | 1.0, 0.5 |

## Copying inputs

Million cycles for a panel of 128 kB in blocks of 16 kB, with 32 tokens:

| Inputs | VLEN 256 | VLEN 1024 |
| --- | --- | --- |
| Read in place | 0.926 | 0.430 |
| Copied with scalar code | 0.976 | 0.477 |
| Copied with vector code | 0.926 | 0.415 |

On the wide core, copying is faster than reading in place. The likely reason is that the copy puts the inputs of 8 tokens next to each other, so they don't push each other out of L1.
