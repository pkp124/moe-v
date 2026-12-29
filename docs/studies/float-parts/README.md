# Float parts of the layer

The evidence for [ADR 0018](../../adr/0018-float-parts.md), measured on gem5 26.0.

`layer_speed.c` is a bare-metal program that computes one token with the shape of an OLMoE layer: 2048 inputs, 1024 hidden values, 64 experts and 8 of them active. To run it, copy it to `firmware/`, add these lines to `firmware/CMakeLists.txt`, then use the `gem5` preset:

```cmake
moev_add_firmware_test(layer_speed SYSTEMS 1n 1w 1n1w)
foreach(system IN ITEMS 1n 1w 1n1w)
  target_link_libraries(layer_speed_${system} PRIVATE MoeV::moe)
endforeach()
```

## Whole layer, one token

Million cycles, with weights in DRAM:

| Cores | Scalar float parts | Vector float parts | Less |
| --- | --- | --- | --- |
| 1 narrow | 24.4 | 19.7 | 19% |
| 1 wide | 21.0 | 16.0 | 24% |
| 1 narrow + 1 wide | 13.1 | 9.2 | 30% |

The scalar column is the layer as it was before, with the old router layout.

## Each function

Cycles for each value, with data in L1. `kernel_speed` prints these in every run of the gem5 tests.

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

Cycles for each value with early versions of three functions. The best LMUL is the same for both lengths, or close to it.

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
| `[expert][input]`, strided loads | 33, 30 | 13, 9.0 |
| `[input][expert]` | 9.8, 4.0 | 5.8, 0.9 |
| `[input][expert]`, prefetch 2 rows (512 bytes) ahead | 1.7, 0.9 | 1.6, 0.6 |
| **`[input][expert]`, prefetch 4 rows (1 kB) ahead** | 1.1, 0.9 | 1.0, 0.6 |
| `[input][expert]`, prefetch 16 rows (4 kB) ahead | 1.1, 0.9 | 1.0, 0.6 |

## Copying inputs

Million cycles for a panel of 128 kB in blocks of 16 kB, with 32 tokens:

| Inputs | VLEN 256 | VLEN 1024 |
| --- | --- | --- |
| Read in place | 0.944 | 0.455 |
| Copied with scalar code | 0.995 | 0.499 |
| Copied with vector code | 0.945 | 0.435 |

On the wide core, copying is faster than reading in place. The likely reason is that the copy puts the inputs of 8 tokens next to each other, so they don't push each other out of L1.
