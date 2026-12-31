# Speed of OLMoE's parts

Used by [ADR 0020](../../adr/0020-olmoe-outside-experts.md).

## Speed on QEMU

Million operations per second, on one thread of a 4-core x86 machine with QEMU 8.2.2. The first two columns are the median of three runs. An earlier run was slower, so the last two show the slowest of all four:

| Operation | VLEN 256 | VLEN 1024 | Slowest, 256 | Slowest, 1024 |
| --- | --- | --- | --- | --- |
| int8 multiply and add, 1 token | 177 | 176 | 127 | 138 |
| int8 multiply and add, 8 tokens | 258 | 380 | 174 | 327 |
| Float sums over 256 columns | 103 | 88 | 69 | 76 |
| Add a scaled row of 128 | 52 | 47 | 41 | 46 |
| Softmax over 256 values | 7.6 | 8.9 | 5.5 | 5.0 |

The program also measures a scalar sum of squares, as in normalization: 81 to 111 million per second.

QEMU's speed says nothing about real hardware.

To repeat it, build the `qemu` preset, and then from the top of the repository:

```sh
clang --target=riscv64-linux-gnu -DMOEV_HAVE_RVV=1 -Iinclude -Isrc -O2 -ffp-contract=off -march=rv64gc -static \
    docs/studies/olmoe-parts/qemu_speed.c build/qemu/src/libmoev_kernels.a -o build/qemu_speed
qemu-riscv64 -cpu rv64,v=true,vlen=256,elen=64,vext_spec=v1.0 build/qemu_speed
```

## Calculations

One token with int8 matrices reads 805 + 268 + 103 = 1,177 million int8 weights. At 177 and 176 million per second, that is 6.6 and 6.7 seconds. At the slowest speeds it is 9.3 and 8.5.

With float attention matrices and output layer, 371 million of these run at the speed of float sums, 103 and 88. Together that is 8.2 and 8.8 seconds.

Cycles for a layer's attention matrices, 16.8 million weights, with one token and weights in L1:

- **int8:** the experts of a layer have 50.3 million weights and take 10.5 and 4.6 million cycles ([issue 21](https://github.com/pkp124/moe-v/issues/21)). A third of that is 3.5 and 1.5.
- **Float:** the router's sum takes 1.0 and 0.6 cycles for each weight in L1 ([float-parts](../float-parts/README.md)), so 17 and 10 million.

Attention at 256 tokens: 16 layers x 256 positions x 2,048 values, for keys and for values, is 17 million multiplications.

Keys and values for each token: 2 x 2,048 floats in 16 layers, or 262 kB.

## Attention on gem5

`attention_speed.c` times one token through attention with the shape of OLMoE's, on gem5 26.0 with weights in DRAM. Million cycles:

| Cores | First token | With 255 earlier tokens |
| --- | --- | --- |
| 1 narrow (VLEN 256) | 6.6 | 7.8 |
| 1 wide (VLEN 1024) | 5.8 | 6.7 |
| 1 narrow + 1 wide | 3.2 | 3.7 |

The calculation above gives 3.5 and 1.5 for weights in L1. From DRAM, attention takes the same time for each weight as the experts, which have three times as many and take 19.7 and 16.0 ([float-parts](../float-parts/README.md)).

To repeat it, copy the file to `firmware/`, add these lines to `firmware/CMakeLists.txt`, then use the `gem5` preset:

```cmake
moev_add_firmware_test(attention_speed SYSTEMS 1n 1w 1n1w)
foreach(system IN ITEMS 1n 1w 1n1w)
  target_link_libraries(attention_speed_${system} PRIVATE MoeV::attention)
endforeach()
```
