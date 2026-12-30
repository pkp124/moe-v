# Speed of OLMoE's parts

Used by [ADR 0020](../../adr/0020-olmoe-outside-experts.md).

## Speed on QEMU

Million operations per second, on one thread of a 4-core x86 machine with QEMU 8.2.2:

| Operation | VLEN 256 | VLEN 1024 |
| --- | --- | --- |
| int8 multiply and add, 1 token | 127 | 138 |
| int8 multiply and add, 8 tokens | 174 | 397 |
| Float sums over 256 columns, vector | 69 | 109 |
| Float sums over 256 columns, scalar | 97 | 108 |
| Add a scaled row of 128, vector | 41 | 54 |
| Softmax over 256 values, vector | 5.5 | 8.9 |

QEMU says nothing about real hardware: there, vector code is far faster than scalar code.

To repeat it, build the `qemu` preset, and then from the top of the repository:

```sh
clang --target=riscv64-linux-gnu -DMOEV_HAVE_RVV=1 -Iinclude -Isrc -O2 -ffp-contract=off -march=rv64gc -static \
    docs/studies/olmoe-parts/qemu_speed.c build/qemu/src/libmoev_kernels.a -o build/qemu_speed
qemu-riscv64 -cpu rv64,v=true,vlen=256,elen=64,vext_spec=v1.0 build/qemu_speed
```

## Calculations

One token with int8 matrices reads 805 + 268 + 103 = 1,177 million int8 weights. At 127 and 138 million per second, that is 9.3 and 8.5 seconds.

With float attention matrices and output layer, 371 million of these run at the speed of float sums, 69 and 109. Together that is 11.7 and 9.2 seconds.

Cycles for a layer's attention matrices, 16.8 million weights, with one token and weights in L1:

- **int8:** the experts of a layer have 50.3 million weights and take 10.5 and 4.6 million cycles ([issue 21](https://github.com/pkp124/moe-v/issues/21)). A third of that is 3.5 and 1.5.
- **Float:** the router takes 0.8 and 0.5 cycles for each weight once it is in L1 ([ADR 0018](../../adr/0018-float-parts.md)), so 13 and 8.4 million.

Attention at 256 tokens: 16 layers x 256 positions x 2,048 values, for keys and for values, is 17 million multiplications.

Keys and values for each token: 2 x 2,048 floats in 16 layers, or 262 kB.
