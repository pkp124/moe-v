# MoeV

MoeV runs mixture-of-experts models on RISC-V systems whose cores have
different vector lengths (VLEN). One copy of the weights serves every core, and
each VLEN has its own kernel.

**Status:** the int8 kernels and the shared weight layout work on QEMU. The
runtime that shares work between cores comes next. The design and its reasons are
in [docs/design.md](docs/design.md).

```mermaid
flowchart LR
    w["Weights"] -- moev_panels_i8_pack --> p[("One copy,<br/>64-wide panels")]
    p --> k256["panel_i8_v256"]
    p --> k1024["panel_i8_v1024"]
    p --> s["panel_i8_scalar"]
    k256 --> o["Same int32 results"]
    k1024 --> o
    s --> o
```

## Build and test

On Ubuntu 24.04:

```sh
sudo apt install cmake ninja-build clang gcc-14-riscv64-linux-gnu qemu-user
cmake --workflow --preset qemu
```

| Preset | What it checks |
| --- | --- |
| `qemu` | All kernels, each test at VLEN 128, 256, 512 and 1024 |
| `qemu-gcc` | The same, built with GCC instead of Clang |
| `host` | Layout and scalar kernel on your machine, with sanitizers |

After the first run, `ctest --preset qemu -L vlen1024` runs one vector length,
and `ctest --preset qemu -R panel_i8` runs one test at all of them. Set
`MOEV_TEST_VLENS` to test other lengths.

QEMU shows that results are correct. It says nothing about speed.

## Use the kernels

```cmake
target_link_libraries(app PRIVATE MoeV::kernels)
```

```c
const moev_kernel_i8 *kernel = moev_kernel_i8_for_vlen(moev_hart_vlen());

moev_panels_i8 w;
moev_panels_i8_pack(weights, cols, depth, storage, &w);
moev_matmul_i8(kernel, &w, 0, moev_panel_count(cols), x, x_stride, tokens, out, out_stride);
```

Weights must lie in -127 to 127. Inputs may use all of int8.

## Layout

| Path | Contents |
| --- | --- |
| `include/moev/` | Public headers |
| `src/kernels/` | One file per kernel variant, sharing `panel_i8_block.inc` |
| `cmake/` | Toolchain file and the function that registers tests |
| `tests/` | Test programs, run by CTest |
