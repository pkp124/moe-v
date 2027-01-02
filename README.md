# MoeV

MoeV runs mixture-of-experts models on RISC-V systems whose cores have
different vector lengths (VLEN). One copy of the weights serves every core, and
each VLEN has its own kernel.

**Status:** a small model of two MoE layers runs on QEMU and gem5. It gives the same
bits on one core, on cores with one VLEN and on cores with both. Its weights are
random. The published [OLMoE-1B-7B](#running-olmoe) runs on QEMU and chooses the same
tokens as the transformers library in 125 of 128 cases. The other three were nearly a
tie. On 16 simulated cores, sharing tasks through one list takes about half the time of
an equal split for a prompt of 128 tokens. The design and its reasons are in
[docs/design.md](docs/design.md).

New to mixture of experts? Start with the [guide](https://pkp124.github.io/moe-v/),
which explains transformers, MoE and this project with diagrams and animations.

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
sudo apt install cmake ninja-build clang gcc-14-riscv64-linux-gnu qemu-user python3-numpy babeltrace2
cmake --workflow --preset qemu
```

| Preset | What it checks |
| --- | --- |
| `qemu` | All kernels, each test at VLEN 128, 256, 512 and 1024 |
| `qemu-gcc` | The same, built with GCC instead of Clang |
| `host` | Layout, scalar kernel, runtime, layers and small models on your machine, with the address and undefined behaviour sanitizers |
| `host-tsan` | The same with the thread sanitizer, which finds data races |
| `gem5` | Bare-metal firmware on the systems in `systems/`, with timing |

After the first run, `ctest --preset qemu -L vlen1024` runs one vector length,
and `ctest --preset qemu -R panel_i8` runs one test at all of them. Set
`MOEV_TEST_VLENS` to test other lengths.

QEMU shows that results are correct. It says nothing about speed. CI runs every
preset on each pull request.

### Running OLMoE

This runs [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0125) with int8
weights on QEMU and compares its choices with a recorded run. It needs 36 GB of disk, or
8 GB after the published files are deleted, about 10 GB of memory, and Python 3.11 or
later.

```sh
pip install numpy safetensors huggingface_hub
hf download allenai/OLMoE-1B-7B-0125 --local-dir olmoe \
    --revision 9b0c1aa87e34a20052389dce1f0cf01da783f654
tools/olmoe/convert.py olmoe olmoe-int8.moev

cmake --preset qemu -DMOEV_OLMOE="$PWD/olmoe-int8.moev"
cmake --build --preset qemu
ctest --preset qemu -L olmoe --verbose
```

The test runs at VLEN 256 and 1024, and takes 6 to 10 minutes for each on 4 cores. Both give
the same numbers: MoeV makes the same choice in all 63 cases that the recorded run won
clearly, and in 125 of all 128. Up to 8 may differ, because two correct programs round
differently ([why](docs/studies/int8-accuracy/README.md#the-reference-run)).

To run texts of your own, give `build/qemu/tests/next_tokens` the numbers of their tokens,
as described in [next_tokens.c](tests/next_tokens.c).

### Timing on gem5

The `gem5` preset also needs `lld`, Python 3 with NumPy and a `gem5.opt` built for RISC-V,
version 26.0 or later. `tools/build_gem5.sh` builds the version that CI uses, in
about an hour.

```sh
tools/build_gem5.sh ~/gem5
cmake --preset gem5 -DMOEV_GEM5="$HOME/gem5/gem5.opt"
cmake --build --preset gem5
ctest --preset gem5 --verbose
```

Each file in `systems/` describes one system: its core classes and its memory
levels. In their names, `n` is a VLEN 256 core and `w` a VLEN 1024 core, so `2n2w` has
two of each. The gem5 system, the C tables in `moev_platform.h` and the memory map all
come from that file, using the generator in
[riscv](https://github.com/pkp124/riscv/tree/main/platforms/gem5). To change that
repository at the same time, point `FETCHCONTENT_SOURCE_DIR_RISCV` at your copy.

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

## Share tasks between cores

`MoeV::runtime` hands out tasks to one worker per core. It doesn't depend on the
kernels, the platform or an operating system.

```c
moev_run run = {
    .schedule = &moev_default_schedule,
    .tasks = tasks, .num_tasks = num_tasks, .num_experts = num_experts,
    .workers = workers, .num_workers = num_workers, /* fast memory of each core */
    .run_block = run_block, /* one task, or a part of it */
};
/* One core: checks the schedule and orders the tasks. */
if (moev_run_init(&run, workspace) != MOEV_OK) {
    return; /* this schedule can't run on these cores */
}

/* Every core. */
moev_run_worker(&run, core);

/* One core, once all workers are done: did every task run once? */
moev_status status = moev_run_finish(&run);
```

A task whose weights are larger than a block is cut into several. Its blocks run in
order on one core. Rules can also cut a task into slices, which run on several cores
at the same time.

To schedule differently, fill in your own `moev_schedule`. It can set the order of tasks,
the size of blocks and how many to fetch ahead. For more control, give it rules or a
`next_task` function. The easiest way to get rules is a [policy file](docs/policies.md), from which
a tool makes them. They are constant tables. In this example, core 0 runs nothing but
down tasks, and core 1 starts with the busy experts:

```c
/* Experts with at least twice the average number of tokens, then all others. */
static const moev_condition is_busy = {MOEV_FACT_LOAD, MOEV_AT_LEAST, 200};
static const moev_list lists[] = {
    {.when = &is_busy, .num_conditions = 1, .order = MOEV_ORDER_LARGEST_FIRST},
    {.order = MOEV_ORDER_MIXED},
};
static const moev_take all[] = {{.list = 0}, {.list = 1}};
static const moev_only down_only = {.kinds = 1u << MOEV_KIND_DOWN};
static const moev_hart_rules cores[] = {
    {.takes = all, .num_takes = 2, .only = 1u << 0}, /* entry 0 of `only` below */
    {.takes = all, .num_takes = 2},
};
static const moev_rules rules = {
    .lists = lists, .num_lists = 2,
    .only = &down_only, .num_only = 1,
    .harts = cores, .num_harts = 2,
};
static const moev_schedule schedule = {.rules = &rules};
```

[schedule.h](include/moev/schedule.h) explains every field, and `tests/test_rules.c` has more examples. See
[ADR 0015](docs/adr/0015-schedule-separate.md) for what a schedule can and can't change,
[ADR 0022](docs/adr/0022-schedule-rules.md) for the rules, and
[ADR 0023](docs/adr/0023-slices.md) for slices.

## Run a layer

`MoeV::moe` computes a whole mixture-of-experts layer. Every core makes the same call:

```c
moev_moe_pass pass = {
    .layer = &layer, .x = x, .y = y, .tokens = tokens,
    .schedule = &moev_default_schedule,
    .workers = workers, .num_workers = num_workers,
    .barrier = wait_for_all_cores,
    .workspace = workspace, /* moev_moe_workspace_bytes() bytes */
};

moev_status status = moev_moe_forward(&pass, core); /* on every core */
```

The result has the same bits for every schedule, number of cores, vector length and
target, x86 included. If a value overflows, the status says so. The tests check this with one checksum for each case.

## Trace a run

The runtime and the layers can record what each core does and when, on x86, QEMU and
gem5. The recording opens in [Perfetto](https://ui.perfetto.dev) and in tools for the
Common Trace Format. See [docs/tracing.md](docs/tracing.md).

## Layout

| Path | Contents |
| --- | --- |
| `include/moev/` | Public headers |
| `src/kernels/` | One file per kernel variant, sharing `panel_i8_block.inc` |
| `systems/` | System descriptions, from one core to two of each VLEN |
| `firmware/` | Start-up code and the firmware that checks the kernels, the runtime, the layer and the model, and times the kernels |
| `cmake/` | Toolchain files and the functions that register tests |
| `tools/` | The scripts that build gem5, convert recordings and check the links of the guide |
| `tests/` | Test programs for Linux, run by CTest, and the synthetic model |
| `site/` | The guide on GitHub Pages: plain HTML, CSS and JavaScript, without a build step. To see it, run `python3 -m http.server -d site` |
