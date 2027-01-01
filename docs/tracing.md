# Tracing a run

MoeV can record what each core (hart) does and when. The recording is in the [Common Trace Format](https://diamon.org/ctf/) (CTF), and a tool converts it for [Perfetto](https://ui.perfetto.dev). Reasons are in [ADR 0021](adr/0021-tracing.md).

All commands start in the main folder of the repository.

## Record

**x86 and QEMU.** `next_tokens` records if `MOEV_TRACE` names a file. This runs the small model with 3 threads, a prompt of 4 tokens and 2 more:

```sh
cmake --preset qemu && cmake --build --preset qemu
echo "4 30 126 194 115 120 166" | MOEV_TRACE=build/run.bin \
    QEMU_CPU=rv64,v=true,vext_spec=v1.0,vlen=1024,elen=64 \
    qemu-riscv64 -L /usr/riscv64-linux-gnu \
    build/qemu/tests/next_tokens build/qemu/tests/small.moev 3
```

On x86, use the `host` preset and run `build/host/tests/next_tokens build/host/tests/small.moev 3`. Times under QEMU are those of the emulator, and say nothing about a real core.

**gem5.** The test `forward_check.1n1w` always records. To record all firmware, give it a buffer:

```sh
cmake --preset gem5 -DMOEV_TRACE_BYTES=4194304
cmake --build --preset gem5
ctest --preset gem5 -R model_check.2n2w
```

The recording is `build/gem5/firmware/<test>_<system>.m5out/moev_trace.bin`, also if the firmware fails or traps.

**Elsewhere.** Copy the memory from `moev_trace_begin` to `moev_trace_end` with a debugger. It is valid at any moment.

## Look at it

```sh
tools/read_trace.py build/run.bin --perfetto build/run.json --ctf build/run-ctf
babeltrace2 build/run-ctf
```

Open `build/run.json` with "Open trace file" on [ui.perfetto.dev](https://ui.perfetto.dev). The page reads it in your browser, without uploading it. Keys W, S, A and D zoom and move.

Each hart is a row, and work inside other work is drawn below it. All spans and their values are listed in [`trace.h`](../include/moev/trace.h). Tasks are named after their expert and stage. Outside the MoE layers, experts 0 to 4 are the matrices q, k, v, o and the output matrix.

"Query (SQL)" in Perfetto adds up times:

```sql
select thread.name, slice.category, count(*) as times, sum(dur) as ns
from slice join thread_track on slice.track_id = thread_track.id join thread using (utid)
group by 1, 2 order by 1, 4 desc
```

On gem5 all systems run at 1 GHz, so 1 ns is one cycle.

## Add it to a program

1. Link a buffer: `moev_add_trace_buffer(app 1048576)` in CMake, or `-Wl,-T,src/trace.ld -Wl,--defsym=moev_trace_bytes=1048576`. Changing the size only links the program again.
2. Call `moev_trace_start()` on every hart, with a clock.
3. Save the buffer at the end.

To time something of your own:

```c
MOEV_TRACE_BEGIN(hart, USER, 1);
/* ... */
MOEV_TRACE_END(hart, USER);
```

For a new kind of span, add a line to `MOEV_TRACE_SPANS` in `trace.h`. The tool reads that list, so read a recording with the version of MoeV that made it.

## Size

An event takes 12 bytes, and 4 more for each value. A block takes 32 bytes, and a task 40. The small model takes about 35 kB for each hart in `forward_check.1n1w`. When the part of a hart is full, its later events are counted but not kept, and the tool says how many. The name of its row in Perfetto says so too.
