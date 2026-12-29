# Panel width

Kernel speed for different panel widths, the evidence for the options in [ADR 0002](../../adr/0002-shared-weight-layout.md).

| File | What it is |
| --- | --- |
| `gen.py` | Writes a kernel for each width, built on `src/kernels/panel_i8_block.inc` |
| `layout.c` | Bare-metal program that times one of them, chosen with `-DCASE=0` to `4` |
| `prefetcher.patch` | Adds a stride prefetcher to the gem5 system. It applies to the [riscv](https://github.com/pkp124/riscv) repository |
| `results-*.txt` | Speeds in hundredths of a multiply-add per cycle, by level that holds the weights |

These are throwaway programs. To run them, start `gen.py` in the top folder of this repository, which writes the kernels to `firmware/`. Then copy `layout.c` there and build it with those kernels and one `CASE`.
