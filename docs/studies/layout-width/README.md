# Panel width

Kernel speed for different panel widths, the evidence for the options in [ADR 0002](../../adr/0002-shared-weight-layout.md).

| File | What it is |
| --- | --- |
| `gen.py` | Writes a kernel for each width, built on `src/kernels/panel_i8_block.inc` |
| `layout.c` | Bare-metal program that times one of them, chosen with `-DCASE=0` to `4` |
| `prefetcher.patch` | Adds a stride prefetcher to the gem5 system |
| `results-*.txt` | Speeds in hundredths of a multiply-add per cycle, by level that holds the weights |

These are throwaway programs. They need the kernels and firmware from pull request [#4](https://github.com/pkp124/moe-v/pull/4).
