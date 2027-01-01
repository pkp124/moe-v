# 0021. Record traces in CTF, in a buffer from the linker

**Status:** Accepted, 2027-01-01

## Context

Until now, a run gave totals, such as cycles for a layer. They don't show what each core did, when it waited or for whom. A recording should work on x86, QEMU and bare metal on gem5, and change the run as little as possible ([issue 47](https://github.com/pkp124/moe-v/issues/47)).

## Options

**Format**

| Option | For | Against |
| --- | --- | --- |
| **CTF 1.8** | A standard made for tracers on small systems. Events are a few words in memory. Babeltrace and Trace Compass read it | Perfetto doesn't, so it needs a converter |
| CTF 2 | Its description is JSON instead of a language of its own | Needs Babeltrace 2.1, and Ubuntu 24.04 has 2.0 |
| Perfetto's own format | Opens directly | Sizes that depend on the values, and its library needs C++ and an operating system |
| JSON for Perfetto, written by MoeV | No tool needed | Formatting text on bare metal is slow, and takes several times the memory |
| A format of our own | Free choice | Only our tool reads it |

**Turning it on**

| Option | For | Against |
| --- | --- | --- |
| **A buffer chosen when the program is linked** | One build of the libraries. The linker script can also choose the memory | A trace point costs a load and a branch without a buffer |
| A build option | Costs nothing when off | Every preset twice, and the program that is measured is not the one that is traced |
| Memory given at run time | No linker script | Each program has to reserve it itself |

**When the buffer is full**

| Option | For | Against |
| --- | --- | --- |
| **Keep the first events** | Every span that is kept has its start. Simple | The end of a long run is missing |
| Keep the last events | Shows what came before a crash | Needs smaller packets, and spans without a start |

## Decision

1. **The buffer holds CTF 1.8**, one packet for each hart. `tools/read_trace.py` adds the description that CTF needs, and converts to JSON for Perfetto.
2. **The linker provides the buffer and its size.** Without one, nothing is recorded.
3. **The first events are kept**, and lost ones are counted.

**Why:** a copy of the memory is the whole recording, so nothing else has to run on the target: gem5, a debugger or a file can save it. Harts share nothing while they record. The cost without a buffer is small enough to leave the trace points in every build.

## Consequences

- Cost for one token through a layer of OLMoE's size on 1 + 1 cores in gem5:

  | Program | Million cycles | More |
  | --- | --- | --- |
  | Before this change | 8.97 | |
  | With trace points, without a buffer | 9.00 | 0.3% |
  | Recording | 9.60 | 7% |

- Without a buffer, the cost was 1.4% until each hart looked only once for each task list whether it is recorded. The weights push the flag out of the caches between blocks.
- Recording costs about 160 cycles for each event, probably because the weights push the buffer out too. One token is the worst case, because blocks are shortest then. Compare recorded runs only with recorded runs.

- Trace points sit around tasks and blocks, never inside kernels.
- The names of the spans are only in `trace.h`, so a recording must be read with the version of MoeV that made it. The converted CTF folder describes itself.
- All harts of a system need one clock. Systems with cores of different speeds will need a shared timer.
- Keeping the last events can be added later, with several packets for each hart.
