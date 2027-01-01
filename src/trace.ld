/* Adds a trace buffer of moev_trace_bytes bytes to a program. The linker uses this in
 * addition to its usual script. In CMake, moev_add_trace_buffer() passes both. */
SECTIONS
{
  .moev_trace (NOLOAD) : ALIGN(64) {
    moev_trace_begin = .;
    . += moev_trace_bytes;
    moev_trace_end = .;
  }
}
INSERT AFTER .bss;
