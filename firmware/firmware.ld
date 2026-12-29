/* The RAM region comes from the system description. */
INCLUDE moev_memory.ld

OUTPUT_ARCH(riscv)
ENTRY(_start)

SECTIONS
{
  .text : { *(.text.start) *(.text .text.*) } > RAM
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > RAM
  .data : ALIGN(16) {
    *(.data .data.*)
    PROVIDE(__global_pointer$ = . + 0x800);
    *(.sdata .sdata.*)
  } > RAM
  .bss (NOLOAD) : ALIGN(16) {
    __bss_start = .;
    *(.sbss .sbss.* .bss .bss.* COMMON)
    . = ALIGN(16);
    __bss_end = .;
  } > RAM
  /* Large buffers that the firmware fills itself, so start-up can skip them. */
  .noinit (NOLOAD) : ALIGN(64) { *(.noinit .noinit.*) } > RAM
  /DISCARD/ : { *(.eh_frame) }
}
