/* The weights file of the small random model that tools/olmoe/convert.py makes.
 * MOEV_SMALL_MODEL is its path. */
    .section .rodata
    .balign 64
    .globl small_model_file
small_model_file:
    .incbin MOEV_SMALL_MODEL
    .globl small_model_end
small_model_end:
    .byte 0

#if defined(__ELF__)
    .section .note.GNU-stack, "", %progbits
#endif
