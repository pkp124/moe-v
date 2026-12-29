/* Every hart starts here in machine mode. Hart 0 clears .bss, and the others
 * wait for it. */
#include "moev_platform.h"

#define STACK_SIZE 0x4000

.section .text.start, "ax"
.globl _start
_start:
    csrr a0, mhartid

.option push
.option norelax
    la gp, __global_pointer$
.option pop

    la t0, trap_entry
    csrw mtvec, t0

    /* Turn on the floating-point and vector units: FS and VS to "initial". */
    li t0, 0x2200
    csrs mstatus, t0

    la sp, hart_stacks
    li t0, STACK_SIZE
    addi t1, a0, 1
    mul t0, t0, t1
    add sp, sp, t0

    la t2, bss_cleared
    bnez a0, 2f
    la t0, __bss_start
    la t1, __bss_end
1:  bgeu t0, t1, 1f
    sd zero, 0(t0)
    addi t0, t0, 8
    j 1b
1:  li t0, 1
    fence rw, w
    sw t0, 0(t2)
    j 3f
2:  lw t0, 0(t2)
    beqz t0, 2b
    fence r, rw
3:  call hart_start
4:  j 4b

.balign 4
trap_entry:
    csrr a0, mcause
    csrr a1, mepc
    csrr a2, mtval
    call hart_trap
    j 4b

/* In .data, because .bss is being cleared while the other harts read it. */
.section .data
.balign 4
bss_cleared: .word 0

.section .noinit, "aw", @nobits
.balign 16
hart_stacks: .skip STACK_SIZE * MOEV_NUM_HARTS
