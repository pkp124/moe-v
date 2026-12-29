/* What firmware gets instead of an operating system: one entry point per hart,
 * a console and a way to stop the simulation. */
#ifndef MOEV_BAREMETAL_H
#define MOEV_BAREMETAL_H

#include "moev/schedule.h"

#include <stdint.h>

#define MOEV_NOINIT __attribute__((section(".noinit"), aligned(64)))

/* Firmware defines this. Every hart calls it, after hart 0 has cleared .bss and
 * each hart has checked its vector length against the system description.
 * The simulation ends when all harts have returned. 0 means success. */
int hart_main(uint32_t hart);

/* Waits until every hart has called it. */
void hart_barrier(void);

/* Describes a hart to the runtime, from the system description. Its fast memory
 * is its share of the largest cache that the system does not share as a whole. */
moev_worker hart_worker(uint32_t hart);

/* Only one hart may print at a time. */
void print_text(const char *text);
void print_number(uint64_t value);

static inline uint64_t read_cycles(void)
{
    uint64_t value;
    __asm__ volatile("fence rw, rw\n\tcsrr %0, mcycle" : "=r"(value)::"memory");
    return value;
}

#endif
