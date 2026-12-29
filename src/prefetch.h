/* Asks the caches to load a line, without waiting for it. The address may lie
 * outside any object, because a prefetch never faults. */
#ifndef MOEV_PREFETCH_H
#define MOEV_PREFETCH_H

#include <stdint.h>

static inline void moev_prefetch(uintptr_t address)
{
#ifdef __riscv
    /* prefetch.r, spelled out so that the build does not need Zicbop. Cores
     * without that extension ignore it. */
    __asm__ volatile(".insn i 0x13, 6, x0, %0, 1" ::"r"(address));
#else
    __builtin_prefetch((const void *) address);
#endif
}

#endif
