#include "moev/schedule.h"

enum { CACHE_LINE = 64 };

void moev_fetch_to_cache(const void *weights, size_t bytes)
{
    /* Start at a line boundary, so that the last line is never missed. */
    size_t before = (uintptr_t) weights % CACHE_LINE;
    const char *line = (const char *) weights - before;
    for (size_t i = 0; i < before + bytes; i += CACHE_LINE) {
#ifdef __riscv
        /* prefetch.r, spelled out so that the build does not need Zicbop. */
        __asm__ volatile(".insn i 0x13, 6, x0, %0, 1" ::"r"(line + i));
#else
        __builtin_prefetch(line + i);
#endif
    }
}
