#include "moev/schedule.h"
#include "prefetch.h"

enum { CACHE_LINE = 64 };

void moev_fetch_to_cache(const void *weights, size_t bytes)
{
    /* Start at a line boundary, so that the last line is never missed. */
    size_t before = (uintptr_t) weights % CACHE_LINE;
    uintptr_t line = (uintptr_t) weights - before;
    for (size_t i = 0; i < before + bytes; i += CACHE_LINE) {
        moev_prefetch(line + i);
    }
}
