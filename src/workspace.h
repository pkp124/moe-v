#ifndef MOEV_WORKSPACE_H
#define MOEV_WORKSPACE_H

#include "moev/schedule.h"

/* Gives out the next `bytes` of the workspace, or only counts them if `base` is
 * NULL. Every piece starts on its own cache line. */
static inline void *moev_place(char *base, size_t *used, size_t bytes)
{
    void *piece = base ? base + *used : NULL;
    *used += (bytes + MOEV_WORKSPACE_ALIGN - 1) / MOEV_WORKSPACE_ALIGN * MOEV_WORKSPACE_ALIGN;
    return piece;
}

#endif
