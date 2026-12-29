/* Kernel variants. Applications reach them through moev/kernel.h. */
#ifndef MOEV_KERNELS_PANEL_I8_H
#define MOEV_KERNELS_PANEL_I8_H

#include "moev/kernel.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* How far ahead of its multiplications a vector kernel prefetches weights. A
 * row is one cache line. 0 turns it off. On gem5, 16 is best
 * for one token on one or two cores (ADR 0016). */
#ifndef MOEV_ROWS_AHEAD
#define MOEV_ROWS_AHEAD 16
#endif

#define MOEV_DECLARE_PANEL_I8(name)                                                                \
    void name(const int8_t *panel, size_t cols, size_t depth, const int8_t *x, size_t x_stride,    \
              size_t tokens, int32_t *out, size_t out_stride, enum moev_fetch fetch)

/* Whether a vector kernel prefetches in the pass that starts at `token`. */
static inline bool fetches(enum moev_fetch fetch, size_t token)
{
    return fetch == MOEV_FETCH_EVERY_PASS || (fetch == MOEV_FETCH_FIRST_PASS && token == 0);
}

MOEV_DECLARE_PANEL_I8(moev_panel_i8_scalar);
MOEV_DECLARE_PANEL_I8(moev_panel_i8_v256);
MOEV_DECLARE_PANEL_I8(moev_panel_i8_v1024);

#endif
