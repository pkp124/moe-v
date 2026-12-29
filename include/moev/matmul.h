#ifndef MOEV_MATMUL_H
#define MOEV_MATMUL_H

#include "moev/kernel.h"
#include "moev/panels.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Multiplies `tokens` rows of `x` by panels [panel_begin, panel_end) of `w`.
 *
 * `x` and `out` point to the first token, and `out` to its column 0, whichever
 * panels are computed. A matrix can therefore be split by token range, by
 * panel range or both, and the parts can run on different harts. */
void moev_matmul_i8(const moev_kernel_i8 *kernel, const moev_panels_i8 *w, size_t panel_begin,
                    size_t panel_end, const int8_t *x, size_t x_stride, size_t tokens, int32_t *out,
                    size_t out_stride);

#ifdef __cplusplus
}
#endif

#endif
