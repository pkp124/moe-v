/* A kernel multiplies tokens by one weight panel. Each core class has its own
 * variant, and all variants read the same panels and return the same bits. */
#ifndef MOEV_KERNEL_H
#define MOEV_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Computes, for each token t and each column c < cols:
 *
 *   out[t * out_stride + c] = sum over k < depth of
 *                             x[t * x_stride + k] * panel[k * MOEV_PANEL_COLS + c]
 *
 * with cols <= MOEV_PANEL_COLS and depth <= MOEV_MAX_DEPTH. Overwrites `out`. */
typedef void (*moev_panel_i8_fn)(const int8_t *panel, size_t cols, size_t depth, const int8_t *x,
                                 size_t x_stride, size_t tokens, int32_t *out, size_t out_stride);

typedef struct {
    const char *name;
    unsigned min_vlen; /* in bits, 0 for the scalar kernel */
    moev_panel_i8_fn fn;
} moev_kernel_i8;

/* All kernels in this build, ordered by min_vlen. The scalar one comes first. */
const moev_kernel_i8 *moev_kernels_i8(size_t *count);

/* The kernel with the largest min_vlen that a hart with `vlen` can run. Falls
 * back to the scalar kernel, so the result is never NULL. */
const moev_kernel_i8 *moev_kernel_i8_for_vlen(unsigned vlen);

/* Vector length of the calling hart in bits, or 0 in a build without RVV.
 * On RISC-V the hart must have the vector extension enabled. */
unsigned moev_hart_vlen(void);

#ifdef __cplusplus
}
#endif

#endif
