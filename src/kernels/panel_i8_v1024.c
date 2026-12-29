/* Panel kernel for VLEN 1024 and up. One token's 64 int32 sums take LMUL 2, so
 * eight tokens fit: 16 registers of sums, 8 of int16 products and 2 of
 * weights. */
#include "kernels/panel_i8.h"
#include "moev/panels.h"
#include "prefetch.h"

#include <riscv_vector.h>

#define MOEV_W mf2
#define MOEV_A m1
#define MOEV_S m2
#define MOEV_VW vint8mf2_t
#define MOEV_VA vint16m1_t
#define MOEV_VS vint32m2_t

#define MOEV_TOKENS 1
#include "kernels/panel_i8_block.inc"
#define MOEV_TOKENS 2
#include "kernels/panel_i8_block.inc"
#define MOEV_TOKENS 4
#include "kernels/panel_i8_block.inc"
#define MOEV_TOKENS 8
#include "kernels/panel_i8_block.inc"

void moev_panel_i8_v1024(const int8_t *panel, size_t cols, size_t depth, const int8_t *x,
                         size_t x_stride, size_t tokens, int32_t *out, size_t out_stride,
                         enum moev_fetch fetch)
{
    size_t t = 0;
    for (; t + 8 <= tokens; t += 8) {
        block_8(panel, cols, depth, x + t * x_stride, x_stride, out + t * out_stride, out_stride,
                fetches(fetch, t));
    }
    if (t + 4 <= tokens) {
        block_4(panel, cols, depth, x + t * x_stride, x_stride, out + t * out_stride, out_stride,
                fetches(fetch, t));
        t += 4;
    }
    if (t + 2 <= tokens) {
        block_2(panel, cols, depth, x + t * x_stride, x_stride, out + t * out_stride, out_stride,
                fetches(fetch, t));
        t += 2;
    }
    if (t < tokens) {
        block_1(panel, cols, depth, x + t * x_stride, x_stride, out + t * out_stride, out_stride,
                fetches(fetch, t));
    }
}
