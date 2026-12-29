/* Panel kernel for VLEN 256 and up. One token's 64 int32 sums take LMUL 8, so
 * two tokens fill the register file: 16 registers of sums, 4 of int16 products
 * and 4 of weights. */
#include "kernels/panel_i8.h"
#include "moev/panels.h"
#include "prefetch.h"

#include <riscv_vector.h>

#define MOEV_W m2
#define MOEV_A m4
#define MOEV_S m8
#define MOEV_VW vint8m2_t
#define MOEV_VA vint16m4_t
#define MOEV_VS vint32m8_t

#define MOEV_TOKENS 1
#include "kernels/panel_i8_block.inc"
#define MOEV_TOKENS 2
#include "kernels/panel_i8_block.inc"

void moev_panel_i8_v256(const int8_t *panel, size_t cols, size_t depth, const int8_t *x,
                        size_t x_stride, size_t tokens, int32_t *out, size_t out_stride,
                        enum moev_fetch fetch)
{
    size_t t = 0;
    for (; t + 2 <= tokens; t += 2) {
        block_2(panel, cols, depth, x + t * x_stride, x_stride, out + t * out_stride, out_stride,
                fetches(fetch, t));
    }
    if (t < tokens) {
        block_1(panel, cols, depth, x + t * x_stride, x_stride, out + t * out_stride, out_stride,
                fetches(fetch, t));
    }
}
