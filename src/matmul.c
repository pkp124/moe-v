#include "moev/matmul.h"

void moev_matmul_i8(const moev_kernel_i8 *kernel, const moev_panels_i8 *w, size_t panel_begin,
                    size_t panel_end, const int8_t *x, size_t x_stride, size_t tokens, int32_t *out,
                    size_t out_stride)
{
    for (size_t p = panel_begin; p < panel_end; p++) {
        size_t first = p * MOEV_PANEL_COLS;
        size_t left = w->cols - first;
        size_t cols = left < MOEV_PANEL_COLS ? left : MOEV_PANEL_COLS;

        for (size_t t = 0; t < tokens; t++) {
            for (size_t c = 0; c < cols; c++) {
                out[t * out_stride + first + c] = 0;
            }
        }
        kernel->fn(w->data + first * w->depth, cols, w->depth, x, x_stride, tokens, out + first,
                   out_stride, MOEV_FETCH_EVERY_PASS);
    }
}
