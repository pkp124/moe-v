#include "kernels/panel_i8.h"
#include "moev/panels.h"

void moev_panel_i8_scalar(const int8_t *panel, size_t cols, size_t depth, const int8_t *x,
                          size_t x_stride, size_t tokens, int32_t *out, size_t out_stride,
                          enum moev_fetch fetch)
{
    (void) fetch;
    for (size_t t = 0; t < tokens; t++) {
        for (size_t c = 0; c < cols; c++) {
            int32_t sum = out[t * out_stride + c];
            for (size_t k = 0; k < depth; k++) {
                sum += x[t * x_stride + k] * panel[k * MOEV_PANEL_COLS + c];
            }
            out[t * out_stride + c] = sum;
        }
    }
}
