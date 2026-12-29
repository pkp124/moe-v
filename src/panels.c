#include "moev/panels.h"

size_t moev_panel_count(size_t cols)
{
    return cols / MOEV_PANEL_COLS + (cols % MOEV_PANEL_COLS != 0);
}

size_t moev_panels_i8_bytes(size_t cols, size_t depth)
{
    return moev_panel_count(cols) * MOEV_PANEL_COLS * depth;
}

moev_status moev_panels_i8_pack(const int8_t *weights, size_t cols, size_t depth, int8_t *storage,
                                moev_panels_i8 *panels)
{
    if (depth > MOEV_MAX_DEPTH) {
        return MOEV_ERR_DEPTH;
    }

    int8_t *dst = storage;
    for (size_t first = 0; first < cols; first += MOEV_PANEL_COLS) {
        for (size_t k = 0; k < depth; k++) {
            for (size_t c = first; c < first + MOEV_PANEL_COLS; c++) {
                int8_t value = c < cols ? weights[c * depth + k] : 0;
                if (value == INT8_MIN) {
                    return MOEV_ERR_WEIGHT_RANGE;
                }
                *dst++ = value;
            }
        }
    }

    *panels = (moev_panels_i8){.data = storage, .cols = cols, .depth = depth};
    return MOEV_OK;
}
