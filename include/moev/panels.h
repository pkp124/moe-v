/* The one weight layout that every core class reads.
 *
 * A weight matrix with `cols` outputs and `depth` inputs is cut into panels of
 * MOEV_PANEL_COLS outputs. Within a panel, the weights that share an input sit
 * next to each other:
 *
 *   data[panel][input][column]      column < MOEV_PANEL_COLS
 *
 * The last panel is padded with zeros. The width is fixed and does not depend
 * on the vector length: 64 int32 sums fill LMUL 8 at VLEN 256 and LMUL 2 at
 * VLEN 1024. */
#ifndef MOEV_PANELS_H
#define MOEV_PANELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOEV_PANEL_COLS 64

/* Sums stay within int32 up to this depth: 2^31 / (128 * 127), rounded down. */
#define MOEV_MAX_DEPTH 132104

typedef struct {
    const int8_t *data; /* moev_panels_i8_bytes() bytes */
    size_t cols;        /* outputs */
    size_t depth;       /* inputs, at most MOEV_MAX_DEPTH */
} moev_panels_i8;

typedef enum {
    MOEV_OK = 0,
    MOEV_ERR_DEPTH,        /* depth is above MOEV_MAX_DEPTH */
    MOEV_ERR_WEIGHT_RANGE, /* a weight is -128 */
} moev_status;

/* Number of panels that hold `cols` outputs. */
size_t moev_panel_count(size_t cols);

/* Storage that moev_panels_i8_pack() needs, padding included. */
size_t moev_panels_i8_bytes(size_t cols, size_t depth);

/* Packs `weights`, stored as weights[output * depth + input], into `storage`
 * and describes the result in `panels`. `storage` must outlive `panels`.
 *
 * Weights must lie in [-127, 127]. The kernels add two products in int16, and
 * -128 * -128 twice would overflow. Inputs may use the whole int8 range. */
moev_status moev_panels_i8_pack(const int8_t *weights, size_t cols, size_t depth, int8_t *storage,
                                moev_panels_i8 *panels);

#ifdef __cplusplus
}
#endif

#endif
