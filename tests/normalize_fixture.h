/* Three rows to normalize. Uses no C library, so that the firmware can run them
 * too. */
#ifndef MOEV_NORMALIZE_FIXTURE_H
#define MOEV_NORMALIZE_FIXTURE_H

#include "kernels/float_ops.h"
#include "plain_moe.h"

enum { NORMALIZE_WIDTH = 2048 }; /* as in OLMoE */

/* Of the results, the same on every target. 0 if a row is refused. */
static const uint32_t normalize_expected = 0x6cfe3cd0;

/* `x` and `weights` have room for NORMALIZE_WIDTH values. */
static inline uint32_t normalize_checksum(const moev_float_ops *ops, float *x, float *weights)
{
    /* With these lengths, adding in another order or merging the multiply and add
     * changes the results. */
    static const struct {
        size_t count;
        float size;
    } rows[] = {{NORMALIZE_WIDTH, 0.01f}, {48, 1e-3f}, {22, 1e15f}};
    uint32_t checksum = 0;
    for (size_t r = 0; r < sizeof rows / sizeof rows[0]; r++) {
        for (size_t i = 0; i < rows[r].count; i++) {
            x[i] = ((float) (i * 37 % 101) - 50.0f) * rows[r].size;
            weights[i] = 0.1f * (float) (i % 13);
        }
        if (!ops->normalize(x, weights, 1e-5f, rows[r].count, x)) {
            return 0;
        }
        checksum = checksum * 31 + plain_checksum(x, rows[r].count * sizeof x[0]);
    }
    return checksum;
}

#endif
