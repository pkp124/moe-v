/* The float parts of a layer. Every version returns the same bits, so multiply
 * and add are always two steps, and sums are added in a fixed order. */
#ifndef MOEV_KERNELS_FLOAT_OPS_H
#define MOEV_KERNELS_FLOAT_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *name;

    /* False if any value is infinite or not a number. */
    bool (*all_finite)(const float *x, size_t count);

    /* sums[c] = factor * (sum over r < rows of table[r * stride + c] * x[r]) for
     * c < cols, added in the order of r. */
    void (*sum_rows)(const float *table, size_t stride, size_t cols, size_t rows, const float *x,
                     float factor, float *sums);

    /* Rotates the pairs a = x[i] and b = x[i + half]:
     * x[i] = a * cosines[i] - b * sines[i], x[i + half] = b * cosines[i] + a * sines[i] */
    void (*rotate)(float *x, const float *cosines, const float *sines, size_t half);

    /* Replaces x[i] by e^(x[i] - largest), and returns the total, added in the
     * order of i. */
    float (*softmax)(float *x, size_t count);

    /* out[i] = sums[i] * (factor * scales[i]) */
    void (*scale)(const int32_t *sums, const float *scales, float factor, size_t count, float *out);

    /* x[i] = silu(x[i]) */
    void (*silu)(float *x, size_t count);

    /* x[i] *= y[i] */
    void (*multiply)(float *x, const float *y, size_t count);

    /* out[i] = x[i] * (1 / sqrt(mean of x[i]^2 + eps)) * weights[i], with the
     * squares added in the order of i. eps must be above 0. `out` may be `x`.
     * Returns false if the sum of the squares is infinite or not a number, and
     * `out` can't be used then. */
    bool (*normalize)(const float *x, const float *weights, float eps, size_t count, float *out);

    /* Turns x into int8, with x[i] close to out[i] * scale. If any value is
     * infinite or not a number, returns false, and `out` and `scale` are 0. */
    bool (*quantize)(const float *x, size_t count, int8_t *out, float *scale);

    /* y[i] += factor * x[i] */
    void (*add_scaled)(float *y, const float *x, float factor, size_t count);

    void (*copy)(int8_t *out, const int8_t *x, size_t count);

    /* y[i] += x[i], for int32 that may be kept in the place of floats */
    void (*add_int32)(void *y, const void *x, size_t count);
} moev_float_ops;

/* Below this, 127 / largest could overflow, so quantize() returns zeros. */
#define MOEV_SMALLEST_ROW 1e-36f

extern const moev_float_ops moev_float_ops_scalar;
extern const moev_float_ops moev_float_ops_rvv; /* only in builds with RVV */

/* The fastest version for a hart whose vectors have `vlen` bits, or 0 for a hart
 * without them. The vector version needs at least 128. */
const moev_float_ops *moev_float_ops_for_vlen(unsigned vlen);

#endif
