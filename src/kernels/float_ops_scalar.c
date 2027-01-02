/* Plain C, for cores without vectors and as the reference for the others. */
#include "float_math.h"
#include "kernels/float_ops.h"

static bool all_finite(const float *x, size_t count)
{
    float zero = 0.0f;
    for (size_t i = 0; i < count; i++) {
        zero += x[i] * 0.0f; /* infinity * 0 is not a number */
    }
    return zero == 0.0f;
}

static void sum_rows(const float *table, size_t stride, size_t cols, size_t rows, const float *x,
                     float factor, float *sums)
{
    for (size_t c = 0; c < cols; c++) {
        sums[c] = 0.0f;
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            sums[c] += table[r * stride + c] * x[r];
        }
    }
    for (size_t c = 0; c < cols; c++) {
        sums[c] *= factor;
    }
}

static void rotate(float *x, const float *cosines, const float *sines, size_t half)
{
    for (size_t i = 0; i < half; i++) {
        float a = x[i];
        float b = x[i + half];
        x[i] = a * cosines[i] - b * sines[i];
        x[i + half] = b * cosines[i] + a * sines[i];
    }
}

static float softmax(float *x, size_t count)
{
    float largest = count ? x[0] : 0.0f;
    for (size_t i = 1; i < count; i++) {
        largest = x[i] > largest ? x[i] : largest;
    }
    float total = 0.0f;
    for (size_t i = 0; i < count; i++) {
        x[i] = moev_expf(x[i] - largest);
        total += x[i];
    }
    return total;
}

static void scale(const int32_t *sums, const float *scales, float factor, size_t count, float *out)
{
    for (size_t i = 0; i < count; i++) {
        out[i] = (float) sums[i] * (factor * scales[i]);
    }
}

static void silu(float *x, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        x[i] = moev_silu(x[i]);
    }
}

static void multiply(float *x, const float *y, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        x[i] *= y[i];
    }
}

static bool normalize(const float *x, const float *weights, float eps, size_t count, float *out)
{
    if (count == 0) {
        return true;
    }
    float sum = 0.0f;
    for (size_t i = 0; i < count; i++) {
        sum += x[i] * x[i];
    }
    float factor = 1.0f / moev_sqrtf(sum / (float) count + eps);
    for (size_t i = 0; i < count; i++) {
        out[i] = x[i] * factor * weights[i];
    }
    return sum <= FLT_MAX;
}

static bool quantize(const float *x, size_t count, int8_t *out, float *row_scale)
{
    bool finite = all_finite(x, count);
    float largest = 0.0f;
    for (size_t i = 0; i < count; i++) {
        float size = x[i] < 0.0f ? -x[i] : x[i];
        largest = size > largest ? size : largest;
    }
    if (!finite || largest < MOEV_SMALLEST_ROW) {
        for (size_t i = 0; i < count; i++) {
            out[i] = 0;
        }
        *row_scale = 0.0f;
        return finite;
    }
    float inverse = 127.0f / largest;
    for (size_t i = 0; i < count; i++) {
        out[i] = (int8_t) moev_round(x[i] * inverse);
    }
    *row_scale = largest / 127.0f;
    return true;
}

static void add_scaled(float *y, const float *x, float factor, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        y[i] += factor * x[i];
    }
}

static void copy(int8_t *out, const int8_t *x, size_t count)
{
    __builtin_memcpy(out, x, count);
}

static void add_int32(void *y, const void *x, size_t count)
{
    for (size_t i = 0; i < count * sizeof(int32_t); i += sizeof(int32_t)) {
        int32_t a, b;
        __builtin_memcpy(&a, (const char *) y + i, sizeof a);
        __builtin_memcpy(&b, (const char *) x + i, sizeof b);
        a += b;
        __builtin_memcpy((char *) y + i, &a, sizeof a);
    }
}

const moev_float_ops moev_float_ops_scalar = {
    .name = "float_ops_scalar",
    .all_finite = all_finite,
    .sum_rows = sum_rows,
    .rotate = rotate,
    .softmax = softmax,
    .scale = scale,
    .silu = silu,
    .multiply = multiply,
    .normalize = normalize,
    .quantize = quantize,
    .add_scaled = add_scaled,
    .copy = copy,
    .add_int32 = add_int32,
};
