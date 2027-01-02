/* Vector code for every VLEN. Unlike in the int8 kernels, one LMUL suits all
 * lengths: 4 where a function needs many registers, 8 elsewhere (ADR 0018).
 *
 * float_math.h explains the steps of exp and silu. They are the same here, in the
 * same order. Multiply and add are never merged, because that rounds once
 * instead of twice. Sums use vfredosum. QEMU and gem5 also add in order for
 * vfredusum, so no test would find it, but hardware may not. */
#include "float_math.h"
#include "kernels/float_ops.h"
#include "prefetch.h"

#include <riscv_vector.h>

/* How far ahead sum_rows() prefetches, in the bytes that it reads. 16 cache lines,
 * as in the int8 kernels. */
enum { BYTES_AHEAD = 1024, LINE_BYTES = 64 };

/* The largest |x[i]| as the bits of a float. Without the sign, bits have the
 * same order as values. Infinity comes after them, and then what is not a
 * number. */
static uint32_t largest_bits(const float *x, size_t count)
{
    vuint32m1_t largest = __riscv_vmv_v_x_u32m1(0, 1);
    for (size_t vl; count > 0; count -= vl, x += vl) {
        vl = __riscv_vsetvl_e32m8(count);
        vuint32m8_t bits = __riscv_vle32_v_u32m8((const uint32_t *) (const void *) x, vl);
        bits = __riscv_vand_vx_u32m8(bits, 0x7fffffff, vl);
        largest = __riscv_vredmaxu_vs_u32m8_u32m1(bits, largest, vl);
    }
    return __riscv_vmv_x_s_u32m1_u32(largest);
}

static const uint32_t infinity_bits = 0x7f800000;

static bool all_finite(const float *x, size_t count)
{
    return largest_bits(x, count) < infinity_bits;
}

static void sum_rows(const float *table, size_t stride, size_t cols, size_t rows, const float *x,
                     float factor, float *sums)
{
    for (size_t vl, first = 0; first < cols; first += vl) {
        vl = __riscv_vsetvl_e32m8(cols - first);
        const size_t bytes = vl * sizeof *table;
        const size_t rows_ahead = bytes < BYTES_AHEAD ? BYTES_AHEAD / bytes : 1;
        const size_t ahead = rows_ahead * stride * sizeof *table;
        vfloat32m8_t sum = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        const float *row = table + first;
        for (size_t r = 0; r < rows; r++, row += stride) {
            for (size_t b = 0; b < bytes; b += LINE_BYTES) {
                moev_prefetch((uintptr_t) row + ahead + b);
            }
            vfloat32m8_t product = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(row, vl), x[r], vl);
            sum = __riscv_vfadd_vv_f32m8(sum, product, vl);
        }
        __riscv_vse32_v_f32m8(sums + first, __riscv_vfmul_vf_f32m8(sum, factor, vl), vl);
    }
}

static void rotate(float *x, const float *cosines, const float *sines, size_t half)
{
    for (size_t vl, i = 0; i < half; i += vl) {
        vl = __riscv_vsetvl_e32m4(half - i);
        vfloat32m4_t a = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t b = __riscv_vle32_v_f32m4(x + half + i, vl);
        vfloat32m4_t c = __riscv_vle32_v_f32m4(cosines + i, vl);
        vfloat32m4_t s = __riscv_vle32_v_f32m4(sines + i, vl);
        vfloat32m4_t low = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(a, c, vl),
                                                  __riscv_vfmul_vv_f32m4(b, s, vl), vl);
        vfloat32m4_t high = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(b, c, vl),
                                                   __riscv_vfmul_vv_f32m4(a, s, vl), vl);
        __riscv_vse32_v_f32m4(x + i, low, vl);
        __riscv_vse32_v_f32m4(x + half + i, high, vl);
    }
}

/* Adds a half away from zero, for a conversion that cuts off the fraction. */
#define MOEV_ADD_HALF(lmul, x, vl)                                                                 \
    __riscv_vfadd_vv_f32##lmul(                                                                    \
        x, __riscv_vfsgnj_vv_f32##lmul(__riscv_vfmv_v_f_f32##lmul(0.5f, vl), x, vl), vl)

static inline vfloat32m4_t multiply_add(vfloat32m4_t p, vfloat32m4_t r, float c, size_t vl)
{
    return __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), c, vl);
}

static inline vfloat32m4_t exp_m4(vfloat32m4_t x, size_t vl)
{
    /* These also turn what is not a number into -87. */
    x = __riscv_vfmax_vf_f32m4(x, -87.0f, vl);
    x = __riscv_vfmin_vf_f32m4(x, 88.0f, vl);

    vfloat32m4_t scaled = __riscv_vfmul_vf_f32m4(x, 1.44269504f, vl);
    vint32m4_t n = __riscv_vfcvt_rtz_x_f_v_i32m4(MOEV_ADD_HALF(m4, scaled, vl), vl);
    vfloat32m4_t whole = __riscv_vfcvt_f_x_v_f32m4(n, vl);
    vfloat32m4_t r = __riscv_vfsub_vv_f32m4(x, __riscv_vfmul_vf_f32m4(whole, 0.693359375f, vl), vl);
    r = __riscv_vfsub_vv_f32m4(r, __riscv_vfmul_vf_f32m4(whole, -2.12194440e-4f, vl), vl);

    vfloat32m4_t p = __riscv_vfmul_vf_f32m4(r, 1.0f / 5040.0f, vl);
    p = __riscv_vfadd_vf_f32m4(p, 1.0f / 720.0f, vl);
    p = multiply_add(p, r, 1.0f / 120.0f, vl);
    p = multiply_add(p, r, 1.0f / 24.0f, vl);
    p = multiply_add(p, r, 1.0f / 6.0f, vl);
    p = multiply_add(p, r, 0.5f, vl);
    p = multiply_add(p, r, 1.0f, vl);
    p = multiply_add(p, r, 1.0f, vl);

    vint32m4_t power = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(power), vl);
}

static float softmax(float *x, size_t count)
{
    if (count == 0) {
        return 0.0f;
    }
    vfloat32m1_t largest = __riscv_vfmv_s_f_f32m1(x[0], 1);
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m4(count - i);
        largest = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vle32_v_f32m4(x + i, vl), largest, vl);
    }
    float subtract = __riscv_vfmv_f_s_f32m1_f32(largest);
    vfloat32m1_t total = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m4(count - i);
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        v = exp_m4(__riscv_vfsub_vf_f32m4(v, subtract, vl), vl);
        total = __riscv_vfredosum_vs_f32m4_f32m1(v, total, vl); /* one after the other */
        __riscv_vse32_v_f32m4(x + i, v, vl);
    }
    return __riscv_vfmv_f_s_f32m1_f32(total);
}

static void scale(const int32_t *sums, const float *scales, float factor, size_t count, float *out)
{
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m8(count - i);
        vfloat32m8_t sum = __riscv_vfcvt_f_x_v_f32m8(__riscv_vle32_v_i32m8(sums + i, vl), vl);
        vfloat32m8_t by = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(scales + i, vl), factor, vl);
        __riscv_vse32_v_f32m8(out + i, __riscv_vfmul_vv_f32m8(sum, by, vl), vl);
    }
}

static void silu(float *x, size_t count)
{
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m4(count - i);
        vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t below = exp_m4(__riscv_vfneg_v_f32m4(v, vl), vl);
        below = __riscv_vfadd_vf_f32m4(below, 1.0f, vl);
        vfloat32m4_t result = __riscv_vfdiv_vv_f32m4(v, below, vl);
        /* Below -88 the result is x * 0. */
        vbool8_t small = __riscv_vmflt_vf_f32m4_b8(v, -88.0f, vl);
        result = __riscv_vfmul_vf_f32m4_mu(small, result, v, 0.0f, vl);
        __riscv_vse32_v_f32m4(x + i, result, vl);
    }
}

static void multiply(float *x, const float *y, size_t count)
{
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m8(count - i);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(x + i, vl);
        v = __riscv_vfmul_vv_f32m8(v, __riscv_vle32_v_f32m8(y + i, vl), vl);
        __riscv_vse32_v_f32m8(x + i, v, vl);
    }
}

static bool normalize(const float *x, const float *weights, float eps, size_t count, float *out)
{
    if (count == 0) {
        return true;
    }
    vfloat32m1_t total = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m8(count - i);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(x + i, vl);
        v = __riscv_vfmul_vv_f32m8(v, v, vl);
        total = __riscv_vfredosum_vs_f32m8_f32m1(v, total, vl); /* one after the other */
    }
    float sum = __riscv_vfmv_f_s_f32m1_f32(total);
    float factor = 1.0f / moev_sqrtf(sum / (float) count + eps);
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m8(count - i);
        vfloat32m8_t v = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), factor, vl);
        v = __riscv_vfmul_vv_f32m8(v, __riscv_vle32_v_f32m8(weights + i, vl), vl);
        __riscv_vse32_v_f32m8(out + i, v, vl);
    }
    return sum <= FLT_MAX;
}

static bool quantize(const float *x, size_t count, int8_t *out, float *row_scale)
{
    union {
        uint32_t bits;
        float value;
    } largest = {.bits = largest_bits(x, count)};
    bool finite = largest.bits < infinity_bits;
    if (!finite || largest.value < MOEV_SMALLEST_ROW) {
        for (size_t vl, i = 0; i < count; i += vl) {
            vl = __riscv_vsetvl_e8m8(count - i);
            __riscv_vse8_v_i8m8(out + i, __riscv_vmv_v_x_i8m8(0, vl), vl);
        }
        *row_scale = 0.0f;
        return finite;
    }
    float inverse = 127.0f / largest.value;
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m8(count - i);
        vfloat32m8_t v = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), inverse, vl);
        vint16m4_t rounded = __riscv_vfncvt_rtz_x_f_w_i16m4(MOEV_ADD_HALF(m8, v, vl), vl);
        __riscv_vse8_v_i8m2(out + i, __riscv_vncvt_x_x_w_i8m2(rounded, vl), vl);
    }
    *row_scale = largest.value / 127.0f;
    return true;
}

static void add_scaled(float *y, const float *x, float factor, size_t count)
{
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m8(count - i);
        vfloat32m8_t product = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), factor, vl);
        vfloat32m8_t sum = __riscv_vfadd_vv_f32m8(__riscv_vle32_v_f32m8(y + i, vl), product, vl);
        __riscv_vse32_v_f32m8(y + i, sum, vl);
    }
}

static void copy(int8_t *out, const int8_t *x, size_t count)
{
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e8m8(count - i);
        __riscv_vse8_v_i8m8(out + i, __riscv_vle8_v_i8m8(x + i, vl), vl);
    }
}

static void add_int32(void *y, const void *x, size_t count)
{
    int32_t *to = y;
    const int32_t *from = x;
    for (size_t vl, i = 0; i < count; i += vl) {
        vl = __riscv_vsetvl_e32m8(count - i);
        vint32m8_t sum = __riscv_vadd_vv_i32m8(__riscv_vle32_v_i32m8(to + i, vl),
                                               __riscv_vle32_v_i32m8(from + i, vl), vl);
        __riscv_vse32_v_i32m8(to + i, sum, vl);
    }
}

const moev_float_ops moev_float_ops_rvv = {
    .name = "float_ops_rvv",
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
