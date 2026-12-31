/* Single-precision functions that give the same bits on every target. They use
 * only basic operations and square roots in a fixed order, and nothing from the C library. */
#ifndef MOEV_FLOAT_MATH_H
#define MOEV_FLOAT_MATH_H

#include <float.h>
#include <stdint.h>

#if FLT_EVAL_METHOD != 0
#error "float arithmetic must be done in single precision"
#endif

/* IEEE 754 defines the result exactly. Needs -fno-math-errno, so that it never
 * calls the C library. */
static inline float moev_sqrtf(float x)
{
    return __builtin_sqrtf(x);
}

/* Adds a half and cuts off the fraction, away from zero. This is the nearest
 * integer, except for the last value below a half, which gives 1. |x| must be
 * below 2^31. */
static inline int32_t moev_round(float x)
{
    return (int32_t) (x + (x >= 0.0f ? 0.5f : -0.5f));
}

/* e^x. Inputs are limited to [-87, 88], where the result is a normal number.
 * Anything that is not a number counts as -87. */
static inline float moev_expf(float x)
{
    x = x > -87.0f ? x : -87.0f;
    x = x < 88.0f ? x : 88.0f;

    /* x = n * ln2 + r with |r| <= ln2 / 2. ln2 is split in two, and n * the
     * first part is exact. */
    int32_t n = moev_round(x * 1.44269504f);
    float r = x - (float) n * 0.693359375f;
    r = r - (float) n * -2.12194440e-4f;

    /* Taylor series of e^r up to r^7. */
    float p = 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;

    /* Multiply by 2^n. n is at most 127, so the exponent stays in range. */
    union {
        uint32_t bits;
        float value;
    } scale = {.bits = (uint32_t) (n + 127) << 23};
    return p * scale.value;
}

static inline float moev_silu(float x)
{
    if (x < -88.0f) {
        return x * 0.0f; /* moev_expf stops at 88. Keeps -infinity visible as not a number. */
    }
    return x / (1.0f + moev_expf(-x));
}

#endif
