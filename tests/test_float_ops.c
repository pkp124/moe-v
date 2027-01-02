/* Compares the float functions that this hart uses with the scalar ones. They
 * must give the same bits and write nothing past the end. Where the result can't
 * be used because a value was not finite, only the return value has to match. */
#include "kernels/float_ops.h"
#include "normalize_fixture.h"
#include "test_support.h"

#include <float.h>
#include <math.h>
#include <string.h>

enum { MAX = 300, EXTRA = 8, ROWS = 37 };

static const moev_float_ops *scalar = &moev_float_ops_scalar;
static const moev_float_ops *ops;
static uint32_t seed = 1;

static float from_bits(uint32_t bits)
{
    float x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

static bool same_bits(const void *a, const void *b, size_t bytes)
{
    return memcmp(a, b, bytes) == 0;
}

/* Between -size and size. */
static float random_float(float size)
{
    return size * ((float) (next_random(&seed) >> 8) / 8388608.0f - 1.0f);
}

/* Each kind of data covers another range. Kinds from FIRST_BAD on hold a value
 * that is not finite. */
enum { ORDINARY, ANY_FINITE, TINY, SMALL_ROW, EDGES, FIRST_BAD, KINDS = FIRST_BAD + 3 };

static void fill(float *x, size_t count, int kind)
{
    static const float edges[] = {0.0f,    -0.0f,  0.5f,   -0.5f,  FLT_MAX, -FLT_MAX, FLT_MIN,
                                  1e-45f,  -88.0f, 88.0f,  -87.0f, 87.0f,   -88.01f,  1e-36f,
                                  -1e-36f, 126.5f, 127.0f, -1.0f,  1e30f,   -1e30f,   -100.0f};
    static const float bad[] = {INFINITY, -INFINITY, NAN};
    for (size_t i = 0; i < count; i++) {
        uint32_t bits = next_random(&seed);
        if (kind == ANY_FINITE) {
            /* Any exponent but the last one. */
            x[i] = from_bits((bits >> 23 & 0xff) == 0xff ? bits ^ 0x40000000 : bits);
        } else if (kind == TINY) {
            x[i] = from_bits(bits & 0x807fffff);
        } else if (kind == SMALL_ROW) {
            x[i] = random_float(9e-37f);
        } else if (kind == EDGES) {
            x[i] = edges[bits % (sizeof edges / sizeof edges[0])];
        } else {
            x[i] = random_float(20.0f);
        }
    }
    if (kind >= FIRST_BAD && count > 0) {
        x[next_random(&seed) % count] = bad[kind - FIRST_BAD];
    }
}

/* Two copies of the same data, with room behind it that must not change. */
typedef struct {
    float expected[MAX + EXTRA];
    float got[MAX + EXTRA];
} pair;

static void fill_pair(pair *p, size_t count, int kind)
{
    fill(p->expected, count, kind);
    for (size_t i = count; i < MAX + EXTRA; i++) {
        p->expected[i] = 123.0f;
    }
    memcpy(p->got, p->expected, sizeof p->got);
}

/* `finite` is false if the results are not used, because they may then hold
 * other bits for what is not a number. */
static void check_pair(const pair *p, size_t count, bool finite, const char *what, int kind)
{
    size_t from = finite ? 0 : count;
    for (size_t i = from; i < MAX + EXTRA; i++) {
        CHECK(same_bits(&p->expected[i], &p->got[i], sizeof(float)) ||
                  (i < count && isnan(p->expected[i]) && isnan(p->got[i])),
              "%s of %zu values, kind %d: value %zu is %a, expected %a", what, count, kind, i,
              (double) p->got[i], (double) p->expected[i]);
    }
}

static void test_values(size_t n, int kind)
{
    static pair p;
    static float x[MAX];
    float factor = random_float(2.0f);
    bool finite = kind < FIRST_BAD || n == 0;

    fill_pair(&p, n, kind);
    CHECK(ops->all_finite(p.got, n) == finite, "%zu values, kind %d", n, kind);
    CHECK(scalar->all_finite(p.got, n) == finite, "scalar, %zu values, kind %d", n, kind);

    scalar->silu(p.expected, n);
    ops->silu(p.got, n);
    check_pair(&p, n, true, "silu", kind);

    fill_pair(&p, n, kind);
    fill(x, n, kind);
    scalar->multiply(p.expected, x, n);
    ops->multiply(p.got, x, n);
    check_pair(&p, n, true, "multiply", kind);

    fill_pair(&p, n, kind);
    scalar->add_scaled(p.expected, x, factor, n);
    ops->add_scaled(p.got, x, factor, n);
    check_pair(&p, n, true, "add_scaled", kind);

    fill_pair(&p, n, kind);
    float expected_total = scalar->softmax(p.expected, n);
    float total = ops->softmax(p.got, n);
    check_pair(&p, n, finite, "softmax", kind);
    CHECK(!finite || same_bits(&expected_total, &total, sizeof total), "the total of %zu values",
          n);
}

static void test_normalize(size_t n, int kind)
{
    static pair p;
    static float x[MAX];
    static float weights[MAX];
    const float eps = 1e-5f;
    fill(x, n, kind);
    fill(weights, n, ORDINARY);

    /* The squares of the largest floats overflow. */
    float sum = 0.0f;
    double exact = 0.0;
    for (size_t i = 0; i < n; i++) {
        sum += x[i] * x[i];
        exact += (double) x[i] * x[i];
    }
    bool finite = isfinite(sum);
    CHECK(kind != ORDINARY || finite, "%zu ordinary values", n);
    CHECK(kind < FIRST_BAD || n == 0 || !finite, "%zu values, kind %d", n, kind);

    fill_pair(&p, n, ORDINARY);
    CHECK(scalar->normalize(x, weights, eps, n, p.expected) == finite, "scalar, %zu, kind %d", n,
          kind);
    CHECK(ops->normalize(x, weights, eps, n, p.got) == finite, "%zu values, kind %d", n, kind);
    check_pair(&p, n, finite, "normalize", kind);

    if (finite && n > 0) {
        /* The bits, against the definition. */
        float scale_by = 1.0f / sqrtf(sum / (float) n + eps);
        for (size_t i = 0; i < n; i++) {
            float want = x[i] * scale_by * weights[i];
            CHECK(same_bits(&p.got[i], &want, sizeof want),
                  "normalize, %zu values, kind %d: value %zu is %a, not %a", n, kind, i,
                  (double) p.got[i], (double) want);
        }
        double factor = 1.0 / sqrt(exact / (double) n + (double) eps);
        for (size_t i = 0; i < n; i++) {
            double want = x[i] * factor * weights[i];
            CHECK(fabs(p.got[i] - want) <= 2e-6 * fabs(want) + 1e-43,
                  "normalize, %zu values, kind %d: value %zu is %a, exactly %a", n, kind, i,
                  (double) p.got[i], want);
        }
    }

    /* In place. */
    memcpy(p.got, x, n * sizeof x[0]);
    ops->normalize(p.got, weights, eps, n, p.got);
    check_pair(&p, n, finite, "normalize in place", kind);
}

static void test_quantize(size_t n, int kind)
{
    static float x[MAX];
    int8_t expected[MAX + EXTRA];
    int8_t got[MAX + EXTRA];
    float expected_scale;
    float scale;
    memset(expected, 99, sizeof expected);
    memset(got, 99, sizeof got);
    fill(x, n, kind);
    if (kind == ORDINARY && n > 0) {
        /* The largest value is 127, so halves stay halves. */
        for (size_t i = 0; i < n; i++) {
            x[i] = (float) (next_random(&seed) % 509) / 2.0f - 127.0f;
        }
        x[n / 2] = -127.0f;
    }
    if (kind == SMALL_ROW && n % 2) {
        x[n / 2] = MOEV_SMALLEST_ROW; /* just large enough */
    }
    bool finite = scalar->quantize(x, n, expected, &expected_scale);
    CHECK(finite == (kind < FIRST_BAD || n == 0), "%zu values, kind %d", n, kind);
    CHECK(ops->quantize(x, n, got, &scale) == finite, "%zu values, kind %d", n, kind);
    CHECK(same_bits(expected, got, sizeof got), "quantize, %zu values, kind %d", n, kind);
    CHECK(same_bits(&expected_scale, &scale, sizeof scale), "scale, %zu values, kind %d", n, kind);
}

static void test_scale_and_copy(size_t n)
{
    static pair p;
    static float scales[MAX];
    static int32_t sums[MAX];
    float factor = random_float(1.0f);
    fill_pair(&p, MAX, ORDINARY);
    fill(scales, n, ORDINARY);
    for (size_t i = 0; i < n; i++) {
        sums[i] = (int32_t) next_random(&seed) >> (i % 24);
    }
    scalar->scale(sums, scales, factor, n, p.expected);
    ops->scale(sums, scales, factor, n, p.got);
    check_pair(&p, n, true, "scale", 0);

    int8_t bytes[MAX];
    int8_t copy[MAX + EXTRA];
    for (size_t i = 0; i < MAX; i++) {
        bytes[i] = random_input(&seed);
    }
    memset(copy, 99, sizeof copy);
    ops->copy(copy, bytes, n);
    CHECK(same_bits(copy, bytes, n), "copy of %zu", n);
    for (size_t i = n; i < sizeof copy; i++) {
        CHECK(copy[i] == 99, "copy of %zu wrote at %zu", n, i);
    }

    int32_t total[MAX + 1]; /* kept in the place of floats */
    float place[MAX + 1];
    for (size_t i = 0; i < n; i++) {
        total[i] = (int32_t) bytes[i] * 1000000;
    }
    total[n] = 99;
    memcpy(place, total, sizeof place);
    for (size_t i = 0; i < n; i++) {
        sums[i] /= 2; /* so that no total overflows */
    }
    ops->add_int32(place, sums, n);
    memcpy(total, place, sizeof total);
    CHECK(total[n] == 99, "adding %zu sums wrote too far", n);
    for (size_t i = 0; i < n; i++) {
        CHECK(total[i] == sums[i] + (int32_t) bytes[i] * 1000000, "sum %zu of %zu", i, n);
    }
}

static void test_sum_rows(size_t cols, size_t stride, int kind)
{
    static float table[(MAX + 40) * ROWS];
    float x[ROWS];
    static pair p;
    float factor = kind == ORDINARY ? random_float(2.0f) : 1.0f;
    fill(table, stride * ROWS, kind);
    fill(x, ROWS, kind);
    fill_pair(&p, MAX, ORDINARY);
    scalar->sum_rows(table, stride, cols, ROWS, x, factor, p.expected);
    ops->sum_rows(table, stride, cols, ROWS, x, factor, p.got);
    check_pair(&p, cols, true, "sum_rows", kind);

    /* The order of rows and columns, against the definition. */
    size_t c = cols / 2;
    float sum = 0.0f;
    for (size_t r = 0; r < ROWS; r++) {
        sum += table[r * stride + c] * x[r];
    }
    sum *= factor;
    CHECK(cols == 0 || isnan(sum) || same_bits(&sum, &p.got[c], sizeof sum),
          "column %zu of %zu, %zu apart, kind %d", c, cols, stride, kind);
}

static void test_rotate(size_t half, int kind)
{
    static pair p;
    static float x[MAX];
    static float cosines[MAX];
    static float sines[MAX];
    fill(cosines, half, kind);
    fill(sines, half, ORDINARY);
    fill_pair(&p, 2 * half, kind);
    memcpy(x, p.expected, sizeof x);
    scalar->rotate(p.expected, cosines, sines, half);
    ops->rotate(p.got, cosines, sines, half);
    check_pair(&p, 2 * half, true, "rotate", kind);
    for (size_t i = 0; i < half; i++) {
        float low = x[i] * cosines[i] - x[i + half] * sines[i];
        float high = x[i + half] * cosines[i] + x[i] * sines[i];
        CHECK((isnan(low) || same_bits(&low, &p.got[i], sizeof low)) &&
                  (isnan(high) || same_bits(&high, &p.got[i + half], sizeof high)),
              "pair %zu of %zu, kind %d", i, half, kind);
    }
}

/* Every 4099th float, so that all exponents and both signs are covered. */
static void test_whole_range(void)
{
    static pair p;
    uint32_t bits = 0;
    for (int run = 0; run < 3500; run++) {
        for (size_t i = 0; i < MAX; i++, bits += 4099) {
            p.expected[i] = p.got[i] = from_bits(bits);
        }
        scalar->silu(p.expected, MAX);
        ops->silu(p.got, MAX);
        check_pair(&p, MAX, true, "silu over the whole range", run);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    ops = moev_float_ops_for_vlen(moev_hart_vlen());
    printf("comparing %s with %s\n", ops->name, scalar->name);
    CHECK((ops == scalar) == (moev_hart_vlen() == 0), "%s on a hart with VLEN %u", ops->name,
          moev_hart_vlen());

    for (size_t n = 0; n <= MAX; n += n < 140 ? 1 : 16) {
        for (int kind = 0; kind < KINDS; kind++) {
            test_values(n, kind);
            test_normalize(n, kind);
            test_quantize(n, kind);
        }
        test_scale_and_copy(n);
        for (int kind = 0; kind < FIRST_BAD; kind++) {
            test_sum_rows(n, n, kind);
            test_sum_rows(n, n + 1 + n % 40, kind);
            if (n <= MAX / 2) {
                test_rotate(n, kind);
            }
        }
    }
    test_whole_range();

    static float x[NORMALIZE_WIDTH];
    static float weights[NORMALIZE_WIDTH];
    uint32_t checksum = normalize_checksum(ops, x, weights);
    CHECK(checksum == normalize_expected, "normalize has checksum 0x%08x", checksum);
    return EXIT_SUCCESS;
}
