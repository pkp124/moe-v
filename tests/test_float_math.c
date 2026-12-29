/* Compares the layer's own float functions with the C library in double. */
#include "float_math.h"
#include "test_support.h"

#include <math.h>

/* Distance in units in the last place of the exact result. */
static double ulps(float got, double exact)
{
    int exponent;
    frexp(exact, &exponent);
    return fabs((double) got - exact) / ldexp(1.0, exponent - FLT_MANT_DIG);
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    double worst_exp = 0.0;
    double worst_silu = 0.0;
    for (int i = -87 * 4096; i <= 88 * 4096; i++) {
        float x = (float) i / 4096.0f;
        worst_exp = fmax(worst_exp, ulps(moev_expf(x), exp((double) x)));
        if (i != 0) {
            double silu = (double) x / (1.0 + exp(-(double) x));
            worst_silu = fmax(worst_silu, ulps(moev_silu(x), silu));
        }
    }
    printf("largest error in units in the last place: exp %.2f, silu %.2f\n", worst_exp,
           worst_silu);
    CHECK(worst_exp <= 2.0, "exp is off by %.2f", worst_exp);
    CHECK(worst_silu <= 4.0, "silu is off by %.2f", worst_silu);

    CHECK(moev_expf(0.0f) == 1.0f, "exp(0)");
    CHECK(moev_silu(0.0f) == 0.0f, "silu(0)");
    CHECK(moev_expf(-1e30f) == moev_expf(-87.0f), "very small inputs");
    CHECK(moev_expf(1e30f) == moev_expf(88.0f), "very large inputs");
    CHECK(moev_silu(1e30f) == 1e30f, "silu of a very large input");
    CHECK(moev_silu(-89.0f) == 0.0f && moev_silu(-1e30f) == 0.0f, "silu of a very small input");
    CHECK(isnan(moev_silu(-INFINITY)) && isnan(moev_silu(NAN)), "silu of what is not a number");

    CHECK(moev_round(2.5f) == 3 && moev_round(-2.5f) == -3, "halves");
    CHECK(moev_round(2.4f) == 2 && moev_round(-2.6f) == -3, "nearest");
    return EXIT_SUCCESS;
}
