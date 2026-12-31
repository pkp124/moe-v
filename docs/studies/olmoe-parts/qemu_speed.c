/* How fast QEMU runs the operations that OLMoE needs. See README.md. */
#include "kernels/float_ops.h"
#include "moev/kernel.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
#define RATE(name, work, stmt)                                                                     \
    do {                                                                                           \
        double a = now(), b;                                                                       \
        long n = 0;                                                                                \
        do {                                                                                       \
            stmt;                                                                                  \
            n++;                                                                                   \
            b = now();                                                                             \
        } while (b - a < 1.0);                                                                     \
        printf("%-34s %8.1f M/s\n", name, (double) n *(work) / (b - a) * 1e-6);                    \
    } while (0)
int main(void)
{
    unsigned v = moev_hart_vlen();
    printf("VLEN %u\n", v);
    enum { D = 2048, P = 32 };
    int8_t *w = aligned_alloc(64, 64 * D * P), *x = aligned_alloc(64, 8 * D);
    int32_t *o = calloc(8 * 64, 4);
    for (int i = 0; i < 64 * D * P; i++)
        w[i] = (int8_t) (i % 251 - 125);
    for (int i = 0; i < 8 * D; i++)
        x[i] = (int8_t) (i * 7);
    const moev_kernel_i8 *k = moev_kernel_i8_for_vlen(v);
    for (int t = 1; t <= 8; t *= 8) {
        char s[40];
        sprintf(s, "int8 multiply-add, %d token(s)", t);
        RATE(s, 64.0 * D * P * t,
             for (int p = 0; p < P; p++)
                 k->fn(w + 64 * D * p, 64, D, x, D, t, o, 64, MOEV_FETCH_NONE));
    }
    const moev_float_ops *ops[2] = {moev_float_ops_for_vlen(v), &moev_float_ops_scalar};
    float *f = calloc(256 * D, 4), *g = calloc(D, 4), *h = calloc(4096, 4);
    for (int i = 0; i < 256 * D; i++)
        f[i] = (float) (i % 97) * .01f - .5f;
    for (int i = 0; i < D; i++)
        g[i] = (float) (i % 89) * .01f - .4f;
    for (int j = 0; j < 2; j++) {
        printf("%s\n", ops[j]->name);
        RATE(" sums over 256 columns", 256.0 * 128, ops[j]->sum_rows(f, 256, 256, 128, g, 1.0f, h));
        RATE(" add_scaled 128", 128.0 * 256,
             for (int t = 0; t < 256; t++) ops[j]->add_scaled(h, f + 128 * t, .3f, 128));
        RATE(" softmax 256", 256, ops[j]->softmax(h, 256));
    }
    volatile float sink;
    RATE("scalar sum of squares", (double) D, float s = 0;
         for (int i = 0; i < D; i++) s += g[i] * g[i]; sink = s);
}
