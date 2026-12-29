#include "baremetal.h"
#include "moev_platform.h"

#include <stddef.h>
typedef void fn(const int8_t *, size_t, size_t, const int8_t *, size_t, size_t, int32_t *, size_t);
fn n32, n64, w64, w128, w256;
enum { D = 256, TB = 3 << 20, TK = 8 };
static int8_t W[TB] MOEV_NOINIT, X[TK * D] MOEV_NOINIT;
static int32_t O[TK * 256] MOEV_NOINIT;
static _Atomic uint32_t turn;
static const struct {
    const char *n;
    fn *f;
    unsigned p, v;
} K[] = {{"P32", n32, 32, 256},
         {"P64", n64, 64, 256},
         {"P64", w64, 64, 1024},
         {"P128", w128, 128, 1024},
         {"P256", w256, 256, 1024}};
static uint64_t pass(int i, size_t bytes, size_t tok)
{
    uint64_t c = read_cycles();
    size_t s = K[i].p * D;
    for (size_t p = 0; p < bytes / s; p++)
        K[i].f(W + p * s, K[i].p, D, X, D, tok, O, K[i].p);
    return read_cycles() - c;
}
int hart_main(uint32_t h)
{
    if (!h) {
        for (size_t i = 0; i < TB / 8; i++)
            ((uint64_t *) (void *) W)[i] = i * 257;
        for (size_t i = 0; i < TK * D; i++)
            X[i] = (int8_t) (i & 127);
    }
    hart_barrier();
    while (turn != h) {
    }
    unsigned v = moev_classes[moev_cores[h].processor].vlen_bits;
    for (int i = CASE; i <= CASE; i++)
        if (K[i].v == v)
            for (size_t t = 8; t; t = t == 8 ? 1 : 0)
                for (int l = 0; l < 4; l++) {
                    size_t b = l == 3 ? TB : moev_levels[l].size[moev_cores[h].processor] / 2;
                    if (b < K[i].p * D)
                        b = K[i].p * D;
                    pass(i, b, t);
                    uint64_t c = pass(i, b, t);
                    print_text("LAYOUT vlen ");
                    print_number(v);
                    print_text(" ");
                    print_text(K[i].n);
                    print_text(" tokens ");
                    print_number(t);
                    print_text(" ");
                    print_text(moev_levels[l].name);
                    print_text(" MACx100/cycle ");
                    print_number(b / (K[i].p * D) * (K[i].p * D) * t * 100 / c);
                    print_text("\n");
                }
    turn++;
    return 0;
}
