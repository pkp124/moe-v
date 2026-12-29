/* Times the router's sums for one token with both layouts of its weights, first
 * from DRAM and then again. Needs -march=rv64gcv. Results are not checked. */
#include "baremetal.h"
#include "prefetch.h"

#include <riscv_vector.h>
#include <stddef.h>

enum { EXPERTS = 64, WIDTH = 2048, WEIGHTS = EXPERTS * WIDTH, CASES = 5 };

static float weights[CASES][WEIGHTS] MOEV_NOINIT; /* fresh ones for every case */
static float x[WIDTH];
static float sums[EXPERTS];

/* stride: from one expert to the next. step: from one input to the next. */
static void route(const float *router, size_t stride, size_t step, size_t rows_ahead)
{
    for (size_t vl, first = 0; first < EXPERTS; first += vl) {
        vl = __riscv_vsetvl_e32m8(EXPERTS - first);
        vfloat32m8_t sum = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        for (size_t i = 0; i < WIDTH; i++) {
            const float *row = router + i * step + first * stride;
            for (size_t c = 0; rows_ahead > 0 && c < vl; c += 16) {
                moev_prefetch((uintptr_t) (row + rows_ahead * step + c));
            }
            vfloat32m8_t w = stride == 1
                                 ? __riscv_vle32_v_f32m8(row, vl)
                                 : __riscv_vlse32_v_f32m8(row, (ptrdiff_t) (stride * 4), vl);
            sum = __riscv_vfadd_vv_f32m8(sum, __riscv_vfmul_vf_f32m8(w, x[i], vl), vl);
        }
        __riscv_vse32_v_f32m8(sums + first, sum, vl);
    }
}

static void time_case(const char *name, const float *router, size_t stride, size_t step,
                      size_t rows_ahead)
{
    print_text(name);
    for (int run = 0; run < 2; run++) {
        uint64_t start = read_cycles();
        route(router, stride, step, rows_ahead);
        uint64_t cycles = read_cycles() - start;
        print_text(run == 0 ? ": cycles per 100 weights " : ", then ");
        print_number(cycles * 100 / WEIGHTS);
    }
    print_text("\n");
}

int hart_main(uint32_t hart)
{
    if (hart != 0) {
        return 0;
    }
    time_case("[expert][input]", weights[0], WIDTH, 1, 0);
    time_case("[input][expert]", weights[1], 1, EXPERTS, 0);
    time_case("[input][expert], 2 rows ahead", weights[2], 1, EXPERTS, 2);
    time_case("[input][expert], 4 rows ahead", weights[3], 1, EXPERTS, 4);
    time_case("[input][expert], 16 rows ahead", weights[4], 1, EXPERTS, 16);
    return 0;
}
