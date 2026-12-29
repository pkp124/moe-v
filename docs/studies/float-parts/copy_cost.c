/* Times one panel of 128 kB from DRAM with 32 tokens, in blocks of 16 kB, as the
 * layer does it. The inputs of 8 tokens are read in place, or copied next to
 * each other first. Results are not checked. */
#include "baremetal.h"
#include "kernels/float_ops.h"
#include "moev/kernel.h"
#include "moev/panels.h"

#include <stddef.h>

enum { DEPTH = 2048, BLOCK = 256, TOKENS = 32, BATCH = 8, CASES = 3 };

static int8_t weights[CASES][DEPTH * MOEV_PANEL_COLS] MOEV_NOINIT; /* fresh for every case */
static int8_t inputs[TOKENS][DEPTH] MOEV_NOINIT;
static int8_t gathered[BATCH * BLOCK] MOEV_NOINIT;
static int32_t sums[TOKENS * MOEV_PANEL_COLS] MOEV_NOINIT;

/* Reads the inputs in place if `ops` is NULL. */
static void time_case(const char *name, const int8_t *panel, const moev_float_ops *ops)
{
    const moev_kernel_i8 *kernel = moev_kernel_i8_for_vlen(moev_hart_vlen());
    uint64_t start = read_cycles();
    for (size_t first = 0; first < DEPTH; first += BLOCK) {
        for (size_t t = 0; t < TOKENS; t += BATCH) {
            for (size_t i = 0; ops && i < BATCH; i++) {
                ops->copy(gathered + i * BLOCK, inputs[t + i] + first, BLOCK);
            }
            kernel->fn(panel + first * MOEV_PANEL_COLS, MOEV_PANEL_COLS, BLOCK,
                       ops ? gathered : inputs[t] + first, ops ? BLOCK : DEPTH, BATCH,
                       sums + t * MOEV_PANEL_COLS, MOEV_PANEL_COLS,
                       t == 0 ? MOEV_FETCH_FIRST_PASS : MOEV_FETCH_NONE);
        }
    }
    uint64_t cycles = read_cycles() - start;
    print_text(name);
    print_text(": cycles ");
    print_number(cycles);
    print_text("\n");
}

int hart_main(uint32_t hart)
{
    if (hart != 0) {
        return 0;
    }
    for (size_t i = 0; i < sizeof inputs; i += 64) {
        (void) *(volatile int8_t *) &inputs[0][i];
    }
    time_case("in place", weights[0], NULL);
    time_case("scalar copy", weights[1], &moev_float_ops_scalar);
    time_case("vector copy", weights[2], &moev_float_ops_rvv);
    return 0;
}
