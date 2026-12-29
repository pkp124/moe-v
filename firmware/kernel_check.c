/* Checks every kernel on every hart against a plain matrix multiply. All harts
 * read the same copy of the packed weights. */
#include "baremetal.h"
#include "moev/matmul.h"
#include "moev_platform.h"

#include <stddef.h>

/* One full panel, one partial panel, and an odd depth. */
enum { COLS = 101, DEPTH = 33, TOKENS = 15, PANELS = 2 };

static int8_t weights[COLS * DEPTH];
static int8_t packed[PANELS * MOEV_PANEL_COLS * DEPTH];
static int8_t inputs[TOKENS * DEPTH];
static int32_t expected[TOKENS * COLS];
static int32_t results[TOKENS * COLS];

static moev_panels_i8 panels;
static _Atomic uint32_t turn;

static uint32_t next_random(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

static int prepare(void)
{
    uint32_t seed = 1;
    for (size_t i = 0; i < sizeof weights; i++) {
        weights[i] = (int8_t) ((int) (next_random(&seed) % 255) - 127);
    }
    for (size_t i = 0; i < sizeof inputs; i++) {
        inputs[i] = (int8_t) (next_random(&seed) & 0xff);
    }
    if (moev_panels_i8_pack(weights, COLS, DEPTH, packed, &panels) != MOEV_OK) {
        return 1;
    }

    for (size_t t = 0; t < TOKENS; t++) {
        for (size_t c = 0; c < COLS; c++) {
            int32_t sum = 0;
            for (size_t k = 0; k < DEPTH; k++) {
                sum += inputs[t * DEPTH + k] * weights[c * DEPTH + k];
            }
            expected[t * COLS + c] = sum;
        }
    }
    return 0;
}

static int check(const moev_kernel_i8 *kernel)
{
    for (size_t i = 0; i < TOKENS * COLS; i++) {
        results[i] = 0;
    }
    moev_matmul_i8(kernel, &panels, 0, PANELS, inputs, DEPTH, TOKENS, results, COLS);

    uint64_t wrong = 0;
    for (size_t i = 0; i < TOKENS * COLS; i++) {
        wrong += results[i] != expected[i];
    }
    print_text(kernel->name);
    print_text(wrong ? ": WRONG values: " : ": exact, wrong values: ");
    print_number(wrong);
    print_text("\n");
    return wrong != 0;
}

static int run(uint32_t hart)
{
    uint32_t class = moev_cores[hart].processor;
    int failed = 0;

    print_text("hart ");
    print_number(hart);
    print_text(" (");
    print_text(moev_classes[class].name);
    print_text(", VLEN ");
    print_number(moev_classes[class].vlen_bits);
    print_text(")\n");

    size_t count;
    const moev_kernel_i8 *kernels = moev_kernels_i8(&count);
    for (size_t i = 0; i < count && kernels[i].min_vlen <= moev_classes[class].vlen_bits; i++) {
        failed |= check(&kernels[i]);
    }
    return failed;
}

int hart_main(uint32_t hart)
{
    int failed = hart == 0 ? prepare() : 0;
    hart_barrier();

    while (turn != hart) {
    }
    failed |= run(hart);
    turn++;
    return failed;
}
