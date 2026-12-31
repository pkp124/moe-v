/* Times the kernel that each hart uses, with the weights in each memory level,
 * and the float functions, next to the scalar ones, with data in L1.
 * Harts take turns, so each one is timed alone. */
#include "baremetal.h"
#include "kernels/float_ops.h"
#include "moev/kernel.h"
#include "moev/panels.h"
#include "moev_platform.h"

#include <stddef.h>

/* Each panel is 16 kB of weights. */
enum { DEPTH = 256, MAX_TOKENS = 8, PANEL_BYTES = DEPTH * MOEV_PANEL_COLS };
enum { MAX_WEIGHT_BYTES = 48 << 20 };

static int8_t weights[MAX_WEIGHT_BYTES] MOEV_NOINIT;
static size_t weight_bytes; /* more than any cache holds */
static int8_t inputs[MAX_TOKENS * DEPTH] MOEV_NOINIT;
static int32_t results[MAX_TOKENS * MOEV_PANEL_COLS] MOEV_NOINIT;

static _Atomic uint32_t turn;

static uint64_t run_panels(const moev_kernel_i8 *kernel, size_t count, size_t tokens,
                           enum moev_fetch fetch)
{
    uint64_t start = read_cycles();
    for (size_t p = 0; p < count; p++) {
        kernel->fn(weights + p * PANEL_BYTES, MOEV_PANEL_COLS, DEPTH, inputs, DEPTH, tokens,
                   results, MOEV_PANEL_COLS, fetch);
    }
    return read_cycles() - start;
}

static void time_level(const moev_kernel_i8 *kernel, const char *level, size_t bytes, size_t tokens,
                       enum moev_fetch fetch)
{
    size_t count = bytes / PANEL_BYTES;
    if (bytes < weight_bytes) {
        run_panels(kernel, count, tokens, fetch); /* bring the weights into the cache */
    }
    uint64_t cycles = run_panels(kernel, count, tokens, fetch);
    uint64_t hundredths = (uint64_t) count * PANEL_BYTES * tokens * 100 / cycles;

    print_text("  weights in ");
    print_text(level);
    print_text(", tokens ");
    print_number(tokens);
    print_text(": MAC/cycle ");
    print_number(hundredths / 100);
    print_text(hundredths % 100 < 10 ? ".0" : ".");
    print_number(hundredths % 100);
    print_text("\n");
}

static void time_kernel(uint32_t hart)
{
    const moev_core_class *class = &moev_classes[moev_cores[hart].processor];
    const moev_kernel_i8 *kernel = moev_kernel_i8_for_vlen(class->vlen_bits);

    print_text(kernel->name);
    print_text(" on ");
    print_text(class->name);
    print_text(", VLEN ");
    print_number(class->vlen_bits);
    print_text("\n");
    enum moev_fetch fetch = MOEV_FETCH_NONE;
    for (size_t l = 0; l < MOEV_NUM_LEVELS; l++) {
        size_t size = moev_levels[l].size[moev_cores[hart].processor];
        if (moev_levels[l].kind == MOEV_MEM_CACHE && size) {
            /* Half of a cache, so that the inputs and results fit as well. */
            time_level(kernel, moev_levels[l].name, size / 2, MAX_TOKENS, fetch);
            time_level(kernel, moev_levels[l].name, size / 2, 1, fetch);
            fetch = MOEV_FETCH_FIRST_PASS; /* from the second cache on */
        } else if (moev_levels[l].kind == MOEV_MEM_DRAM) {
            time_level(kernel, moev_levels[l].name, weight_bytes, MAX_TOKENS, fetch);
            time_level(kernel, moev_levels[l].name, weight_bytes, 1, fetch);
        }
    }
}

enum { VALUES = 1024, EXPERTS = 64, INPUTS = 32, REPEATS = 5 };

static float x[VALUES];
static float y[VALUES];
static float router[EXPERTS * INPUTS];

static void print_cycles(const char *what, uint64_t cycles, size_t values)
{
    uint64_t hundredths = cycles * 100 / values;
    print_text("  ");
    print_text(what);
    print_text(": cycles per value ");
    print_number(hundredths / 100);
    print_text(hundredths % 100 < 10 ? ".0" : ".");
    print_number(hundredths % 100);
    print_text("\n");
}

/* Repeats a call and keeps the last time, when code and data are in L1. */
#define MOEV_TIME(what, values, call)                                                              \
    do {                                                                                           \
        uint64_t cycles = 0;                                                                       \
        for (int i = 0; i < REPEATS; i++) {                                                        \
            uint64_t start = read_cycles();                                                        \
            call;                                                                                  \
            cycles = read_cycles() - start;                                                        \
        }                                                                                          \
        print_cycles(what, cycles, values);                                                        \
    } while (0)

static void time_float_ops(const moev_float_ops *ops)
{
    float scale;
    print_text(ops->name);
    print_text("\n");
    for (size_t i = 0; i < VALUES; i++) {
        x[i] = (float) i * 0.01f - 5.0f;
        y[i] = 1.0f;
    }
    for (size_t i = 0; i < EXPERTS * INPUTS; i++) {
        router[i] = (float) (i % 7) * 0.1f;
    }
    /* One panel at a time, as in the layer. */
    MOEV_TIME("scale", MOEV_PANEL_COLS, ops->scale(results, x, 0.5f, MOEV_PANEL_COLS, y));
    MOEV_TIME("silu", MOEV_PANEL_COLS, ops->silu(y, MOEV_PANEL_COLS));
    MOEV_TIME("normalize", VALUES, ops->normalize(x, x, 1e-5f, VALUES, y));
    MOEV_TIME("quantize", VALUES, ops->quantize(x, VALUES, inputs, &scale));
    MOEV_TIME("multiply", VALUES, ops->multiply(y, x, VALUES));
    MOEV_TIME("add_scaled", VALUES, ops->add_scaled(y, x, 0.5f, VALUES));
    MOEV_TIME("sum_rows", EXPERTS * INPUTS,
              ops->sum_rows(router, EXPERTS, EXPERTS, INPUTS, x, 1.0f, y));
    MOEV_TIME("rotate", VALUES, ops->rotate(y, x, x, VALUES / 2));
    MOEV_TIME("softmax", EXPERTS, ops->softmax(y, EXPERTS));
    MOEV_TIME("copy", 256, ops->copy(weights, inputs, 256));
}

/* One and a half times the largest cache. */
static size_t bytes_for_dram(void)
{
    size_t largest = 2 * PANEL_BYTES;
    for (size_t l = 0; l < MOEV_NUM_LEVELS; l++) {
        for (size_t c = 0; moev_levels[l].kind == MOEV_MEM_CACHE && c < MOEV_NUM_CLASSES; c++) {
            size_t size = moev_levels[l].size[c];
            largest = size > largest ? size : largest;
        }
    }
    return largest / 2 * 3;
}

int hart_main(uint32_t hart)
{
    if (hart == 0) {
        weight_bytes = bytes_for_dram();
        /* The values do not matter for timing. */
        for (size_t i = 0; i < weight_bytes / 8 && weight_bytes <= MAX_WEIGHT_BYTES; i++) {
            ((uint64_t *) (void *) weights)[i] = i * 0x0101;
        }
        for (size_t i = 0; i < sizeof inputs; i++) {
            inputs[i] = (int8_t) (i & 0x7f);
        }
    }
    hart_barrier();
    if (weight_bytes > MAX_WEIGHT_BYTES) {
        return 1; /* the caches are too large for this program */
    }

    while (turn != hart) {
    }
    time_kernel(hart);
    time_float_ops(moev_float_ops_for_vlen(moev_hart_vlen()));
    if (hart == 0) {
        time_float_ops(&moev_float_ops_scalar);
    }
    turn++;
    return 0;
}
