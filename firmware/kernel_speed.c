/* Times the kernel that each hart uses, with the weights in each memory level.
 * Harts take turns, so each one is timed alone. */
#include "baremetal.h"
#include "moev/kernel.h"
#include "moev/panels.h"
#include "moev_platform.h"

#include <stddef.h>

/* Each panel is 16 kB of weights. The last level is read from more memory than
 * any cache holds. */
enum { DEPTH = 256, MAX_TOKENS = 8, PANEL_BYTES = DEPTH * MOEV_PANEL_COLS };
enum { WEIGHT_BYTES = 3 << 20 };

static int8_t weights[WEIGHT_BYTES] MOEV_NOINIT;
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
    if (bytes < WEIGHT_BYTES) {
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
            time_level(kernel, moev_levels[l].name, WEIGHT_BYTES, MAX_TOKENS, fetch);
            time_level(kernel, moev_levels[l].name, WEIGHT_BYTES, 1, fetch);
        }
    }
}

int hart_main(uint32_t hart)
{
    if (hart == 0) {
        /* The values do not matter for timing. */
        for (size_t i = 0; i < sizeof weights / 8; i++) {
            ((uint64_t *) (void *) weights)[i] = i * 0x0101;
        }
        for (size_t i = 0; i < sizeof inputs; i++) {
            inputs[i] = (int8_t) (i & 0x7f);
        }
    }
    hart_barrier();

    while (turn != hart) {
    }
    time_kernel(hart);
    turn++;
    return 0;
}
