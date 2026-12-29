/* Measures how fast all harts together can bring weights in from DRAM. Every
 * hart reads 256 kB of its own, which nothing has read before. */
#include "baremetal.h"
#include "moev_platform.h"

#include <stddef.h>

enum { BYTES = 256 << 10, CASES = 3 };
static int8_t data[CASES][MOEV_NUM_HARTS][BYTES] MOEV_NOINIT;
static uint64_t start;

static void read_part(const int8_t *part, size_t bytes, int prefetch)
{
    if (prefetch) {
        moev_fetch_to_cache(part, bytes);
        return;
    }
    for (size_t i = 0; i < bytes; i += 64) {
        (void) *(const volatile int8_t *) (part + i);
    }
}

int hart_main(uint32_t hart)
{
    static const char *const names[CASES] = {
        "prefetch, all harts at the same offset",
        "prefetch, harts at different offsets",
        "loads, harts at different offsets",
    };
    for (uint32_t i = 0; i < CASES; i++) {
        /* Spread the offsets evenly but not in steps of a power of two. */
        size_t first = i == 0 ? 0 : (hart * 2654435761u >> 14) % BYTES / 64 * 64;
        hart_barrier();
        if (hart == 0) {
            start = read_cycles();
        }
        hart_barrier();
        read_part(data[i][hart] + first, BYTES - first, i < 2);
        read_part(data[i][hart], first, i < 2);
        hart_barrier();
        if (hart == 0) {
            uint64_t cycles = read_cycles() - start;
            print_text("DRAM harts ");
            print_number(MOEV_NUM_HARTS);
            print_text(", ");
            print_text(names[i]);
            print_text(": bytes per 100 cycles ");
            print_number((uint64_t) BYTES * MOEV_NUM_HARTS * 100 / cycles);
            print_text("\n");
        }
    }
    return 0;
}
