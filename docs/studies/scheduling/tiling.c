#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
/* One 1024 x 2048 matrix, 48 tokens: tasks are slices of tokens or panels of weights. */
#include "baremetal.h"
#include "moev/kernel.h"
#include "moev/panels.h"
#include "moev_platform.h"

#include <stdatomic.h>
#include <stddef.h>
enum { DEPTH = 2048, PANELS = 16, TOKENS = 48, SLICE = 8, PB = DEPTH * MOEV_PANEL_COLS };
static int8_t weights[2 * PANELS * PB] MOEV_NOINIT;
static int8_t x[TOKENS * DEPTH] MOEV_NOINIT;
static int32_t y[TOKENS * PANELS * MOEV_PANEL_COLS] MOEV_NOINIT;
static _Atomic uint32_t next, taken[MOEV_NUM_HARTS];
int hart_main(uint32_t h)
{
    const moev_kernel_i8 *k =
        moev_kernel_i8_for_vlen(moev_classes[moev_cores[h].processor].vlen_bits);
    if (!h) {
        for (size_t i = 0; i < sizeof weights / 8; i++)
            ((uint64_t *) (void *) weights)[i] = i * 0x0101;
        for (size_t i = 0; i < sizeof x / 8; i++)
            ((uint64_t *) (void *) x)[i] = i * 0x0301;
    }
    size_t rs = PANELS * MOEV_PANEL_COLS;
    for (int mode = 0; mode < 2; mode++) {
        const int8_t *w = weights + (size_t) mode * PANELS * PB; /* the other matrix is cold */
        if (!h) {
            next = 0;
            for (int i = 0; i < MOEV_NUM_HARTS; i++)
                taken[i] = 0;
        }
        if (!h) {
            volatile const int8_t *o = weights + (size_t) !mode * PANELS * PB;
            for (size_t i = 0; i < PANELS * (size_t) PB; i += 64)
                (void) o[i];
        }
        hart_barrier();
        uint64_t c = read_cycles();
        for (uint32_t i; (i = next++) < (mode ? PANELS : TOKENS / SLICE);) {
            taken[h]++;
            if (mode)
                k->fn(w + (size_t) i * PB, MOEV_PANEL_COLS, DEPTH, x, DEPTH, TOKENS,
                      y + i * MOEV_PANEL_COLS, rs, MOEV_FETCH_EVERY_PASS);
            else
                for (size_t p = 0; p < PANELS; p++)
                    k->fn(w + p * PB, MOEV_PANEL_COLS, DEPTH, x + i * SLICE * DEPTH, DEPTH, SLICE,
                          y + i * SLICE * rs + p * MOEV_PANEL_COLS, rs, MOEV_FETCH_EVERY_PASS);
        }
        hart_barrier();
        c = read_cycles() - c;
        if (!h) {
            print_text(mode ? "TILING panels: cycles " : "TILING tokens: cycles ");
            print_number(c);
            for (int i = 0; i < MOEV_NUM_HARTS; i++) {
                print_text(i ? " / " : ", tasks ");
                print_number(taken[i]);
            }
            print_text("\n");
        }
        hart_barrier();
    }
    return 0;
}
