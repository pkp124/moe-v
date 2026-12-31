/* Times attention with the shape of OLMoE's for one token on all harts, as the
 * first token and with 255 earlier ones. */
#include "baremetal.h"
#include "moev/attention.h"
#include "moev_platform.h"

#include <stddef.h>

enum { WIDTH = 2048, HEADS = 16, HALF = WIDTH / HEADS / 2, POSITIONS = 256 };

/* The weights, keys and values stay zero, because filling them takes long. */
static _Alignas(64) int8_t weights[4][WIDTH * WIDTH] MOEV_NOINIT;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t cache_memory[5 << 20] MOEV_NOINIT;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[1 << 20] MOEV_NOINIT;
static float cosines[POSITIONS * HALF] MOEV_NOINIT;
static float sines[POSITIONS * HALF] MOEV_NOINIT;
static float ones[WIDTH];
static float x[WIDTH];
static float y[WIDTH];
static moev_attention layer;
static moev_attention_cache cache;
static moev_attention_pass pass;
static moev_worker workers[MOEV_NUM_HARTS];

static void wait_for_all(void *context)
{
    (void) context;
    hart_barrier();
}

static moev_linear_i8 matrix(uint32_t i)
{
    return (moev_linear_i8){.weights = {.data = weights[i], .cols = WIDTH, .depth = WIDTH},
                            .scales = ones};
}

static void prepare(void)
{
    for (size_t i = 0; i < WIDTH; i++) {
        ones[i] = 1.0f;
        x[i] = (float) (i * 40503u & 0xff) * 0.01f - 1.28f;
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
    }
    layer = (moev_attention){.width = WIDTH,
                             .heads = HEADS,
                             .q = matrix(0),
                             .k = matrix(1),
                             .v = matrix(2),
                             .o = matrix(3),
                             .q_norm = ones,
                             .k_norm = ones,
                             .eps = 1e-5f,
                             .cosines = cosines,
                             .sines = sines,
                             .positions = POSITIONS};
    cache =
        (moev_attention_cache){.memory = (float *) (void *) cache_memory, .capacity = POSITIONS};
    pass = (moev_attention_pass){.layer = &layer,
                                 .x = x,
                                 .y = y,
                                 .tokens = 1,
                                 .cache = &cache,
                                 .schedule = &moev_default_schedule,
                                 .workers = workers,
                                 .num_workers = MOEV_NUM_HARTS,
                                 .barrier = wait_for_all,
                                 .workspace = workspace};
}

int hart_main(uint32_t hart)
{
    if (hart == 0) {
        prepare();
    }
    hart_barrier();
    if (moev_attention_cache_bytes(&layer, POSITIONS) > sizeof cache_memory ||
        moev_attention_workspace_bytes(&layer, 1, POSITIONS, MOEV_NUM_HARTS) > sizeof workspace) {
        return 1;
    }
    for (int i = 0; i < 2; i++) {
        hart_barrier();
        if (hart == 0) {
            cache.length = i == 0 ? 0 : POSITIONS - 1;
        }
        hart_barrier();
        uint64_t start = read_cycles();
        moev_status status = moev_attention_forward(&pass, hart);
        uint64_t cycles = read_cycles() - start;
        if (status != MOEV_OK) {
            return 1;
        }
        if (hart == 0) {
            print_text(i == 0 ? "first token: cycles " : "token 256: cycles ");
            print_number(cycles);
            print_text("\n");
        }
    }
    return 0;
}
