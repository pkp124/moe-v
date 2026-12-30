/* Times one layer with the shape of OLMoE's for one token on all harts. */
#include "baremetal.h"
#include "moev/moe.h"
#include "moev_platform.h"

#include <stddef.h>

/* 0: all experts share the weights of one, which must be larger than L3.
 * 1: each expert has its own. They stay zero, because filling them takes long. */
#ifndef OWN_WEIGHTS
#define OWN_WEIGHTS 0
#endif
#ifndef START_APART
#define START_APART 10368
#endif

enum { WIDTH = 2048, HIDDEN = 1024, EXPERTS = 64, CHOSEN = 8, BYTES = WIDTH * HIDDEN };

static int8_t weights[OWN_WEIGHTS ? EXPERTS : 1][3][BYTES] MOEV_NOINIT;
static float router[EXPERTS * WIDTH] MOEV_NOINIT;
static float scales[WIDTH];
static float x[WIDTH];
static float y[WIDTH];
static moev_expert experts[EXPERTS];
static const moev_schedule schedule = {.start_apart = START_APART};
static moev_moe layer;
static moev_moe_pass pass;
static moev_worker workers[MOEV_NUM_HARTS];
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[1 << 20] MOEV_NOINIT;

static void wait_for_all(void *context)
{
    (void) context;
    hart_barrier();
}

static moev_linear_i8 matrix(uint32_t expert, uint32_t i, size_t cols, size_t depth)
{
    return (moev_linear_i8){
        .weights = {.data = weights[OWN_WEIGHTS ? expert : 0][i], .cols = cols, .depth = depth},
        .scales = scales};
}

static void prepare(void)
{
    uint64_t seed = 1;
    for (size_t i = 0; !OWN_WEIGHTS && i < sizeof weights / 8; i++) {
        seed = seed * 6364136223846793005u + 1442695040888963407u;
        ((uint64_t *) (void *) weights)[i] = (seed >> 7) & 0x3f3f3f3f3f3f3f3f;
    }
    for (size_t i = 0; i < EXPERTS * WIDTH; i++) {
        router[i] = (float) (i * 2654435761u >> 8 & 0xffff) * 1e-6f;
    }
    for (size_t i = 0; i < WIDTH; i++) {
        scales[i] = 1e-4f;
        x[i] = (float) (i * 40503u & 0xff) * 0.01f - 1.28f;
    }
    for (uint32_t e = 0; e < EXPERTS; e++) {
        experts[e] = (moev_expert){.gate = matrix(e, 0, HIDDEN, WIDTH),
                                   .up = matrix(e, 1, HIDDEN, WIDTH),
                                   .down = matrix(e, 2, WIDTH, HIDDEN)};
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
    }
    layer = (moev_moe){.width = WIDTH,
                       .hidden = HIDDEN,
                       .num_experts = EXPERTS,
                       .experts_per_token = CHOSEN,
                       .router = router,
                       .experts = experts};
    pass = (moev_moe_pass){.layer = &layer,
                           .x = x,
                           .y = y,
                           .tokens = 1,
                           .schedule = &schedule,
                           .workers = workers,
                           .num_workers = MOEV_NUM_HARTS,
                           .barrier = wait_for_all,
                           .workspace = workspace};
}

int hart_main(uint32_t hart)
{
    if (hart == 0) {
        prepare();
        if (moev_moe_workspace_bytes(&layer, 1, MOEV_NUM_HARTS) > sizeof workspace) {
            print_text("the workspace is too small\n");
            return 1;
        }
    }
    hart_barrier();
    uint64_t start = read_cycles();
    moev_status status = moev_moe_forward(&pass, hart);
    uint64_t cycles = read_cycles() - start;
    if (hart == 0) {
        print_text("one token: cycles ");
        print_number(cycles);
        print_text("\n");
    }
    return status != MOEV_OK;
}
