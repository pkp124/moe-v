/* Runs attention on all harts, for several tokens at once and then one by one.
 * The results must have the checksum in attention_fixture.c, which test_attention
 * compares with a plain version. */
#include "attention_fixture.h"
#include "baremetal.h"
#include "moev_platform.h"
#include "plain_moe.h"

#include <stdbool.h>
#include <stddef.h>

enum { FIRST = 13 }; /* tokens at once */

static float y[ATTENTION_VALUES];
static moev_worker workers[MOEV_NUM_HARTS];
static moev_attention_cache cache;
static moev_attention_pass pass;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t cache_memory[64 << 10] MOEV_NOINIT;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[128 << 10] MOEV_NOINIT;

static void wait_for_all(void *context)
{
    (void) context;
    hart_barrier();
}

static bool prepare(void)
{
    const moev_attention *layer = attention_layer();
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
    }
    cache = (moev_attention_cache){.memory = (float *) (void *) cache_memory,
                                   .capacity = ATTENTION_TOKENS};
    pass = (moev_attention_pass){
        .layer = layer,
        .cache = &cache,
        .schedule = &moev_default_schedule,
        .workers = workers,
        .num_workers = MOEV_NUM_HARTS,
        .barrier = wait_for_all,
        .workspace = workspace,
    };
    return moev_attention_cache_bytes(layer, ATTENTION_TOKENS) <= sizeof cache_memory &&
           moev_attention_workspace_bytes(layer, FIRST, ATTENTION_TOKENS, MOEV_NUM_HARTS) <=
               sizeof workspace;
}

int hart_main(uint32_t hart)
{
    static bool fits;
    if (hart == 0) {
        fits = prepare();
    }
    hart_barrier();
    if (!fits) {
        print_text("the memory is too small\n");
        return 1;
    }
    for (uint32_t t = 0; t < ATTENTION_TOKENS; t += t == 0 ? FIRST : 1) {
        if (hart == 0) {
            pass.x = attention_x + t * ATTENTION_WIDTH;
            pass.y = y + t * ATTENTION_WIDTH;
            pass.tokens = t == 0 ? FIRST : 1;
        }
        hart_barrier();
        if (moev_attention_forward(&pass, hart) != MOEV_OK) {
            print_text("attention failed\n");
            return 1;
        }
    }
    if (hart != 0) {
        return 0;
    }
    bool same = plain_checksum(y, sizeof y) == attention_checksum;
    print_text(same ? "same bits as other targets\n" : "OTHER BITS than other targets\n");
    return !same;
}
