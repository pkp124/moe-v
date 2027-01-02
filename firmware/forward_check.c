/* Runs the small random model on all harts, with the built-in schedule or those in
 * MOEV_POLICIES. The scores must have the checksum in
 * small_text.c, which test_forward also checks. */
#include "baremetal.h"
#include "moev_platform.h"
#include "plain_moe.h"
#include "small_text.h"

#include <stdbool.h>

#ifdef MOEV_POLICIES
MOEV_DECLARE_POLICIES
static const moev_schedule *const schedules[] = {MOEV_POLICIES};
#else
static const moev_schedule *const schedules[] = {&moev_default_schedule};
#endif
enum { NUM_SCHEDULES = sizeof schedules / sizeof schedules[0] };

static moev_model model;
static moev_model_pass pass;
static moev_attention_cache cache;
static moev_worker workers[MOEV_NUM_HARTS];
static small_result result;
static bool wrong;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t layers[16 << 10] MOEV_NOINIT;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t keys_and_values[64 << 10] MOEV_NOINIT;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[256 << 10] MOEV_NOINIT;

static void wait_for_all(void *context)
{
    (void) context;
    hart_barrier();
}

static bool prepare(void)
{
    size_t bytes = (size_t) (small_model_end - small_model_file);
    size_t needed = moev_model_memory_bytes(small_model_file, bytes);
    if (needed == 0 || needed > sizeof layers ||
        moev_model_load(small_model_file, bytes, layers, &model) != MOEV_OK) {
        print_text("the model does not load\n");
        return false;
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
    }
    cache = (moev_attention_cache){.memory = (float *) (void *) keys_and_values,
                                   .capacity = SMALL_TOKENS};
    pass = (moev_model_pass){
        .model = &model,
        .cache = &cache,
        .workers = workers,
        .num_workers = MOEV_NUM_HARTS,
        .barrier = wait_for_all,
        .workspace = workspace,
    };
    if (moev_model_cache_bytes(&model, SMALL_TOKENS) > sizeof keys_and_values ||
        moev_model_workspace_bytes(&model, SMALL_PROMPT, SMALL_TOKENS, MOEV_NUM_HARTS) >
            sizeof workspace) {
        print_text("the memory is too small\n");
        return false;
    }
    return true;
}

int hart_main(uint32_t hart)
{
    static bool ready;
    if (hart == 0) {
        ready = prepare();
    }
    hart_barrier();
    if (!ready) {
        return 1;
    }
    for (uint32_t i = 0; i < NUM_SCHEDULES; i++) {
        if (hart == 0) {
            cache.length = 0;
            pass.moe_schedule = schedules[i];
            pass.matrix_schedule = schedules[i];
            result = (small_result){0};
        }
        hart_barrier();
        moev_status status = small_text_run(&pass, SMALL_PROMPT, hart, &result);
        hart_barrier();
        if (status != MOEV_OK) {
            return 1;
        }
        if (hart == 0) {
            bool same = plain_checksum(&result, sizeof result) == small_checksum;
            print_text(same ? "same bits as other targets\n" : "OTHER BITS than other targets\n");
            wrong |= !same;
        }
    }
    return hart == 0 && wrong;
}
