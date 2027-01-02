/* Runs the synthetic model with threads in place of harts. */
#define _POSIX_C_SOURCE 200809L /* posix_memalign, pthread_barrier_t */
#include "plain_moe.h"
#include "rules_fixture.h"
#include "synthetic_model.h"
#include "test_support.h"

#include <pthread.h>
#include <stdbool.h>
#include <string.h>

enum { MAX_HARTS = 4 };

static pthread_barrier_t barrier;

static void wait_for_all(void *context)
{
    (void) context;
    pthread_barrier_wait(&barrier);
}

typedef struct {
    model_run *run;
    uint32_t hart;
    moev_status status;
} thread_args;

static void *thread_main(void *p)
{
    thread_args *args = p;
    args->status = model_generate(args->run, args->hart);
    return NULL;
}

/* Every layer and every step uses the same workspace. It has exactly the size
 * asked for, so that the address sanitizer sees any overrun. */
static moev_status generate(const moev_schedule *schedule, uint32_t harts, uint32_t prompt_step,
                            model_result *result)
{
    static model_run run;
    pthread_t threads[MAX_HARTS];
    thread_args args[MAX_HARTS];
    moev_worker workers[MAX_HARTS];
    void *workspace;

    for (uint32_t h = 0; h < harts; h++) {
        workers[h] = (moev_worker){.fast_bytes = 1 << 18, .fetch = moev_fetch_to_cache};
    }
    size_t bytes = moev_moe_workspace_bytes(model_layer(0), MODEL_PROMPT, harts);
    CHECK(posix_memalign(&workspace, MOEV_WORKSPACE_ALIGN, bytes) == 0, "out of memory");
    memset(workspace, 0xa5, bytes); /* nothing may rely on zeros */
    memset(result, 0xff, sizeof *result);

    run = (model_run){
        .prompt_step = prompt_step,
        .schedule = schedule,
        .workers = workers,
        .num_workers = harts,
        .barrier = wait_for_all,
        .workspace = workspace,
        .result = result,
    };
    CHECK(pthread_barrier_init(&barrier, NULL, harts) == 0, "barrier");
    for (uint32_t h = 0; h < harts; h++) {
        args[h] = (thread_args){.run = &run, .hart = h};
        CHECK(pthread_create(&threads[h], NULL, thread_main, &args[h]) == 0, "thread %u", h);
    }
    for (uint32_t h = 0; h < harts; h++) {
        CHECK(pthread_join(threads[h], NULL) == 0, "thread %u", h);
        CHECK(args[h].status == args[0].status, "harts disagree about the status");
    }
    pthread_barrier_destroy(&barrier);
    free(workspace);
    return args[0].status;
}

/* Every hart gets the same number of tasks. */
static moev_slice next_equal_split(const moev_run *run, void *state, uint32_t hart)
{
    uint32_t i = ((uint32_t *) state)[hart]++ * run->num_workers + hart;
    if (i < run->num_tasks) {
        return (moev_slice){.task = run->list[i]};
    }
    ((uint32_t *) state)[hart] = 0; /* for the next layer */
    return (moev_slice){0};
}

static void test_same_bits(const model_result *expected)
{
    static const uint32_t prompt_steps[] = {MODEL_PROMPT, 1, 5};
    static model_result result;
    for (uint32_t harts = 1; harts <= MAX_HARTS; harts++) {
        uint32_t positions[MAX_HARTS] = {0};
        uint64_t last_hart[MODEL_EXPERTS] = {~0ull, 1ull << (harts - 1), 1,     ~0ull,
                                             ~0ull, 1ull << (harts - 1), ~0ull, 1};
        rules_fixture f;
        rules_masks(&f, last_hart, MODEL_EXPERTS, false, harts);
        const moev_schedule schedules[] = {
            moev_default_schedule,
            {.order = MOEV_ORDER_LARGEST_FIRST},
            f.schedule,
            {.next_task = next_equal_split, .state = positions},
            {.block_bytes = 2048, .blocks_ahead = 1}, /* 3 blocks for each task */
        };
        for (size_t s = 0; s < sizeof schedules / sizeof schedules[0]; s++) {
            for (size_t p = 0; p < sizeof prompt_steps / sizeof prompt_steps[0]; p++) {
                moev_status status = generate(&schedules[s], harts, prompt_steps[p], &result);
                CHECK(status == MOEV_OK, "schedule %zu on %u harts: status %d", s, harts,
                      (int) status);
                CHECK(memcmp(&result, expected, sizeof result) == 0,
                      "schedule %zu on %u harts, %u prompt tokens at once: other bits", s, harts,
                      prompt_steps[p]);
            }
        }
    }
}

/* The model is only a good test if its parts all matter. */
static void test_model_is_varied(const model_result *r)
{
    bool chosen[MODEL_WORDS] = {false};
    uint32_t different = 0;
    printf("chosen tokens:");
    for (uint32_t t = MODEL_PROMPT; t < MODEL_TOKENS; t++) {
        printf(" %u", r->tokens[t]);
        different += !chosen[r->tokens[t]];
        chosen[r->tokens[t]] = true;
    }
    printf("\n");
    CHECK(different >= 3, "only %u different tokens were chosen", different);

    /* Replacing an expert by the next one changes the result, so it was used. */
    static model_result other;
    for (uint32_t l = 0; l < MODEL_LAYERS; l++) {
        moev_expert *experts = (moev_expert *) model_layer(l)->experts;
        for (uint32_t e = 0; e < MODEL_EXPERTS; e++) {
            moev_expert saved = experts[e];
            experts[e] = experts[(e + 1) % MODEL_EXPERTS];
            model_generate_plain(&other);
            experts[e] = saved;
            CHECK(memcmp(&other, r, sizeof other) != 0, "layer %u never uses expert %u", l, e);
        }
    }
}

static void test_refused(void)
{
    static const uint64_t nobody[MODEL_EXPERTS] = {0};
    static model_result result;
    rules_fixture f;
    rules_masks(&f, nobody, MODEL_EXPERTS, false, 3);
    CHECK(generate(&f.schedule, 3, MODEL_PROMPT, &result) == MOEV_ERR_NO_WORKER,
          "the status did not reach every hart");
}

int main(int argc, char **argv)
{
    static model_result expected;
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    model_init();
    model_generate_plain(&expected);
    uint32_t checksum = plain_checksum(&expected, sizeof expected);
    CHECK(checksum == model_checksum, "the checksum is 0x%08x on this target", checksum);
    test_model_is_varied(&expected);
    test_same_bits(&expected);
    test_refused();
    return EXIT_SUCCESS;
}
