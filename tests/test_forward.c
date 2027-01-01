/* Runs the small random model with threads in place of harts. tools/olmoe/compare.py
 * checks that the results are right, and this that they are always the same. */
#define _POSIX_C_SOURCE 200809L /* posix_memalign, pthread_barrier_t */
#include "plain_moe.h"
#include "rules_fixture.h"
#include "small_text.h"
#include "test_support.h"

#include <pthread.h>
#include <string.h>

enum { MAX_HARTS = 4, REFUSED_HARTS = 2 };

static pthread_barrier_t barrier;

static void wait_for_all(void *context)
{
    (void) context;
    pthread_barrier_wait(&barrier);
}

static void *allocate(size_t bytes)
{
    void *memory;
    CHECK(posix_memalign(&memory, MOEV_WORKSPACE_ALIGN, bytes) == 0, "out of memory");
    memset(memory, 0xff, bytes); /* not a number: nothing may be read before it is written */
    return memory;
}

static moev_model load(void)
{
    size_t bytes = (size_t) (small_model_end - small_model_file);
    size_t memory_bytes = moev_model_memory_bytes(small_model_file, bytes);
    CHECK(memory_bytes > 0, "the model does not load");
    static void *memory; /* static, so that it still counts as used at the end */
    memory = malloc(memory_bytes);
    moev_model model;
    CHECK(moev_model_load(small_model_file, bytes, memory, &model) == MOEV_OK, "load");
    CHECK(model.words == SMALL_WORDS, "%u words", model.words);
    return model;
}

typedef struct {
    moev_model_pass *pass;
    uint32_t hart;
    uint32_t prompt_step; /* 0: only the tokens in the pass */
    small_result *result;
    moev_status status;
} thread_args;

static void *thread_main(void *p)
{
    thread_args *args = p;
    args->status = args->prompt_step == 0
                       ? moev_model_forward(args->pass, args->hart)
                       : small_text_run(args->pass, args->prompt_step, args->hart, args->result);
    return NULL;
}

/* Runs the whole text, or only `pass` if prompt_step is 0. Fills in what the caller
 * left out. */
static moev_status run(moev_model_pass pass, uint32_t harts, uint32_t prompt_step,
                       small_result *result)
{
    pthread_t threads[MAX_HARTS];
    thread_args args[MAX_HARTS];
    moev_worker workers[MAX_HARTS];
    for (uint32_t h = 0; h < harts; h++) {
        workers[h] = (moev_worker){.fast_bytes = 1 << 18, .fetch = moev_fetch_to_cache};
    }
    /* Exactly the size asked for, so that the address sanitizer sees any overrun. */
    uint32_t most = prompt_step ? prompt_step : pass.num_tokens;
    void *workspace =
        allocate(moev_model_workspace_bytes(pass.model, most, pass.cache->capacity, harts));
    pass.workspace = workspace;
    pass.workers = workers;
    pass.num_workers = harts;
    pass.barrier = wait_for_all;
    pass.moe_schedule = pass.moe_schedule ? pass.moe_schedule : &moev_default_schedule;
    pass.matrix_schedule = pass.matrix_schedule ? pass.matrix_schedule : &moev_default_schedule;
    CHECK(pthread_barrier_init(&barrier, NULL, harts) == 0, "barrier");
    for (uint32_t h = 0; h < harts; h++) {
        args[h] =
            (thread_args){.pass = &pass, .hart = h, .prompt_step = prompt_step, .result = result};
        CHECK(pthread_create(&threads[h], NULL, thread_main, &args[h]) == 0, "thread %u", h);
    }
    for (uint32_t h = 0; h < harts; h++) {
        CHECK(pthread_join(threads[h], NULL) == 0, "thread %u", h);
        CHECK(args[h].status == args[0].status, "harts disagree about the status");
    }
    CHECK(pass.status == args[0].status, "the pass has another status");
    pthread_barrier_destroy(&barrier);
    free(workspace);
    return args[0].status;
}

static moev_attention_cache new_cache(const moev_model *model, uint32_t capacity)
{
    return (moev_attention_cache){.memory = allocate(moev_model_cache_bytes(model, capacity)),
                                  .capacity = capacity};
}

static void test_same_bits(const moev_model *model)
{
    static const uint64_t some_matrices[5] = {~0ull, 1, 2, ~0ull, 1};
    static const uint64_t some_experts[8] = {1, 2, ~0ull, 3, 1, 2, ~0ull, 2};
    enum { NUM_SCHEDULES = 12 };
    struct {
        moev_schedule moe, matrices;
    } schedules[NUM_SCHEDULES] = {
        {{.order = MOEV_ORDER_MIXED}, {.order = MOEV_ORDER_LARGEST_FIRST}},
        {{.block_bytes = 1536, .blocks_ahead = 2}, {.block_bytes = 128, .start_apart = 640}},
        /* The others are rules, filled in below. */
    };
    static const uint32_t steps[] = {1, 4, SMALL_PROMPT};
    for (uint32_t harts = 1; harts <= MAX_HARTS; harts++) {
        static rules_fixture rules[NUM_SCHEDULES][2];
        for (uint32_t i = 2; i < NUM_SCHEDULES; i++) {
            if (i == 2) {
                rules_masks(&rules[i][0], some_experts, 8, false, harts);
                rules_masks(&rules[i][1], some_matrices, 5, true, harts);
            } else {
                rules_random(&rules[i][0], 8 * i + harts, harts);
                rules_random(&rules[i][1], 8 * i + harts + 4, harts);
            }
            schedules[i].moe = rules[i][0].schedule;
            schedules[i].matrices = rules[i][1].schedule;
        }
        for (size_t i = 0; i < NUM_SCHEDULES; i++) {
            if (harts == 1 && i == 2) {
                continue; /* they need a second hart */
            }
            small_result result;
            memset(&result, 0xff, sizeof result);
            moev_attention_cache cache = new_cache(model, i == 1 ? model->positions : SMALL_TOKENS);
            moev_model_pass pass = {.model = model,
                                    .cache = &cache,
                                    .moe_schedule = &schedules[i].moe,
                                    .matrix_schedule = &schedules[i].matrices};
            uint32_t step = steps[(harts + i) % 3];
            CHECK(run(pass, harts, step, &result) == MOEV_OK, "schedule %zu, %u harts", i, harts);
            CHECK(cache.length == SMALL_TOKENS, "length %u", cache.length);
            uint32_t checksum = plain_checksum(&result, sizeof result);
            CHECK(checksum == small_checksum,
                  "schedule %zu, %u harts, %u tokens at once: checksum 0x%08x", i, harts, step,
                  checksum);
            for (size_t p = 0; p < SMALL_PASSES; p++) {
                uint32_t best = result.next[p];
                for (uint32_t w = 0; w < SMALL_WORDS; w++) {
                    float other = result.scores[p][w];
                    CHECK(w < best ? other < result.scores[p][best]
                                   : other <= result.scores[p][best],
                          "token %u is better than %u", w, best);
                }
            }
            free(cache.memory);
        }
    }
}

/* The pass must fail after 3 tokens of the text, and change nothing: the rest of the
 * text then gives the scores that it always gives. */
static void check_refused(const moev_model *model, moev_model_pass bad, moev_status wanted,
                          const char *what)
{
    static float scores[SMALL_WORDS];
    static float expected[SMALL_WORDS];
    moev_attention_cache cache = new_cache(model, 8);
    moev_model_pass good = {
        .model = model, .cache = &cache, .tokens = small_text, .num_tokens = 3, .scores = scores};
    CHECK(run(good, 2, 0, NULL) == MOEV_OK, "%s", what);

    bad.cache = &cache;
    bad.scores = scores;
    bad.model = bad.model ? bad.model : model;
    bad.tokens = bad.tokens ? bad.tokens : small_text + 3;
    moev_status status = run(bad, REFUSED_HARTS, 0, NULL);
    CHECK(status == wanted, "%s: status %d", what, (int) status);
    CHECK(cache.length == 3, "%s: length %u", what, cache.length);

    good.tokens = small_text + 3;
    good.num_tokens = 5;
    CHECK(run(good, 2, 0, NULL) == MOEV_OK, "%s", what);
    moev_attention_cache fresh = new_cache(model, 8);
    good = (moev_model_pass){
        .model = model, .cache = &fresh, .tokens = small_text, .num_tokens = 8, .scores = expected};
    CHECK(run(good, 2, 0, NULL) == MOEV_OK, "%s", what);
    CHECK(memcmp(scores, expected, sizeof scores) == 0, "%s: other bits afterwards", what);
    free(cache.memory);
    free(fresh.memory);
}

/* Leaves out the last task of the output matrix. */
static const moev_task *next_skips_output(const moev_run *list, void *state, uint32_t hart)
{
    const moev_task *task = moev_next_shared(list, state, hart);
    return task && task->expert == 4 && task == list->list[list->num_tasks - 1] ? NULL : task;
}

static void test_refusals(const moev_model *model)
{
    const uint32_t unknown[] = {5, SMALL_WORDS};
    check_refused(model, (moev_model_pass){.tokens = unknown, .num_tokens = 2}, MOEV_ERR_TOKEN,
                  "a token outside the vocabulary");
    check_refused(model, (moev_model_pass){.num_tokens = 0}, MOEV_ERR_TOKEN, "no token");
    check_refused(model, (moev_model_pass){.num_tokens = 6}, MOEV_ERR_FULL, "a full cache");

    /* Each part has a matrix that no hart may multiply. */
    for (size_t i = 0; i < 5; i++) {
        uint64_t harts[5] = {1, 1, 1, 1, 1};
        harts[i] = 0;
        rules_fixture f;
        rules_masks(&f, harts, 5, true, REFUSED_HARTS);
        check_refused(model, (moev_model_pass){.num_tokens = 2, .matrix_schedule = &f.schedule},
                      MOEV_ERR_NO_WORKER, "a matrix without a hart");
    }
    moev_schedule skips = {.next_task = next_skips_output};
    check_refused(model, (moev_model_pass){.num_tokens = 2, .matrix_schedule = &skips},
                  MOEV_ERR_TASKS, "a task of the output matrix was left out");
    static const uint64_t none[8];
    rules_fixture f;
    rules_masks(&f, none, 8, false, REFUSED_HARTS);
    check_refused(model, (moev_model_pass){.num_tokens = 2, .moe_schedule = &f.schedule},
                  MOEV_ERR_NO_WORKER, "experts without a hart");
}

/* A value that overflows, in each place between the parts. */
static void test_out_of_range(const moev_model *model)
{
    static float huge[SMALL_WORDS];
    for (size_t i = 0; i < SMALL_WORDS; i++) {
        huge[i] = 3e38f;
    }
    for (int i = 0; i < 4; i++) {
        moev_model bad = *model;
        moev_model_layer layers[2] = {model->layers[0], model->layers[1]};
        bad.layers = layers;
        if (i == 0) {
            layers[0].attention_norm = huge;
        } else if (i == 1) {
            layers[1].moe_norm = huge;
        } else if (i == 2) {
            bad.norm = huge;
        } else {
            bad.output.scales = huge;
        }
        check_refused(model, (moev_model_pass){.model = &bad, .num_tokens = 2}, MOEV_ERR_RANGE,
                      "huge weights");
    }

    /* The squares in normalization overflow, which would give zeros. */
    static float embeddings[SMALL_WORDS * 96];
    CHECK(model->width == 96, "width %zu", model->width);
    for (size_t i = 0; i < sizeof embeddings / sizeof embeddings[0]; i++) {
        embeddings[i] = 1e25f;
    }
    moev_model bad = *model;
    bad.embeddings = embeddings;
    check_refused(model, (moev_model_pass){.model = &bad, .num_tokens = 2}, MOEV_ERR_RANGE,
                  "huge embeddings");
}

/* Between equal scores the lowest token wins. */
static void test_equal_scores(const moev_model *model)
{
    static float zeros[SMALL_WORDS];
    static float scores[SMALL_WORDS];
    moev_model equal = *model;
    equal.output.scales = zeros;
    moev_attention_cache cache = new_cache(model, 1);
    moev_worker worker = {.fast_bytes = 1 << 18, .fetch = moev_fetch_to_cache};
    moev_model_pass pass = {
        .model = &equal,
        .tokens = small_text,
        .num_tokens = 1,
        .cache = &cache,
        .scores = scores,
        .moe_schedule = &moev_default_schedule,
        .matrix_schedule = &moev_default_schedule,
        .workers = &worker,
        .num_workers = 1,
        .barrier = wait_for_all,
        .workspace = allocate(moev_model_workspace_bytes(model, 1, 1, 1)),
        .next = 77,
    };
    CHECK(pthread_barrier_init(&barrier, NULL, 1) == 0, "barrier");
    CHECK(moev_model_forward(&pass, 0) == MOEV_OK, "equal scores");
    CHECK(pass.next == 0, "token %u of equal ones", pass.next);

    cache.length = 0;
    void *workspace = pass.workspace;
    pass.workspace = (char *) workspace + 8;
    CHECK(moev_model_forward(&pass, 0) == MOEV_ERR_SCHEDULE, "a workspace that is not aligned");
    pthread_barrier_destroy(&barrier);
    free(workspace);
    free(cache.memory);
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    moev_model model = load();
    test_same_bits(&model);
    test_refusals(&model);
    test_out_of_range(&model);
    test_equal_scores(&model);
    return EXIT_SUCCESS;
}
