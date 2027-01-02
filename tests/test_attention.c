/* Runs attention with threads in place of harts. */
#define _POSIX_C_SOURCE 200809L /* posix_memalign, pthread_barrier_t */
#include "attention_fixture.h"
#include "plain_moe.h"
#include "rules_fixture.h"
#include "test_support.h"

#include <math.h>
#include <pthread.h>
#include <string.h>

enum { MAX_HARTS = ATTENTION_HEADS + 1, WIDTH = ATTENTION_WIDTH, TOKENS = ATTENTION_TOKENS };

static pthread_barrier_t barrier;

static void wait_for_all(void *context)
{
    (void) context;
    pthread_barrier_wait(&barrier);
}

typedef struct {
    moev_attention_pass *pass;
    uint32_t hart;
    moev_status status;
} thread_args;

static void *thread_main(void *p)
{
    thread_args *args = p;
    args->status = moev_attention_forward(args->pass, args->hart);
    return NULL;
}

static void *allocate(size_t bytes)
{
    void *memory;
    CHECK(posix_memalign(&memory, MOEV_WORKSPACE_ALIGN, bytes ? bytes : 1) == 0, "out of memory");
    memset(memory, 0xff, bytes); /* not a number: nothing may be read before it is written */
    return memory;
}

/* Exactly the size asked for, so that the address sanitizer sees any overrun. */
static moev_attention_cache new_cache(const moev_attention *layer, uint32_t capacity)
{
    return (moev_attention_cache){.memory = allocate(moev_attention_cache_bytes(layer, capacity)),
                                  .capacity = capacity};
}

/* One pass, with one thread per hart. */
static moev_status forward(const moev_attention *layer, moev_attention_cache *cache, const float *x,
                           uint32_t tokens, const moev_schedule *schedule, uint32_t harts, float *y)
{
    pthread_t threads[MAX_HARTS];
    thread_args args[MAX_HARTS];
    moev_worker workers[MAX_HARTS];
    for (uint32_t h = 0; h < harts; h++) {
        workers[h] = (moev_worker){.fast_bytes = 1 << 18, .fetch = moev_fetch_to_cache};
    }
    moev_attention_pass pass = {
        .layer = layer,
        .x = x,
        .y = y,
        .tokens = tokens,
        .cache = cache,
        .schedule = schedule,
        .workers = workers,
        .num_workers = harts,
        .barrier = wait_for_all,
        .workspace =
            allocate(moev_attention_workspace_bytes(layer, tokens, cache->capacity, harts)),
    };
    CHECK(pthread_barrier_init(&barrier, NULL, harts) == 0, "barrier");
    for (uint32_t h = 0; h < harts; h++) {
        args[h] = (thread_args){.pass = &pass, .hart = h};
        CHECK(pthread_create(&threads[h], NULL, thread_main, &args[h]) == 0, "thread %u", h);
    }
    for (uint32_t h = 0; h < harts; h++) {
        CHECK(pthread_join(threads[h], NULL) == 0, "thread %u", h);
        CHECK(args[h].status == args[0].status, "harts disagree about the status");
    }
    pthread_barrier_destroy(&barrier);
    free(pass.workspace);
    return args[0].status;
}

/* All tokens, `step` at once. */
static void run_all(const moev_attention *layer, uint32_t capacity, uint32_t step,
                    const moev_schedule *schedule, uint32_t harts, float *y)
{
    moev_attention_cache cache = new_cache(layer, capacity);
    for (uint32_t t = 0; t < TOKENS; t += step) {
        uint32_t tokens = TOKENS - t < step ? TOKENS - t : step;
        moev_status status =
            forward(layer, &cache, attention_x + t * WIDTH, tokens, schedule, harts, y + t * WIDTH);
        CHECK(status == MOEV_OK, "status %d", (int) status);
        CHECK(cache.length == t + tokens, "length %u after token %u", cache.length, t);
    }
    free(cache.memory);
}

/* Every hart gets the same number of tasks. The state is set back to 0 when a
 * hart has no more, because a pass has two lists. */
static moev_slice next_equal_split(const moev_run *run, void *state, uint32_t hart)
{
    uint32_t *position = &((uint32_t *) state)[hart];
    uint32_t i = (*position)++ * run->num_workers + hart;
    if (i >= run->num_tasks) {
        *position = 0;
        return (moev_slice){0};
    }
    return (moev_slice){.task = run->list[i]};
}

static float expected[ATTENTION_VALUES];
static float y[ATTENTION_VALUES];

static void test_same_bits(const moev_attention *layer)
{
    static const uint32_t steps[] = {1, 3, 7, TOKENS};
    static const uint32_t capacities[] = {TOKENS, TOKENS + 13, 64};
    int runs = 0;
    static const uint32_t hart_counts[] = {1, 2, 3, 4, MAX_HARTS};
    for (size_t n = 0; n < sizeof hart_counts / sizeof hart_counts[0]; n++) {
        uint32_t harts = hart_counts[n];
        uint64_t matrix_harts[4] = {~0ull, 1, 1ull << (harts - 1), 1};
        uint32_t positions[MAX_HARTS] = {0};
        rules_fixture f;
        rules_masks(&f, matrix_harts, 4, true, harts);
        rules_fixture by_depth;
        rules_simple(&by_depth, harts);
        by_depth.lists[0].slices = 5;
        rules_fixture by_tokens;
        rules_simple(&by_tokens, harts);
        by_tokens.lists[0].slices = MOEV_MAX_SLICES;
        by_tokens.lists[0].by_tokens = true;
        const moev_schedule schedules[] = {
            moev_default_schedule,
            {.order = MOEV_ORDER_LARGEST_FIRST},
            f.schedule,
            by_depth.schedule,
            by_tokens.schedule,
            {.blocks_ahead = 1, .next_task = next_equal_split, .state = positions},
            {.block_bytes = 1536, .blocks_ahead = 2, .start_apart = 640},
            {.block_bytes = 2 * MOEV_PANEL_COLS}, /* the smallest blocks there are */
        };
        for (size_t i = 0; i < sizeof schedules / sizeof schedules[0]; i++) {
            for (size_t s = 0; s < sizeof steps / sizeof steps[0]; s++, runs++) {
                memset(y, 0xff, sizeof y);
                run_all(layer, capacities[runs % 3], steps[s], &schedules[i], harts, y);
                CHECK(memcmp(y, expected, sizeof y) == 0,
                      "schedule %zu on %u harts, %u tokens at once: other bits", i, harts,
                      steps[s]);
            }
        }
    }
}

/* out = weights * x */
static void exact_multiply(int matrix, const double *x, double *out)
{
    for (size_t o = 0; o < WIDTH; o++) {
        out[o] = 0.0;
        for (size_t i = 0; i < WIDTH; i++) {
            out[o] += (double) attention_float_weights[matrix][o * WIDTH + i] * x[i];
        }
    }
}

static void exact_normalize(double *x, const float *weights)
{
    double sum = 0.0;
    for (size_t i = 0; i < WIDTH; i++) {
        sum += x[i] * x[i];
    }
    for (size_t i = 0; i < WIDTH; i++) {
        x[i] *= (double) weights[i] / sqrt(sum / WIDTH + 1e-5);
    }
}

/* Attention in double precision, with weights that were never quantized. */
static void exact_attention(const moev_attention *layer, double *exact)
{
    static double q[TOKENS][WIDTH];
    static double k[TOKENS][WIDTH];
    static double v[TOKENS][WIDTH];
    const size_t half = ATTENTION_INPUTS / 2;
    for (size_t t = 0; t < TOKENS; t++) {
        double x[WIDTH];
        double heads[WIDTH];
        for (size_t i = 0; i < WIDTH; i++) {
            x[i] = (double) attention_x[t * WIDTH + i];
        }
        exact_multiply(0, x, q[t]);
        exact_multiply(1, x, k[t]);
        exact_multiply(2, x, v[t]);
        exact_normalize(q[t], layer->q_norm);
        exact_normalize(k[t], layer->k_norm);

        for (size_t head = 0; head < ATTENTION_HEADS; head++) {
            size_t first = head * ATTENTION_INPUTS;
            double weights[TOKENS];
            double total = 0.0;
            for (size_t j = 0; j <= t; j++) {
                double score = 0.0;
                for (size_t i = 0; i < half; i++) {
                    /* Rotating both is the same as rotating q by the difference. */
                    double cj = (double) layer->cosines[j * half + i];
                    double sj = (double) layer->sines[j * half + i];
                    double ct = (double) layer->cosines[t * half + i];
                    double st = (double) layer->sines[t * half + i];
                    double c = ct * cj + st * sj;
                    double s = st * cj - ct * sj;
                    double a = q[t][first + i];
                    double b = q[t][first + i + half];
                    score += (a * c - b * s) * k[j][first + i];
                    score += (b * c + a * s) * k[j][first + i + half];
                }
                weights[j] = exp(score / sqrt(ATTENTION_INPUTS));
                total += weights[j];
            }
            for (size_t i = first; i < first + ATTENTION_INPUTS; i++) {
                heads[i] = 0.0;
                for (size_t j = 0; j <= t; j++) {
                    heads[i] += weights[j] / total * v[j][i];
                }
            }
        }
        exact_multiply(3, heads, exact + t * WIDTH);
    }
}

static void test_accuracy(const moev_attention *layer)
{
    static double exact[ATTENTION_VALUES];
    exact_attention(layer, exact);
    double error = 0.0;
    double size = 0.0;
    for (size_t i = 0; i < ATTENTION_VALUES; i++) {
        error += ((double) expected[i] - exact[i]) * ((double) expected[i] - exact[i]);
        size += exact[i] * exact[i];
    }
    double relative = sqrt(error / size);
    printf("relative RMS error %.2f%%\n", 100.0 * relative);
    CHECK(relative <= 0.02, "relative RMS error %.2f%%", 100.0 * relative);
}

/* A pass that fails leaves the cache as it was, and the next one works. */
static void check_refused(const moev_attention *layer, const float *x,
                          const moev_schedule *schedule, moev_status wanted, const char *what)
{
    const moev_attention *good = attention_layer();
    moev_attention_cache cache = new_cache(good, TOKENS);
    CHECK(forward(good, &cache, attention_x, 2, &moev_default_schedule, 2, y) == MOEV_OK, "%s",
          what);
    float ignored[3 * WIDTH];
    moev_status status = forward(layer, &cache, x, 3, schedule, 3, ignored);
    CHECK(status == wanted, "%s: status %d", what, (int) status);
    CHECK(cache.length == 2, "%s: length %u", what, cache.length);
    CHECK(forward(good, &cache, attention_x + 2 * WIDTH, 3, &moev_default_schedule, 2,
                  y + 2 * WIDTH) == MOEV_OK,
          "%s", what);
    CHECK(memcmp(y, expected, 5 * WIDTH * sizeof y[0]) == 0, "%s: other bits afterwards", what);
    free(cache.memory);
}

static void test_out_of_range(const moev_attention *layer)
{
    static const float bad[] = {INFINITY, -INFINITY, NAN};
    static float x[3 * WIDTH];
    for (size_t i = 0; i < 3 * WIDTH; i += 7) {
        memcpy(x, attention_x, sizeof x);
        x[i] = bad[i % 3];
        check_refused(layer, x, &moev_default_schedule, MOEV_ERR_RANGE, "a bad input");
    }

    /* Each matrix alone gives results that are too large. */
    static float huge[WIDTH];
    for (size_t i = 0; i < WIDTH; i++) {
        huge[i] = 1e38f;
    }
    for (int i = 0; i < 4; i++) {
        moev_attention large = *layer;
        (i == 0 ? &large.q : i == 1 ? &large.k : i == 2 ? &large.v : &large.o)->scales = huge;
        check_refused(&large, attention_x, &moev_default_schedule, MOEV_ERR_RANGE,
                      "a matrix with huge results");
    }

    /* The sum of squares in normalization overflows, and would turn q or k into 0. */
    for (size_t i = 0; i < WIDTH; i++) {
        huge[i] = 1e25f;
    }
    for (int i = 0; i < 2; i++) {
        moev_attention large = *layer;
        (i == 0 ? &large.q : &large.k)->scales = huge;
        check_refused(&large, attention_x, &moev_default_schedule, MOEV_ERR_RANGE,
                      "a mean square that is too large");
    }

    /* Only the scores overflow. */
    moev_attention large = *layer;
    for (size_t i = 0; i < WIDTH; i++) {
        huge[i] = 1e20f;
    }
    large.q_norm = large.k_norm = huge;
    check_refused(&large, attention_x, &moev_default_schedule, MOEV_ERR_RANGE, "huge scores");
}

static moev_slice next_skips_last(const moev_run *run, void *state, uint32_t hart)
{
    const moev_task *task = moev_next_shared(run, state, hart).task;
    bool skips =
        task && task->expert == *(const uint32_t *) state && task == run->list[run->num_tasks - 1];
    return (moev_slice){.task = skips ? NULL : task};
}

static void test_refusals(const moev_attention *layer)
{
    for (int i = 0; i < 8; i++) {
        moev_attention bad = *layer;
        moev_linear_i8 *m = i / 2 == 0   ? &bad.q
                            : i / 2 == 1 ? &bad.k
                            : i / 2 == 2 ? &bad.v
                                         : &bad.o;
        *(i % 2 ? &m->weights.cols : &m->weights.depth) -= 1;
        check_refused(&bad, attention_x, &moev_default_schedule, MOEV_ERR_SHAPE,
                      "a matrix of the wrong shape");
    }
    static const uint32_t bad_heads[] = {0, 4, 90}; /* 90 heads of one value have no pairs */
    for (size_t i = 0; i < 3; i++) {
        moev_attention bad = *layer;
        bad.heads = bad_heads[i];
        check_refused(&bad, attention_x, &moev_default_schedule, MOEV_ERR_SHAPE, "bad heads");
    }

    static const uint64_t nobody[4] = {~0ull, ~0ull, ~0ull, 0};
    rules_fixture f;
    rules_masks(&f, nobody, 4, true, 3);
    check_refused(layer, attention_x, &f.schedule, MOEV_ERR_NO_WORKER, "no hart for o");
    for (uint32_t matrix = 2; matrix <= 3; matrix++) {
        moev_schedule skips = {
            .order = MOEV_ORDER_AS_LISTED, .next_task = next_skips_last, .state = &matrix};
        check_refused(layer, attention_x, &skips, MOEV_ERR_TASKS, "a task was skipped");
    }

    /* The tables have rows for 4 tokens, and the cache has 2 already. */
    moev_attention few = *layer;
    few.positions = 4;
    check_refused(&few, attention_x, &moev_default_schedule, MOEV_ERR_FULL, "too few positions");
}

/* The caches of several layers can follow each other. */
static void test_cache_bytes(const moev_attention *layer)
{
    for (uint32_t capacity = 1; capacity < 70; capacity++) {
        size_t bytes = moev_attention_cache_bytes(layer, capacity);
        CHECK(bytes % MOEV_WORKSPACE_ALIGN == 0 && bytes >= 2 * 4 * capacity * layer->width,
              "%zu bytes for %u tokens", bytes, capacity);
    }
}

static void test_full_cache(const moev_attention *layer)
{
    moev_attention_cache cache = new_cache(layer, 5);
    const float *x = attention_x;
    CHECK(forward(layer, &cache, x, 6, &moev_default_schedule, 2, y) == MOEV_ERR_FULL, "6 of 5");
    CHECK(forward(layer, &cache, x, 3, &moev_default_schedule, 2, y) == MOEV_OK, "3 of 5");
    x += 3 * WIDTH;
    CHECK(forward(layer, &cache, x, 3, &moev_default_schedule, 2, y) == MOEV_ERR_FULL, "3 of 2");
    CHECK(cache.length == 3, "length %u", cache.length);
    CHECK(forward(layer, &cache, x, 2, &moev_default_schedule, 2, y + 3 * WIDTH) == MOEV_OK,
          "2 of 2");
    CHECK(memcmp(y + 3 * WIDTH, expected + 3 * WIDTH, 2 * WIDTH * sizeof y[0]) == 0,
          "a full cache gives other bits");
    CHECK(forward(layer, &cache, x, 0, &moev_default_schedule, 2, y) == MOEV_OK, "no tokens");
    CHECK(forward(layer, &cache, x, 1, &moev_default_schedule, 2, y) == MOEV_ERR_FULL, "1 of 0");

    /* A new text in the same memory. */
    cache.length = 0;
    CHECK(forward(layer, &cache, attention_x, 4, &moev_default_schedule, 2, y) == MOEV_OK, "again");
    CHECK(memcmp(y, expected, 4 * WIDTH * sizeof y[0]) == 0, "a used cache gives other bits");

    cache.length = 0;
    moev_attention_cache moved = cache;
    moved.memory += 2;
    CHECK(forward(layer, &moved, attention_x, 1, &moev_default_schedule, 1, y) == MOEV_ERR_SCHEDULE,
          "memory that is not aligned");
    free(cache.memory);

    /* A token of zeros. */
    static float zeros[WIDTH];
    moev_attention_cache small = new_cache(layer, 1);
    CHECK(forward(layer, &small, zeros, 1, &moev_default_schedule, 2, y) == MOEV_OK, "zeros");
    for (size_t i = 0; i < WIDTH; i++) {
        CHECK(y[i] == 0.0f, "output %zu is %g", i, (double) y[i]);
    }
    free(small.memory);
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    const moev_attention *layer = attention_layer();
    plain_attention(layer, attention_x, expected);
    uint32_t checksum = plain_checksum(expected, sizeof expected);
    CHECK(checksum == attention_checksum, "the checksum is 0x%08x on this target", checksum);

    test_same_bits(layer);
    test_accuracy(layer);
    test_out_of_range(layer);
    test_refusals(layer);
    test_cache_bytes(layer);
    test_full_cache(layer);
    return EXIT_SUCCESS;
}
