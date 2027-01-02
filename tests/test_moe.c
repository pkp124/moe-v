/* Runs whole layers with threads in place of harts. */
#define _POSIX_C_SOURCE 200809L /* posix_memalign, pthread_barrier_t */
#include "moe_fixture.h"
#include "plain_moe.h"
#include "rules_fixture.h"
#include "test_support.h"

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <string.h>

enum { MAX_HARTS = 4, MAX_VALUES = FIXTURE_MAX_TOKENS * FIXTURE_WIDTH };

static pthread_barrier_t barrier;

static void wait_for_all(void *context)
{
    (void) context;
    pthread_barrier_wait(&barrier);
}

typedef struct {
    moev_moe_pass *pass;
    uint32_t hart;
    moev_status status;
} thread_args;

static void *thread_main(void *p)
{
    thread_args *args = p;
    args->status = moev_moe_forward(args->pass, args->hart);
    return NULL;
}

/* Added to the address of the workspace. */
static size_t misalign;

/* Runs a layer with one thread per hart, in a workspace of exactly the size
 * asked for, so that the address sanitizer sees any overrun. */
static moev_status forward(const moev_moe *layer, const float *x, uint32_t tokens,
                           const moev_schedule *schedule, uint32_t harts, float *y)
{
    pthread_t threads[MAX_HARTS];
    thread_args args[MAX_HARTS];
    moev_worker workers[MAX_HARTS];
    void *workspace;

    for (uint32_t h = 0; h < harts; h++) {
        workers[h] = (moev_worker){.fast_bytes = 1 << 18, .fetch = moev_fetch_to_cache};
    }
    size_t bytes = moev_moe_workspace_bytes(layer, tokens, harts);
    CHECK(posix_memalign(&workspace, MOEV_WORKSPACE_ALIGN, bytes + misalign) == 0, "out of memory");
    memset(workspace, 0xa5, bytes); /* nothing may rely on zeros */

    moev_moe_pass pass = {
        .layer = layer,
        .x = x,
        .y = y,
        .tokens = tokens,
        .schedule = schedule,
        .workers = workers,
        .num_workers = harts,
        .barrier = wait_for_all,
        .workspace = (char *) workspace + misalign,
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
    free(workspace);
    return args[0].status;
}

/* Every hart gets the same number of tasks. */
static moev_slice next_equal_split(const moev_run *run, void *state, uint32_t hart)
{
    uint32_t i = ((uint32_t *) state)[hart]++ * run->num_workers + hart;
    return (moev_slice){.task = i < run->num_tasks ? run->list[i] : NULL};
}

static void test_same_bits(const fixture_case *c)
{
    static float expected[MAX_VALUES];
    static float y[MAX_VALUES];
    size_t values = c->tokens * FIXTURE_WIDTH;
    const moev_moe *layer = fixture_layer(c);
    plain_moe(layer, fixture_x, c->tokens, expected);
    uint32_t checksum = plain_checksum(expected, values * sizeof expected[0]);
    CHECK(checksum == c->checksum, "%s: the checksum is 0x%08x on this target", c->name, checksum);

    for (uint32_t harts = 1; harts <= MAX_HARTS; harts++) {
        uint64_t last_hart[FIXTURE_EXPERTS] = {~0ull, ~0ull, 1ull << (harts - 1), ~0ull, 1, ~0ull};
        uint32_t positions[MAX_HARTS];
        rules_fixture f;
        rules_masks(&f, last_hart, FIXTURE_EXPERTS, false, harts);
        const moev_schedule schedules[] = {
            moev_default_schedule,
            {.order = MOEV_ORDER_LARGEST_FIRST},
            f.schedule,
            {.blocks_ahead = 1, .next_task = next_equal_split, .state = positions},
            {.block_bytes = 1536,
             .blocks_ahead = 2,
             .start_apart = 640},                 /* 3 to 6 blocks for each task */
            {.block_bytes = 2 * MOEV_PANEL_COLS}, /* the smallest blocks there are */
        };
        for (size_t i = 0; i < 4 * (sizeof schedules / sizeof schedules[0]); i++) {
            memset(positions, 0, sizeof positions);
            memset(y, 0xff, sizeof y);
            moev_status status = forward(layer, fixture_x, c->tokens, &schedules[i / 4], harts, y);
            CHECK(status == MOEV_OK, "%s: status %d", c->name, (int) status);
            CHECK(memcmp(y, expected, values * sizeof y[0]) == 0,
                  "%s: schedule %zu on %u harts gives other bits", c->name, i / 4, harts);
        }
        /* 200 sets of rules, divided over the cases. */
        for (uint32_t seed = (uint32_t) (c - fixture_cases); seed < 200; seed += FIXTURE_CASES) {
            rules_random(&f, seed, harts);
            memset(y, 0xff, sizeof y);
            moev_status status = forward(layer, fixture_x, c->tokens, &f.schedule, harts, y);
            CHECK(status == MOEV_OK, "%s: rules %u: status %d", c->name, seed, (int) status);
            CHECK(memcmp(y, expected, values * sizeof y[0]) == 0,
                  "%s: rules %u on %u harts give other bits", c->name, seed, harts);
        }
    }
}

/* The layer in double precision, with weights that were never quantized. */
static void exact_layer(const moev_moe *layer, const fixture_case *c, double *y)
{
    for (size_t t = 0; t < c->tokens; t++) {
        const float *x = fixture_x + t * FIXTURE_WIDTH;
        double scores[FIXTURE_EXPERTS];
        double total = 0.0;
        for (size_t e = 0; e < FIXTURE_EXPERTS; e++) {
            double sum = 0.0;
            for (size_t i = 0; i < FIXTURE_WIDTH; i++) {
                sum += (double) layer->router[i * FIXTURE_EXPERTS + e] * (double) x[i];
            }
            scores[e] = exp(sum);
            total += scores[e];
        }
        for (size_t o = 0; o < FIXTURE_WIDTH; o++) {
            y[t * FIXTURE_WIDTH + o] = 0.0;
        }
        for (size_t e = 0; e < FIXTURE_EXPERTS; e++) {
            const fixture_weights *w = &fixture_float_weights[e];
            uint32_t better = 0;
            for (size_t other = 0; other < FIXTURE_EXPERTS; other++) {
                better += scores[other] > scores[e];
            }
            if (better >= c->experts_per_token) {
                continue;
            }
            double middle[FIXTURE_HIDDEN];
            for (size_t h = 0; h < FIXTURE_HIDDEN; h++) {
                double gate = 0.0;
                double up = 0.0;
                for (size_t i = 0; i < FIXTURE_WIDTH; i++) {
                    gate += (double) w->gate[h * FIXTURE_WIDTH + i] * (double) x[i];
                    up += (double) w->up[h * FIXTURE_WIDTH + i] * (double) x[i];
                }
                middle[h] = gate / (1.0 + exp(-gate)) * up;
            }
            for (size_t o = 0; o < FIXTURE_WIDTH; o++) {
                double sum = 0.0;
                for (size_t h = 0; h < FIXTURE_HIDDEN; h++) {
                    sum += (double) w->down[o * FIXTURE_HIDDEN + h] * middle[h];
                }
                y[t * FIXTURE_WIDTH + o] += scores[e] / total * sum;
            }
        }
    }
}

static void test_accuracy(const fixture_case *c)
{
    static float y[MAX_VALUES];
    static double exact[MAX_VALUES];
    const moev_moe *layer = fixture_layer(c);
    CHECK(forward(layer, fixture_x, c->tokens, &moev_default_schedule, 2, y) == MOEV_OK, "status");
    exact_layer(layer, c, exact);

    double error = 0.0;
    double size = 0.0;
    for (size_t i = 0; i < c->tokens * FIXTURE_WIDTH; i++) {
        error += ((double) y[i] - exact[i]) * ((double) y[i] - exact[i]);
        size += exact[i] * exact[i];
    }
    double relative = sqrt(error / size);
    printf("%s: relative RMS error %.2f%%\n", c->name, 100.0 * relative);
    CHECK(relative <= 0.02, "%s: relative RMS error %.2f%%", c->name, 100.0 * relative);
}

static void test_special_inputs(void)
{
    static float x[2 * FIXTURE_WIDTH]; /* token 0 is all zeros */
    float y[2 * FIXTURE_WIDTH];
    const moev_moe *layer = fixture_layer(&fixture_cases[0]);

    /* Too small to have a scale, so it counts as zero. */
    x[FIXTURE_WIDTH] = 1e-38f;
    CHECK(forward(layer, x, 2, &moev_default_schedule, 2, y) == MOEV_OK, "status");
    for (size_t i = 0; i < 2 * FIXTURE_WIDTH; i++) {
        CHECK(y[i] == 0.0f, "output %zu is %g", i, (double) y[i]);
    }
    CHECK(forward(layer, x, 0, &moev_default_schedule, 2, y) == MOEV_OK, "no tokens");

    /* Equal scores: experts 0 and 1 win, so the others make no difference. */
    static float same_router[FIXTURE_EXPERTS * FIXTURE_WIDTH];
    float y2[FIXTURE_WIDTH];
    moev_moe tie = *layer;
    tie.router = same_router;
    CHECK(forward(&tie, fixture_x, 1, &moev_default_schedule, 1, y) == MOEV_OK, "status");
    moev_expert swapped[FIXTURE_EXPERTS];
    memcpy(swapped, layer->experts, sizeof swapped);
    swapped[2] = swapped[3] = swapped[4] = swapped[5] = swapped[0];
    tie.experts = swapped;
    CHECK(forward(&tie, fixture_x, 1, &moev_default_schedule, 1, y2) == MOEV_OK, "status");
    CHECK(memcmp(y, y2, sizeof y2) == 0, "a tie was not won by the lowest experts");
    swapped[1] = swapped[0];
    CHECK(forward(&tie, fixture_x, 1, &moev_default_schedule, 1, y2) == MOEV_OK, "status");
    CHECK(memcmp(y, y2, sizeof y2) != 0, "expert 1 was not used");
}

static void check_refused(moev_moe layer, const moev_schedule *schedule, moev_status expected,
                          const char *what)
{
    float y[FIXTURE_WIDTH];
    moev_status status = forward(&layer, fixture_x, 1, schedule, 3, y);
    CHECK(status == expected, "%s: status %d", what, (int) status);
}

/* Too large for the format somewhere on the way: refused, with no undefined
 * behaviour that the sanitizer could find. */
static void test_out_of_range(void)
{
    static const float bad[] = {INFINITY, -INFINITY, NAN};
    static float x[2 * FIXTURE_WIDTH];
    float y[2 * FIXTURE_WIDTH];
    const moev_moe *layer = fixture_layer(&fixture_cases[0]);

    for (size_t i = 0; i < 3; i++) {
        memcpy(x, fixture_x, sizeof x);
        x[FIXTURE_WIDTH + 3] = bad[i];
        CHECK(forward(layer, x, 2, &moev_default_schedule, 2, y) == MOEV_ERR_RANGE, "%g",
              (double) bad[i]);
    }
    /* Overflows in gate * up at 1e19, and in the router as well at 1e38. */
    for (int e = 0; e <= 38; e++) {
        for (size_t i = 0; i < 2 * FIXTURE_WIDTH; i++) {
            x[i] = fixture_x[i] * (float) pow(10.0, e);
        }
        moev_status status = forward(layer, x, 2, &moev_default_schedule, 2, y);
        CHECK(e < 18   ? status == MOEV_OK
              : e > 19 ? status == MOEV_ERR_RANGE
                       : true,
              "inputs of 1e%d: status %d", e, (int) status);
        for (size_t i = 0; status == MOEV_OK && i < 2 * FIXTURE_WIDTH; i++) {
            CHECK(isfinite(y[i]), "inputs of 1e%d: output %zu is %g", e, i, (double) y[i]);
        }
    }

    /* Only the router overflows. */
    static float huge_router[FIXTURE_EXPERTS * FIXTURE_WIDTH];
    moev_moe router = *layer;
    for (size_t i = 0; i < FIXTURE_EXPERTS * FIXTURE_WIDTH; i++) {
        huge_router[i] = layer->router[i] * 1e38f;
    }
    router.router = huge_router;
    CHECK(forward(&router, fixture_x, 2, &moev_default_schedule, 2, y) == MOEV_ERR_RANGE,
          "overflow in the router");

    /* Only the last step overflows. */
    static float huge[FIXTURE_WIDTH];
    moev_expert experts[FIXTURE_EXPERTS];
    moev_moe large = *layer;
    for (size_t i = 0; i < FIXTURE_WIDTH; i++) {
        huge[i] = 1e38f;
    }
    memcpy(experts, layer->experts, sizeof experts);
    experts[0].down.scales = huge;
    large.experts = experts;
    CHECK(forward(&large, fixture_x, 2, &moev_default_schedule, 2, y) == MOEV_ERR_RANGE,
          "overflow in the results");
}

static moev_slice next_skips_last(const moev_run *run, void *state, uint32_t hart)
{
    const moev_task *task = moev_next_shared(run, state, hart).task;
    return (moev_slice){.task = task == run->list[run->num_tasks - 1] ? NULL : task};
}

static void test_refusals(void)
{
    static const uint64_t nobody[FIXTURE_EXPERTS] = {0};
    const moev_moe *layer = fixture_layer(&fixture_cases[0]);
    moev_expert experts[FIXTURE_EXPERTS];
    moev_moe bad = *layer;

    bad.experts_per_token = FIXTURE_EXPERTS + 1;
    check_refused(bad, &moev_default_schedule, MOEV_ERR_SHAPE, "too many experts per token");
    bad.experts_per_token = 0;
    check_refused(bad, &moev_default_schedule, MOEV_ERR_SHAPE, "no experts per token");

    bad = *layer;
    bad.experts = experts;
    for (int i = 0; i < 6; i++) {
        memcpy(experts, layer->experts, sizeof experts);
        moev_expert *last = &experts[FIXTURE_EXPERTS - 1];
        moev_linear_i8 *m = i / 2 == 0 ? &last->gate : i / 2 == 1 ? &last->up : &last->down;
        *(i % 2 ? &m->weights.cols : &m->weights.depth) -= 1;
        check_refused(bad, &moev_default_schedule, MOEV_ERR_SHAPE, "a matrix of the wrong shape");
    }

    static float zeros[MOEV_MAX_DEPTH + 1];
    for (int i = 0; i < 3; i++) {
        /* No outputs in the middle, no inputs, and more inputs than fit. */
        size_t width = i == 0 ? FIXTURE_WIDTH : i == 1 ? 0 : MOEV_MAX_DEPTH + 1;
        size_t hidden = i == 0 ? 0 : FIXTURE_HIDDEN;
        moev_linear_i8 in = {.weights = {.cols = hidden, .depth = width}};
        moev_linear_i8 out = {.weights = {.cols = width, .depth = hidden}};
        moev_expert only = {.gate = in, .up = in, .down = out};
        moev_moe layer_i = {.width = width,
                            .hidden = hidden,
                            .num_experts = 1,
                            .experts_per_token = 1,
                            .router = zeros,
                            .experts = &only};
        static float y[MOEV_MAX_DEPTH + 1];
        CHECK(forward(&layer_i, zeros, 1, &moev_default_schedule, 2, y) == MOEV_ERR_SHAPE,
              "width %zu and hidden %zu were accepted", width, hidden);
    }

    misalign = 8;
    check_refused(*layer, &moev_default_schedule, MOEV_ERR_SCHEDULE, "workspace is not aligned");
    misalign = 0;

    /* The runtime's own refusals and errors reach every hart. */
    moev_schedule skips = {.next_task = next_skips_last};
    check_refused(*layer, &skips, MOEV_ERR_TASKS, "a task was skipped");
    rules_fixture f;
    rules_masks(&f, nobody, FIXTURE_EXPERTS, false, 3);
    check_refused(*layer, &f.schedule, MOEV_ERR_NO_WORKER, "no hart may run anything");
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    for (int i = 0; i < FIXTURE_CASES; i++) {
        test_same_bits(&fixture_cases[i]);
        test_accuracy(&fixture_cases[i]);
    }
    test_special_inputs();
    test_out_of_range();
    test_refusals();
    return EXIT_SUCCESS;
}
