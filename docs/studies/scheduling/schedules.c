/* Times one layer with the shape of OLMoE's, for one way to give tasks to harts.
 * Schedules other than the shared list are next_task functions in this file. */
#include "baremetal.h"
#include "moev/moe.h"
#include "moev_platform.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>

enum {
    SHARED_MIXED,
    SHARED_LARGEST_FIRST,
    SAME_EXPERTS,
    SAME_WORK,
    PLANNED,
    OWN_THEN_HELP,
    TWO_ENDS,
    ONE_LIST_CUT, /* by the rules of the runtime, with the next three settings */
};

/* The settings. */
#ifndef SCHEDULE
#define SCHEDULE SHARED_MIXED
#endif
#ifndef SLICES /* of every task. 0: see SHARE_LEFT */
#define SLICES 0
#endif
#ifndef SHARE_LEFT /* in hundredths. 0: tasks are not cut */
#define SHARE_LEFT 0
#endif
#ifndef BY_TOKENS
#define BY_TOKENS 0
#endif
#ifndef TOKENS
#define TOKENS 128
#endif
#ifndef SEED
#define SEED 1
#endif
#ifndef SMALL /* 1: a small layer with real weights, to compare results. Use few tokens */
#define SMALL 0
#endif

enum {
    WIDTH = SMALL ? 128 : 2048,
    HIDDEN = SMALL ? 128 : 1024,
    EXPERTS = 64,
    CHOSEN = 8,
    BYTES = WIDTH * HIDDEN,
    HARTS = MOEV_NUM_HARTS,
    MAX_TASKS = EXPERTS * 64,
    BARRIERS = 6,  /* in moev_moe_forward */
    AFTER_RUN = 3, /* the barrier that harts reach when no tasks are left */
};

/* Weights stay zero in the large layer, because filling them takes long. */
static int8_t weights[EXPERTS][3][BYTES] MOEV_NOINIT;
static float router[WIDTH * EXPERTS] MOEV_NOINIT;
static float x[TOKENS * WIDTH] MOEV_NOINIT;
static float y[TOKENS * WIDTH] MOEV_NOINIT;
static float scales[WIDTH];
static moev_expert experts[EXPERTS];
static moev_worker workers[HARTS];
static moev_schedule schedule;
static moev_moe layer;
static moev_moe_pass pass;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[32 << 20] MOEV_NOINIT;

/* What each hart measures, on cache lines of its own. */
typedef struct {
    _Alignas(MOEV_WORKSPACE_ALIGN) uint64_t arrives[BARRIERS];
    uint64_t leaves[BARRIERS];
    uint64_t starts; /* its first task */
    uint64_t taking; /* cycles spent in next_task */
    uint64_t calls;
    uint32_t barrier;
    uint32_t position; /* in its own list */
    uint32_t stage;
    uint32_t victim;
} hart_data;
static hart_data harts[HARTS];

static uint32_t hart_id(void)
{
    uint64_t id;
    __asm__("csrr %0, mhartid" : "=r"(id));
    return (uint32_t) id;
}

static void timed_barrier(void *context)
{
    hart_data *h = &harts[hart_id()];
    (void) context;
    h->arrives[h->barrier] = read_cycles();
    hart_barrier();
    h->leaves[h->barrier++] = read_cycles();
}

/* Tasks given out in advance, for each stage and hart. */
static const moev_task *lists[2][HARTS][MAX_TASKS] MOEV_NOINIT;
static uint32_t lengths[2][HARTS];
static struct {
    _Alignas(MOEV_WORKSPACE_ALIGN) atomic_uint next;
} counters[2][HARTS];
static atomic_uint planned;
static uint64_t planning;

static uint32_t speed(uint32_t hart)
{
    /* Multiply-adds per 100 cycles with weights in L1 and 8 tokens, from kernel_speed.c. */
    return SCHEDULE == SAME_WORK                                        ? 1
           : moev_classes[moev_cores[hart].processor].vlen_bits == 1024 ? 1091
                                                                        : 477;
}

/* Divides the tasks. run->list has the largest first, and gate and up before down. */
static void plan(const moev_run *run)
{
    static const moev_task *sorted[MAX_TASKS];
    for (uint32_t stage = MOEV_GATE_UP; stage <= MOEV_DOWN; stage++) {
        uint64_t load[HARTS] = {0};
        uint32_t active = 0;
        uint32_t seen[EXPERTS];
        for (uint32_t e = 0; e < EXPERTS; e++) {
            seen[e] = UINT32_MAX;
        }
        for (uint32_t i = 0; i < run->num_tasks; i++) {
            /* Experts are dealt out in the order of their numbers. */
            uint32_t e = run->tasks[i].expert;
            if (seen[e] == UINT32_MAX) {
                seen[e] = active++;
            }
        }
        for (uint32_t i = 0; i < run->num_tasks; i++) {
            const moev_task *task = run->list[i];
            if (task->stage != stage) {
                continue;
            }
            uint64_t work = (uint64_t) task->tokens * task->weight_bytes;
            uint32_t best = 0;
            if (SCHEDULE == TWO_ENDS) {
                best = 0; /* all in one list */
            } else if (SCHEDULE == SAME_EXPERTS) {
                best = seen[task->expert] % HARTS;
            } else {
                for (uint32_t h = 1; h < HARTS; h++) {
                    if ((load[h] + work) * speed(best) < (load[best] + work) * speed(h)) {
                        best = h;
                    }
                }
            }
            load[best] += work;
            lists[stage][best][lengths[stage][best]++] = task;
        }
        /* Mixed order, as in the shared list. */
        for (uint32_t h = 0; h < HARTS && SCHEDULE != TWO_ENDS; h++) {
            uint32_t count = lengths[stage][h];
            for (uint32_t i = 0; i < count; i++) {
                sorted[i] = lists[stage][h][i];
            }
            for (uint32_t i = 0; i < count; i++) {
                lists[stage][h][i] = sorted[i % 2 ? count - 1 - i / 2 : i / 2];
            }
        }
    }
}

/* One list for each stage, with the largest tasks first. Harts with VLEN 1024 take
 * from the front, and the others from the back. One counter holds both, so that the
 * two ends can't pass each other: 16 bits for the front, and 16 for the back. */
static const moev_task *next_from_two_ends(uint32_t hart)
{
    bool wide = moev_classes[moev_cores[hart].processor].vlen_bits == 1024;
    for (uint32_t *stage = &harts[hart].stage; *stage <= MOEV_DOWN; ++*stage) {
        uint32_t taken = atomic_fetch_add_explicit(&counters[*stage][0].next, wide ? 1 : 1u << 16,
                                                   memory_order_relaxed);
        uint32_t front = taken & 0xffff;
        uint32_t back = taken >> 16;
        uint32_t length = lengths[*stage][0];
        if (front + back < length) {
            return lists[*stage][0][wide ? front : length - 1 - back];
        }
    }
    return NULL;
}

static const moev_task *next_from_lists(uint32_t hart)
{
    hart_data *h = &harts[hart];
    for (; h->stage <= MOEV_DOWN; h->stage++, h->position = 0, h->victim = 0) {
        if (SCHEDULE != OWN_THEN_HELP) {
            if (h->position < lengths[h->stage][hart]) {
                return lists[h->stage][hart][h->position++];
            }
            continue;
        }
        for (; h->victim < HARTS; h->victim++) {
            uint32_t from = (hart + h->victim) % HARTS;
            uint32_t length = lengths[h->stage][from];
            if (atomic_load_explicit(&counters[h->stage][from].next, memory_order_relaxed) >=
                length) {
                continue;
            }
            uint32_t i =
                atomic_fetch_add_explicit(&counters[h->stage][from].next, 1, memory_order_relaxed);
            if (i < length) {
                return lists[h->stage][from][i];
            }
        }
    }
    return NULL;
}

static moev_slice next_task(const moev_run *run, void *state, uint32_t hart)
{
    hart_data *h = &harts[hart];
    if (h->calls == 0) {
        if (SCHEDULE >= SAME_EXPERTS && SCHEDULE != ONE_LIST_CUT) {
            if (hart == 0) {
                uint64_t start = read_cycles();
                plan(run);
                planning = read_cycles() - start;
                atomic_store_explicit(&planned, 1, memory_order_release);
            }
            while (!atomic_load_explicit(&planned, memory_order_acquire)) {
            }
        }
        h->starts = read_cycles();
    }
    uint64_t start = read_cycles();
    moev_slice slice = {0};
    if (SCHEDULE == ONE_LIST_CUT) {
        slice = moev_next_by_rules(run, state, hart);
        h->taking += read_cycles() - start;
        h->calls++;
        return slice;
    }
    slice.task = SCHEDULE < SAME_EXPERTS ? moev_next_shared(run, state, hart).task
                 : SCHEDULE == TWO_ENDS  ? next_from_two_ends(hart)
                                         : next_from_lists(hart);
    h->taking += read_cycles() - start;
    h->calls++;
    return slice;
}

static uint64_t seed = SEED;

static uint32_t draw(uint32_t below)
{
    seed = seed * 6364136223846793005u + 1442695040888963407u;
    return (uint32_t) ((seed >> 32) % below);
}

/* Expert n is chosen in proportion to 1 / n^0.75, as in layer_model.py. The first
 * inputs of a token are its scores for the experts. */
static void choose_experts(void)
{
    static const uint32_t share[EXPERTS] = {
        65536, 38968, 28750, 23170, 19600, 17095, 15228, 13777, 12612, 11654, 10850, 10165, 9572,
        9055,  8598,  8192,  7828,  7499,  7201,  6930,  6681,  6452,  6240,  6044,  5862,  5692,
        5533,  5384,  5244,  5113,  4988,  4871,  4760,  4654,  4554,  4459,  4368,  4282,  4199,
        4120,  4045,  3972,  3903,  3836,  3772,  3710,  3651,  3594,  3539,  3485,  3434,  3384,
        3336,  3290,  3245,  3201,  3159,  3118,  3079,  3040,  3002,  2966,  2931,  2896};
    uint32_t number[EXPERTS];
    uint32_t total = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        number[e] = e;
        total += share[e];
    }
    for (uint32_t e = EXPERTS; e-- > 1;) {
        uint32_t other = draw(e + 1);
        uint32_t swap = number[e];
        number[e] = number[other];
        number[other] = swap;
    }
    for (size_t t = 0; t < TOKENS; t++) {
        for (uint32_t found = 0; found < CHOSEN;) {
            uint32_t at = draw(total);
            uint32_t e = 0;
            for (; at >= share[e]; e++) {
                at -= share[e];
            }
            float *score = &x[t * WIDTH + number[e]];
            if (*score == 0.0f) {
                *score = 1.0f + 0.1f * (float) ++found;
            }
        }
    }
}

static moev_linear_i8 matrix(uint32_t expert, uint32_t i, size_t cols, size_t depth)
{
    return (moev_linear_i8){.weights = {.data = weights[expert][i], .cols = cols, .depth = depth},
                            .scales = scales};
}

static void prepare(void)
{
    for (size_t i = 0; SMALL && i < sizeof weights / 8; i++) {
        uint64_t bits = (uint64_t) draw(UINT32_MAX) << 32 | draw(UINT32_MAX);
        ((uint64_t *) (void *) weights)[i] = bits & 0x7f7f7f7f7f7f7f7f;
    }
    for (size_t i = 0; i < WIDTH * EXPERTS; i++) {
        router[i] = i / EXPERTS == i % EXPERTS ? 1.0f : 0.0f;
    }
    for (size_t i = 0; i < TOKENS * WIDTH; i++) {
        x[i] = i % WIDTH < EXPERTS ? 0.0f : (float) (i * 40503u & 0xff) * 0.01f - 1.28f;
    }
    choose_experts();
    for (size_t i = 0; i < WIDTH; i++) {
        scales[i] = 1e-4f;
    }
    for (uint32_t e = 0; e < EXPERTS; e++) {
        experts[e] = (moev_expert){.gate = matrix(e, 0, HIDDEN, WIDTH),
                                   .up = matrix(e, 1, HIDDEN, WIDTH),
                                   .down = matrix(e, 2, WIDTH, HIDDEN)};
    }
    for (uint32_t h = 0; h < HARTS; h++) {
        workers[h] = hart_worker(h);
    }
    schedule = moev_default_schedule;
    schedule.order = SCHEDULE == SHARED_MIXED ? MOEV_ORDER_MIXED : MOEV_ORDER_LARGEST_FIRST;
    schedule.next_task = next_task;
    if (SCHEDULE == ONE_LIST_CUT) {
        static const moev_list list = {
            .slices = SLICES, .share_left = SHARE_LEFT, .by_tokens = BY_TOKENS};
        static const moev_take take = {.list = 0};
        static moev_hart_rules rules_of_harts[HARTS];
        static const moev_rules rules = {
            .lists = &list, .num_lists = 1, .harts = rules_of_harts, .num_harts = HARTS};
        for (uint32_t h = 0; h < HARTS; h++) {
            rules_of_harts[h] = (moev_hart_rules){
                .takes = &take, .num_takes = 1, .start_apart = moev_default_schedule.start_apart};
        }
        schedule.rules = &rules;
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
                           .tokens = TOKENS,
                           .schedule = &schedule,
                           .workers = workers,
                           .num_workers = HARTS,
                           .barrier = timed_barrier,
                           .workspace = workspace};
}

static void print_line(const char *what, uint64_t value)
{
    print_text(what);
    print_number(value);
    print_text("\n");
}

static void report(uint64_t start)
{
    static const char *const names[] = {
        "shared, mixed", "shared, largest first", "same experts", "same work",
        "planned",       "own list, then help",   "two ends",     "one list, cut"};
    const hart_data *h = harts;
    uint64_t first = UINT64_MAX;
    uint64_t last = 0;
    uint64_t checksum = 0;
    for (uint32_t i = 0; i < HARTS; i++) {
        first = h[i].starts < first ? h[i].starts : first;
        last = h[i].arrives[AFTER_RUN] > last ? h[i].arrives[AFTER_RUN] : last;
    }
    for (size_t i = 0; SMALL && i < TOKENS * WIDTH; i++) {
        checksum = checksum * 31 + ((const uint32_t *) (const void *) y)[i];
    }
    print_text("SCHEDULE ");
    print_text(names[SCHEDULE]);
    print_line(", harts ", HARTS);
    print_line("  tokens ", TOKENS);
    print_line("  seed ", SEED);
    print_line("  checksum ", checksum);
    print_line("  routing ", h[0].leaves[1] - h[0].leaves[0]);
    print_line("  making the list ", h[0].leaves[2] - h[0].leaves[1]);
    print_line("  planning ", planning);
    print_line("  tasks ", last - first);
    print_line("  adding results ", h[0].leaves[4] - h[0].leaves[3]);
    print_line("  layer without planning ", h[0].leaves[5] - start - planning);
    print_text("  hart: finished, cycles taking tasks, calls\n");
    for (uint32_t i = 0; i < HARTS; i++) {
        print_text("  ");
        print_number(i);
        print_text(": ");
        print_number(h[i].arrives[AFTER_RUN] - first);
        print_text(", ");
        print_number(h[i].taking);
        print_line(", ", h[i].calls);
    }
}

int hart_main(uint32_t hart)
{
    if (hart == 0) {
        prepare();
    }
    hart_barrier();
    if (moev_moe_workspace_bytes(&layer, TOKENS, HARTS) > sizeof workspace) {
        return 1; /* the workspace is too small */
    }
    uint64_t start = read_cycles();
    moev_status status = moev_moe_forward(&pass, hart);
    if (hart == 0) {
        report(start);
    }
    return status != MOEV_OK;
}
