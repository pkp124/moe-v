/* Tests the scheduling runtime with threads in place of harts. */
#define _POSIX_C_SOURCE 200809L /* posix_memalign */
#include "moev/schedule.h"
#include "rules_fixture.h"
#include "test_support.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <string.h>

enum {
    EXPERTS = 5,
    PANELS = 4,
    TASKS = EXPERTS * 2 * PANELS,
    MAX_HARTS = 4,
    BLOCK = 1024,
    CUT = 64
};

static _Alignas(MOEV_WORKSPACE_ALIGN) unsigned char workspace[1 << 18];
static moev_task tasks[TASKS];

/* What the tasks did. A task runs on one hart, so `done` needs no protection. */
static size_t done[TASKS]; /* bytes of its weights, over all runs */
static atomic_uint runs[TASKS];
static uint32_t results[TASKS]; /* not atomic: only the runtime orders these accesses */
static atomic_uint tasks_of_hart[MAX_HARTS];
static const uint64_t *allowed;

/* Down tasks are listed first, so that the runtime has to reorder them. */
static void make_tasks(void)
{
    static const uint32_t tokens[EXPERTS] = {3, 40, 1, 12, 7};
    for (uint32_t i = 0; i < TASKS; i++) {
        uint32_t expert = i % EXPERTS;
        tasks[i] = (moev_task){
            .expert = expert,
            .stage = i < TASKS / 2 ? MOEV_DOWN : MOEV_GATE_UP,
            .tokens = tokens[expert],
            .weight_bytes = i < TASKS / 2 ? BLOCK / 2 : BLOCK,
            .cut_bytes = CUT,
        };
    }
}

static void record_block(const moev_block *block, uint32_t hart, void *context)
{
    const moev_task *task = block->task;
    (void) context;
    CHECK(block->done == done[task - tasks], "task %td: %zu bytes done instead of %zu",
          task - tasks, block->done, done[task - tasks]);
    done[task - tasks] += block->bytes;
    if (!moev_block_is_last(block)) {
        sched_yield();
        return;
    }
    CHECK(!allowed || (allowed[task->expert] >> hart & 1), "expert %u on hart %u", task->expert,
          hart);
    atomic_fetch_add(&runs[task - tasks], 1);
    atomic_fetch_add(&tasks_of_hart[hart], 1);
    if (task->stage == MOEV_DOWN) {
        for (uint32_t i = 0; i < TASKS; i++) {
            if (tasks[i].expert == task->expert && tasks[i].stage == MOEV_GATE_UP) {
                CHECK(results[i] == i + 1, "expert %u is not ready", task->expert);
            }
        }
    } else {
        sched_yield(); /* lets the other harts get ahead */
        results[task - tasks] = (uint32_t) (task - tasks) + 1;
    }
}

typedef struct {
    const moev_run *run;
    uint32_t hart;
} thread_args;

static void *thread_main(void *p)
{
    thread_args *args = p;
    moev_run_worker(args->run, args->hart);
    return NULL;
}

static moev_run make_run(const moev_schedule *schedule, const moev_worker *workers, uint32_t harts)
{
    return (moev_run){
        .schedule = schedule,
        .tasks = tasks,
        .num_tasks = TASKS,
        .num_experts = EXPERTS,
        .workers = workers,
        .num_workers = harts,
        .run_block = record_block,
    };
}

/* Runs with one thread per hart, and returns what moev_run_finish() says. */
static moev_status run_threads(moev_run *run)
{
    pthread_t threads[MAX_HARTS];
    thread_args args[MAX_HARTS];

    /* Exactly the size asked for, so that the address sanitizer sees any overrun. */
    void *workspace_exact;
    CHECK(posix_memalign(
              &workspace_exact, MOEV_WORKSPACE_ALIGN,
              moev_run_workspace_bytes(run->num_tasks, run->num_experts, run->num_workers)) == 0,
          "out of memory");
    moev_status status = moev_run_init(run, workspace_exact);
    CHECK(status == MOEV_OK, "init returned %d", (int) status);

    for (uint32_t h = 0; h < run->num_workers; h++) {
        args[h] = (thread_args){.run = run, .hart = h};
        CHECK(pthread_create(&threads[h], NULL, thread_main, &args[h]) == 0, "thread %u", h);
    }
    for (uint32_t h = 0; h < run->num_workers; h++) {
        CHECK(pthread_join(threads[h], NULL) == 0, "thread %u", h);
    }
    status = moev_run_finish(run);
    free(workspace_exact);
    return status;
}

static moev_status run_all(const moev_schedule *schedule, uint32_t harts)
{
    moev_worker workers[MAX_HARTS];
    for (uint32_t h = 0; h < harts; h++) {
        workers[h] = (moev_worker){.fast_bytes = 8 * BLOCK, .fetch = moev_fetch_to_cache};
    }
    memset(runs, 0, sizeof runs);
    memset(done, 0, sizeof done);
    memset(results, 0, sizeof results);
    memset(tasks_of_hart, 0, sizeof tasks_of_hart);

    moev_run run = make_run(schedule, workers, harts);
    return run_threads(&run);
}

static void check_every_task_ran_once(const moev_schedule *schedule, uint32_t harts)
{
    moev_status status = run_all(schedule, harts);
    CHECK(status == MOEV_OK, "finish returned %d", (int) status);
    for (uint32_t i = 0; i < TASKS; i++) {
        CHECK(runs[i] == 1 && done[i] == tasks[i].weight_bytes, "task %u ran %u times", i, runs[i]);
    }
}

/* Every order and number of blocks ahead, with and without limits on harts,
 * with whole tasks and with tasks cut into up to 6 blocks. */
static void test_exactly_once(void)
{
    /* Masks that overlap in part, so no two harts share the same tasks. */
    static const uint64_t masks[MAX_HARTS][EXPERTS] = {
        {1, 1, 1, 1, 1}, {1, 2, 3, 1, 2}, {1, 6, 5, 3, 7}, {8, 6, 9, 3, 15}};

    for (uint32_t harts = 1; harts <= MAX_HARTS; harts++) {
        for (uint32_t i = 0; i < 3 * 4 * 2 * 2 * 2; i++) {
            moev_schedule schedule = {
                .order = (enum moev_order)(i % 3),
                .blocks_ahead = i / 3 % 4,
                .block_bytes = i / 24 % 2 ? 3 * CUT : 0,
                .start_apart = i / 48 ? 5 * CUT + 1 : 0,
            };
            rules_fixture f;
            allowed = i / 12 % 2 ? masks[harts - 1] : NULL;
            if (allowed) {
                rules_masks(&f, allowed, EXPERTS, false, harts);
                for (uint32_t h = 0; h < harts; h++) {
                    f.harts[h].blocks_ahead = schedule.blocks_ahead;
                    f.harts[h].block_bytes = schedule.block_bytes;
                    f.harts[h].start_apart = schedule.start_apart;
                }
                for (uint32_t e = 0; e < EXPERTS; e++) {
                    f.lists[e].order = schedule.order;
                }
                schedule.rules = &f.rules;
            }
            check_every_task_ran_once(&schedule, harts);
        }
    }
    allowed = NULL;
    check_every_task_ran_once(&moev_default_schedule, MAX_HARTS);
}

/* Thousands of tasks that take no time, so that harts often reach for the same
 * one at the same moment. */
enum { SMALL_TASKS = 20000 };
static atomic_uint small_runs[SMALL_TASKS];

static void count_task(const moev_block *block, uint32_t hart, void *context)
{
    (void) hart;
    atomic_fetch_add_explicit(&small_runs[block->task - (const moev_task *) context], 1,
                              memory_order_relaxed);
}

static void test_many_small_tasks(void)
{
    static moev_task small[SMALL_TASKS];
    static const uint64_t any_hart[EXPERTS] = {~0ull, ~0ull, ~0ull, ~0ull, ~0ull};

    for (uint32_t i = 0; i < SMALL_TASKS; i++) {
        small[i] = (moev_task){.expert = i % EXPERTS, .stage = i % 2 ? MOEV_DOWN : MOEV_GATE_UP};
    }
    for (int lists = 0; lists < 2; lists++) {
        rules_fixture f;
        rules_masks(&f, any_hart, EXPERTS, false, MAX_HARTS);
        moev_schedule schedule = {.blocks_ahead = 1, .rules = lists ? &f.rules : NULL};
        moev_worker workers[MAX_HARTS] = {{0}};
        moev_run run = make_run(&schedule, workers, MAX_HARTS);
        run.tasks = small;
        run.num_tasks = SMALL_TASKS;
        run.run_block = count_task;
        run.context = small;
        memset(small_runs, 0, sizeof small_runs);

        moev_status status = run_threads(&run);
        for (uint32_t i = 0; i < SMALL_TASKS; i++) {
            CHECK(small_runs[i] == 1, "small task %u ran %u times", i, small_runs[i]);
        }
        CHECK(status == MOEV_OK, "finish returned %d", (int) status);
    }
}

/* A second schedule: task i always goes to hart i % harts. */
typedef struct {
    uint32_t next[MAX_HARTS];
} equal_split;

static const moev_task *next_equal_split(const moev_run *run, void *state, uint32_t hart)
{
    uint32_t i = ((equal_split *) state)->next[hart]++ * run->num_workers + hart;
    return i < run->num_tasks ? run->list[i] : NULL;
}

static void test_custom_next_task(void)
{
    for (uint32_t harts = 1; harts <= MAX_HARTS; harts++) {
        equal_split state = {{0}};
        moev_schedule schedule = {
            .blocks_ahead = 1, .next_task = next_equal_split, .state = &state};
        check_every_task_ran_once(&schedule, harts);
        for (uint32_t h = 0; h < harts; h++) {
            uint32_t share = (TASKS - h + harts - 1) / harts;
            CHECK(tasks_of_hart[h] == share, "hart %u ran %u tasks, not %u", h, tasks_of_hart[h],
                  share);
        }
    }
}

/* Schedules that break the rules of next_task in ways that do not hang. */
static const moev_task *next_repeats(const moev_run *run, void *state, uint32_t hart)
{
    static const moev_task *last;
    bool *repeated = state;
    if (last && !*repeated) {
        *repeated = true;
        return last;
    }
    return last = moev_next_shared(run, NULL, hart);
}

static const moev_task *next_skips_last(const moev_run *run, void *state, uint32_t hart)
{
    const moev_task *task = moev_next_shared(run, state, hart);
    return task == run->list[TASKS - 1] ? NULL : task;
}

static const moev_task *next_ignores_harts(const moev_run *run, void *state, uint32_t hart)
{
    uint32_t *next = state;
    (void) hart;
    return *next < run->num_tasks ? run->list[(*next)++] : NULL;
}

static void test_broken_next_task(void)
{
    bool repeated = false;
    uint32_t next = 0;
    static const uint64_t only_hart_1[EXPERTS] = {3, 3, 2, 3, 3};

    moev_schedule schedule = {.next_task = next_repeats, .state = &repeated};
    CHECK(run_all(&schedule, 1) == MOEV_ERR_TASKS, "a repeated task was accepted");
    for (uint32_t i = 0; i < TASKS; i++) {
        CHECK(runs[i] == 1, "task %u ran %u times", i, runs[i]);
    }

    schedule = (moev_schedule){.next_task = next_skips_last};
    CHECK(run_all(&schedule, 1) == MOEV_ERR_TASKS, "a skipped task was accepted");

    /* Hart 1 has nothing to do, because hart 0 runs alone first. */
    rules_fixture f;
    rules_masks(&f, only_hart_1, EXPERTS, false, 2);
    schedule = (moev_schedule){.next_task = next_ignores_harts, .state = &next, .rules = &f.rules};
    moev_worker workers[2] = {{.fast_bytes = BLOCK}, {.fast_bytes = BLOCK}};
    moev_run run = make_run(&schedule, workers, 2);
    memset(results, 0, sizeof results);
    memset(done, 0, sizeof done);
    CHECK(moev_run_init(&run, workspace) == MOEV_OK, "init");
    moev_run_worker(&run, 0);
    CHECK(moev_run_finish(&run) == MOEV_ERR_TASKS, "a task on the wrong hart was accepted");

    /* The same, with too little memory on that hart for even the smallest block. */
    static const uint64_t only_1[EXPERTS] = {2, 2, 2, 2, 2};
    next = 0;
    rules_masks(&f, only_1, EXPERTS, false, 2);
    workers[0].fast_bytes = CUT - 1;
    memset(results, 0, sizeof results);
    memset(done, 0, sizeof done);
    CHECK(moev_run_init(&run, workspace) == MOEV_OK, "init");
    moev_run_worker(&run, 0);
    CHECK(moev_run_finish(&run) == MOEV_ERR_TASKS, "a task on the wrong hart was accepted");
}

/* Writes c<i>, f<i> and r<i> when place i of the list is claimed, fetched, run. */
static char events[TASKS * 16];
static const moev_run *logged_run;

static void log_event(char what, uint32_t place)
{
    char text[16];
    snprintf(text, sizeof text, "%c%u ", what, place);
    strcat(events, text);
}

static uint32_t place_of(const moev_task *task)
{
    uint32_t i = 0;
    while (logged_run->list[i] != task) {
        i++;
    }
    return i;
}

static const moev_task *next_logged(const moev_run *run, void *state, uint32_t hart)
{
    const moev_task *task = moev_next_shared(run, state, hart);
    if (task) {
        log_event('c', place_of(task));
    }
    return task;
}

static void fetch_logged(const void *weights, size_t bytes)
{
    const moev_task *task = &tasks[(const unsigned char *) weights - workspace];
    CHECK(bytes == task->weight_bytes, "fetched %zu bytes", bytes);
    log_event('f', place_of(task));
}

static void run_logged(const moev_block *block, uint32_t hart, void *context)
{
    (void) hart;
    (void) context;
    log_event('r', place_of(block->task));
}

static void test_claims_ahead(void)
{
    static const char *const expected[] = {
        "c0 r0 c1 r1 c2 r2 c3 r3 ",          "c0 c1 f1 r0 c2 f2 r1 c3 f3 r2 r3 ",
        "c0 c1 f1 c2 f2 r0 c3 f3 r1 r2 r3 ", "c0 c1 f1 c2 f2 c3 f3 r0 r1 r2 r3 ",
        "c0 c1 f1 c2 f2 c3 f3 r0 r1 r2 r3 ",
    };
    moev_worker worker = {.fast_bytes = 8 * BLOCK, .fetch = fetch_logged};

    for (uint32_t i = 0; i < TASKS; i++) {
        tasks[i].weights = workspace + i; /* only tells the tasks apart */
    }
    for (uint32_t ahead = 0; ahead < 5; ahead++) {
        moev_schedule schedule = {.blocks_ahead = ahead, .next_task = next_logged};
        moev_run run = make_run(&schedule, &worker, 1);
        run.num_tasks = 4;
        run.run_block = run_logged;
        CHECK(moev_run_init(&run, workspace) == MOEV_OK, "init");

        events[0] = '\0';
        logged_run = &run;
        moev_run_worker(&run, 0);
        CHECK(strcmp(events, expected[ahead]) == 0, "%u ahead: %s", ahead, events);
    }
    make_tasks();
}

/* Writes c for a claimed task, and f<bytes> and r<bytes> for blocks. */
static const moev_task *next_c(const moev_run *run, void *state, uint32_t hart)
{
    const moev_task *task = moev_next_shared(run, state, hart);
    if (task) {
        strcat(events, "c ");
    }
    return task;
}

static const unsigned char *next_fetched;

static void fetch_bytes(const void *weights, size_t bytes)
{
    CHECK(weights == next_fetched, "fetched %td bytes too far",
          (const unsigned char *) weights - next_fetched);
    next_fetched += bytes;
    log_event('f', (uint32_t) bytes);
}

static void run_bytes(const moev_block *block, uint32_t hart, void *context)
{
    size_t *offset = context;
    (void) hart;
    CHECK(block->offset == *offset, "block at %zu instead of %zu", block->offset, *offset);
    *offset =
        block->offset + block->bytes == block->task->weight_bytes ? 0 : *offset + block->bytes;
    log_event('r', (uint32_t) block->bytes);
}

/* How two tasks with weights right after each other are cut. */
static void test_cuts(void)
{
    static const struct {
        size_t weight_bytes, block_bytes;
        uint32_t blocks_ahead;
        const char *expected;
    } cases[] = {
        {640, 640, 0, "c r640 c r640 "},
        {640, 1000, 0, "c r640 c r640 "},
        {640, 639, 0, "c r320 r320 c r320 r320 "},
        {640, 200, 0, "c r192 r192 r128 r128 c r192 r192 r128 r128 "},
        {640, 64, 0,
         "c r64 r64 r64 r64 r64 r64 r64 r64 r64 r64 c r64 r64 r64 r64 r64 r64 r64 r64 "
         "r64 r64 "},
        /* A block of 576 would leave one of 64. Two of 320 share the work better. */
        {640, 576, 0, "c r320 r320 c r320 r320 "},
        /* An odd input at the end. */
        {608, 320, 0, "c r320 r288 c r320 r288 "},
        {608, 320, 1, "c f288 r320 c f320 r288 f288 r320 r288 "},
        {608, 320, 2, "c f288 c f320 r320 f288 r288 r320 r288 "},
        {608, 320, 7, "c f288 c f320 f288 r320 r288 r320 r288 "},
        {0, 64, 1, "c c f0 r0 r0 "},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        moev_task list[2];
        for (size_t t = 0; t < 2; t++) {
            list[t] = (moev_task){.weights = workspace + t * cases[i].weight_bytes,
                                  .weight_bytes = cases[i].weight_bytes,
                                  .cut_bytes = CUT};
        }
        size_t offset = 0;
        static _Alignas(MOEV_WORKSPACE_ALIGN) unsigned char run_workspace[8192];
        moev_worker worker = {.fast_bytes = SIZE_MAX, .fetch = fetch_bytes};
        moev_schedule schedule = {.block_bytes = cases[i].block_bytes,
                                  .blocks_ahead = cases[i].blocks_ahead,
                                  .order = MOEV_ORDER_AS_LISTED,
                                  .next_task = next_c};
        moev_run run = make_run(&schedule, &worker, 1);
        run.tasks = list;
        run.num_tasks = 2;
        run.run_block = run_bytes;
        run.context = &offset;
        CHECK(moev_run_init(&run, run_workspace) == MOEV_OK, "init");
        events[0] = '\0';
        /* The first block is not fetched, because it runs right away. */
        const char *first = strchr(cases[i].expected, 'r') + 1;
        next_fetched = workspace + strtoul(first, NULL, 10);
        if (cases[i].blocks_ahead > 0) {
            moev_run_worker(&run, 0);
            CHECK(next_fetched == workspace + 2 * cases[i].weight_bytes, "not all was fetched");
        } else {
            worker.fetch = NULL;
            moev_run_worker(&run, 0);
        }
        CHECK(strcmp(events, cases[i].expected) == 0, "case %zu: %s", i, events);
        CHECK(moev_run_finish(&run) == MOEV_OK, "finish");
    }
}

/* The blocks of one task on one hart that starts elsewhere, as "offset+bytes". */
static void log_place(const moev_block *block, uint32_t hart, void *context)
{
    size_t *total = context;
    char text[48];
    (void) hart;
    CHECK(block->done == *total, "%zu bytes done instead of %zu", block->done, *total);
    *total += block->bytes;
    snprintf(text, sizeof text, "%zu+%zu ", block->offset, block->bytes);
    strcat(events, text);
}

static void test_starts(void)
{
    static const struct {
        size_t start_apart, weight_bytes, cut_bytes;
        uint32_t hart;
        const char *expected;
    } cases[] = {
        {64, 640, 64, 0, "0+256 256+192 448+192 "},
        {64, 640, 64, 1, "64+192 256+192 448+192 0+64 "},
        {64, 640, 64, 9, "576+64 0+192 192+192 384+192 "},
        {64, 640, 64, 10, "0+256 256+192 448+192 "}, /* once around */
        {64, 640, 64, 63, "192+256 448+192 0+192 "},
        {100, 640, 64, 1, "64+192 256+192 448+192 0+64 "}, /* rounded down */
        {100, 640, 64, 2, "192+256 448+192 0+192 "},
        {640, 640, 64, 3, "0+256 256+192 448+192 "},
        {SIZE_MAX, 640, 64, 1, NULL},
        {64, 600, 64, 1, "64+192 256+192 448+152 0+64 "}, /* an odd end */
        {64, 600, 64, 9, "0+256 256+192 448+152 "},       /* no start in the odd end */
        {64, 200, 0, 1, "0+200 "},                        /* can't be cut */
        {64, 40, 64, 1, "0+40 "},                         /* smaller than a cut */
        {64, 0, 64, 1, "0+0 "},
    };
    static moev_worker workers[MOEV_MAX_WORKERS];
    for (uint32_t h = 0; h < MOEV_MAX_WORKERS; h++) {
        workers[h] = (moev_worker){.fast_bytes = 256};
    }
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        moev_task task = {.weight_bytes = cases[i].weight_bytes, .cut_bytes = cases[i].cut_bytes};
        moev_schedule schedule = {.start_apart = cases[i].start_apart};
        size_t total = 0;
        moev_run run = make_run(&schedule, workers, MOEV_MAX_WORKERS);
        run.tasks = &task;
        run.num_tasks = 1;
        run.run_block = log_place;
        run.context = &total;
        CHECK(moev_run_init(&run, workspace) == MOEV_OK, "init");
        events[0] = '\0';
        moev_run_worker(&run, cases[i].hart);
        CHECK(!cases[i].expected || strcmp(events, cases[i].expected) == 0, "case %zu: %s", i,
              events);
        CHECK(total == cases[i].weight_bytes, "case %zu: %zu bytes", i, total);
        CHECK(moev_run_finish(&run) == MOEV_OK, "finish");
    }
}

static void test_order(void)
{
    /* Work for each task. The last two are down tasks. */
    static const uint32_t work[] = {3, 9, 1, 7, 5, 3, 2, 8};
    static const uint32_t expected[3][8] = {
        [MOEV_ORDER_MIXED] = {1, 2, 3, 5, 4, 0, 7, 6},
        [MOEV_ORDER_LARGEST_FIRST] = {1, 3, 4, 0, 5, 2, 7, 6},
        [MOEV_ORDER_AS_LISTED] = {0, 1, 2, 3, 4, 5, 6, 7},
    };
    moev_task list[8];
    moev_worker worker = {.fast_bytes = BLOCK};

    for (uint32_t i = 0; i < 8; i++) {
        list[i] = (moev_task){
            .stage = i < 6 ? MOEV_GATE_UP : MOEV_DOWN, .tokens = work[i], .weight_bytes = 1};
    }
    for (int order = 0; order < 3; order++) {
        moev_schedule schedule = {.order = (enum moev_order) order};
        moev_run run = make_run(&schedule, &worker, 1);
        run.tasks = list;
        run.num_tasks = 8;
        CHECK(moev_run_init(&run, workspace) == MOEV_OK, "init");
        for (uint32_t i = 0; i < 8; i++) {
            CHECK(run.list[i] == &list[expected[order][i]], "order %d, place %u has task %td",
                  order, i, run.list[i] - list);
        }
    }
}

/* Equal tasks next to each other are sorted as one, which must not show. */
static void test_order_with_equal_tasks(void)
{
    enum { COUNT = 60 };
    moev_task list[COUNT];
    moev_worker worker = {.fast_bytes = BLOCK};
    moev_schedule schedule = {.order = MOEV_ORDER_LARGEST_FIRST};
    uint32_t bits = 1;

    for (int round = 0; round < 50; round++) {
        for (uint32_t i = 0; i < COUNT; i++) {
            bits = bits * 1664525 + 1013904223;
            list[i] = (moev_task){.stage = bits >> 31 ? MOEV_DOWN : MOEV_GATE_UP,
                                  .tokens = 1 + (bits >> 29 & 1),
                                  .weight_bytes = 1 + (bits >> 27 & 1)};
            if (i > 0 && (bits >> 20 & 3)) {
                list[i] = list[i - 1];
            }
        }
        moev_run run = make_run(&schedule, &worker, 1);
        run.tasks = list;
        run.num_tasks = COUNT;
        CHECK(moev_run_init(&run, workspace) == MOEV_OK, "init");

        /* Take the first of the best tasks that are left, again and again. */
        bool taken[COUNT] = {false};
        for (uint32_t place = 0; place < COUNT; place++) {
            uint32_t best = COUNT;
            for (uint32_t i = 0; i < COUNT; i++) {
                if (taken[i]) {
                    continue;
                }
                if (best == COUNT || list[i].stage < list[best].stage ||
                    (list[i].stage == list[best].stage &&
                     list[i].tokens * list[i].weight_bytes >
                         list[best].tokens * list[best].weight_bytes)) {
                    best = i;
                }
            }
            taken[best] = true;
            CHECK(run.list[place] == &list[best], "round %d, place %u has task %td, not %u", round,
                  place, run.list[place] - list, best);
        }
    }
}

/* A task that does not fit is found behind one of the same expert that does. */
static void test_refuses_later_tasks(void)
{
    static const struct {
        size_t weight_bytes;
        size_t cut_bytes;
        moev_status status;
    } cases[] = {
        {BLOCK, 0, MOEV_OK},
        {BLOCK + 1, 0, MOEV_ERR_BLOCK_SIZE},
        {2 * BLOCK, CUT, MOEV_OK},
        {2 * BLOCK, 0, MOEV_ERR_BLOCK_SIZE},
    };
    moev_worker worker = {.fast_bytes = BLOCK};
    moev_schedule schedule = {0};
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        moev_task list[2] = {
            {.tokens = 1, .weight_bytes = BLOCK},
            {.tokens = 1, .weight_bytes = cases[i].weight_bytes, .cut_bytes = cases[i].cut_bytes}};
        for (int same_weights = 0; same_weights < 2; same_weights++) {
            if (same_weights) { /* only the cuts differ */
                list[0].weight_bytes = list[1].weight_bytes;
                list[0].cut_bytes = CUT;
            }
            moev_run run = make_run(&schedule, &worker, 1);
            run.tasks = list;
            run.num_tasks = 2;
            moev_status status = moev_run_init(&run, workspace);
            CHECK(status == cases[i].status, "case %zu: status %d", i, (int) status);
        }
    }
}

static moev_status try_init(moev_schedule schedule, size_t fast_bytes_1)
{
    moev_worker workers[2] = {{.fast_bytes = 8 * BLOCK}, {.fast_bytes = fast_bytes_1}};
    moev_run run = make_run(&schedule, workers, 2);
    return moev_run_init(&run, workspace);
}

static void test_refusals(void)
{
    static const uint64_t nobody_for_expert_3[EXPERTS] = {3, 3, 3, 4, 3}; /* there is no hart 2 */
    static const uint64_t only_hart_0[EXPERTS] = {1, 1, 1, 1, 1};
    moev_schedule one_ahead = {.blocks_ahead = 1};
    moev_schedule fixed_block = {.blocks_ahead = 1, .block_bytes = 2 * BLOCK};

    rules_fixture f;
    rules_masks(&f, nobody_for_expert_3, EXPERTS, false, 2);
    CHECK(try_init(f.schedule, BLOCK) == MOEV_ERR_NO_WORKER, "a task without a hart was accepted");

    /* Tasks that can be cut are, down to the smallest cut. */
    CHECK(try_init((moev_schedule){0}, CUT) == MOEV_OK, "the smallest block");
    CHECK(try_init((moev_schedule){0}, CUT - 1) == MOEV_ERR_BLOCK_SIZE, "less than a cut");
    CHECK(try_init(one_ahead, 2 * CUT - 1) == MOEV_ERR_BLOCK_SIZE, "half is less than a cut");

    /* The largest schedule that fits, then one byte less memory. */
    for (uint32_t i = 0; i < TASKS; i++) {
        tasks[i].cut_bytes = 0;
    }
    CHECK(try_init(one_ahead, 2 * BLOCK) == MOEV_OK, "fits exactly");
    CHECK(try_init(one_ahead, 2 * BLOCK - 1) == MOEV_ERR_BLOCK_SIZE, "weights exceed a block");
    CHECK(try_init(fixed_block, 4 * BLOCK) == MOEV_OK, "fits exactly");
    CHECK(try_init(fixed_block, 4 * BLOCK - 1) == MOEV_ERR_FAST_MEMORY, "blocks do not fit");
    CHECK(try_init((moev_schedule){.block_bytes = SIZE_MAX, .blocks_ahead = 1}, BLOCK) ==
              MOEV_ERR_FAST_MEMORY,
          "huge blocks");
    CHECK(try_init((moev_schedule){.block_bytes = BLOCK - 1}, BLOCK) == MOEV_ERR_BLOCK_SIZE,
          "weights exceed a block");

    /* Weights only have to fit on harts that may run the task. */
    rules_masks(&f, only_hart_0, EXPERTS, false, 2);
    CHECK(try_init(f.schedule, 1) == MOEV_OK, "hart 1 is idle");

    CHECK(try_init((moev_schedule){.blocks_ahead = MOEV_MAX_BLOCKS_AHEAD + 1}, BLOCK) ==
              MOEV_ERR_SCHEDULE,
          "too many blocks ahead");
    CHECK(try_init((moev_schedule){.order = (enum moev_order) 3}, BLOCK) == MOEV_ERR_SCHEDULE,
          "unknown order");

    static moev_worker workers[MOEV_MAX_WORKERS + 1];
    for (uint32_t h = 0; h <= MOEV_MAX_WORKERS; h++) {
        workers[h] = (moev_worker){.fast_bytes = BLOCK};
    }
    moev_schedule schedule = {0};
    moev_run run = make_run(&schedule, workers, MOEV_MAX_WORKERS);
    CHECK(moev_run_init(&run, workspace) == MOEV_OK, "512 workers");
    CHECK(moev_run_init(&run, workspace + 8) == MOEV_ERR_SCHEDULE, "workspace is not aligned");
    run.num_workers++;
    CHECK(moev_run_init(&run, workspace) == MOEV_ERR_SCHEDULE, "513 workers");
    run.num_workers = 0;
    CHECK(moev_run_init(&run, workspace) == MOEV_ERR_SCHEDULE, "no workers");
    run.num_workers = 1;
    run.num_experts = EXPERTS - 1;
    CHECK(moev_run_init(&run, workspace) == MOEV_ERR_SCHEDULE, "unknown expert");
    run.num_experts = EXPERTS;
    tasks[TASKS - 1].stage = (enum moev_stage) 2;
    CHECK(moev_run_init(&run, workspace) == MOEV_ERR_SCHEDULE, "unknown stage");
    make_tasks();
    CHECK(moev_run_init(&run, workspace) == MOEV_OK, "valid again");
}

static void test_no_tasks(void)
{
    moev_worker worker = {.fast_bytes = BLOCK};
    moev_run run = make_run(&moev_default_schedule, &worker, 1);
    run.num_tasks = 0;
    CHECK(moev_run_init(&run, workspace) == MOEV_OK, "init");
    moev_run_worker(&run, 0);
    CHECK(moev_run_finish(&run) == MOEV_OK, "finish");
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    make_tasks();
    test_order();
    test_order_with_equal_tasks();
    test_refuses_later_tasks();
    test_claims_ahead();
    test_cuts();
    test_starts();
    test_refusals();
    test_no_tasks();
    test_exactly_once();
    test_many_small_tasks();
    test_custom_next_task();
    test_broken_next_task();
    return EXIT_SUCCESS;
}
