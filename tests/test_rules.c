/* Tests schedules that are written as rules, with threads in place of harts. */
#define _POSIX_C_SOURCE 200809L /* posix_memalign */
#include "rules_fixture.h"
#include "test_support.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <string.h>

enum { EXPERTS = 8, PANELS = 5, TASKS = EXPERTS * 3 * PANELS, BLOCK = 1536, CUT = 128 };
/* Large enough for 3 slices by share_left. The last place for a cut is not at the end. */
enum { WEIGHTS = 3 * MOEV_SMALLEST_SLICE + CUT / 2 };
enum { MANY_HARTS = 600 };
enum { BATCH = 12, LAYER = 1 };

static const uint32_t expert_tokens[EXPERTS] = {3, 40, 1, 12, 7, 12, 2, 23};

static moev_task tasks[TASKS];
static atomic_uint ran_on[TASKS];         /* a bit for each of the first 32 harts */
static atomic_uint started[TASKS];        /* a bit for each slice */
static _Atomic uint64_t left[TASKS];      /* bytes times tokens */
static _Atomic uint64_t gate_up[EXPERTS]; /* the same, for these tasks together */
static moev_worker workers[MANY_HARTS];
static bool yields = true;

static void make_tasks(void)
{
    for (uint32_t i = 0; i < TASKS; i++) {
        uint32_t expert = i / (3 * PANELS);
        uint32_t kind = i / PANELS % 3;
        tasks[i] = (moev_task){.expert = expert,
                               .stage = kind == MOEV_KIND_DOWN ? MOEV_DOWN : MOEV_GATE_UP,
                               .kind = (enum moev_kind) kind,
                               .tokens = expert_tokens[expert],
                               .weight_bytes = kind == MOEV_KIND_DOWN ? WEIGHTS / 2 : WEIGHTS,
                               .cut_bytes = CUT,
                               .cut_tokens = 4};
    }
    for (uint32_t h = 0; h < MANY_HARTS; h++) {
        workers[h] = (moev_worker){.fast_bytes = 8 * BLOCK, .fetch = moev_fetch_to_cache};
    }
}

static void run_block(const moev_block *block, uint32_t hart, void *context)
{
    (void) context;
    const moev_task *task = block->task;
    if (task->stage == MOEV_DOWN) {
        CHECK(atomic_load(&gate_up[task->expert]) == 0, "expert %u is not ready", task->expert);
    }
    if (yields) {
        sched_yield(); /* lets the other harts get ahead */
    }
    if (moev_block_is_last(block)) {
        uint32_t slice = 1u << block->slice.number;
        uint32_t before = atomic_fetch_or(&started[task - tasks], slice);
        CHECK(!(before & slice), "task %td ran twice", task - tasks);
        atomic_fetch_or(&ran_on[task - tasks], 1u << hart % 32);
        uint64_t done = (uint64_t) block->slice_bytes * block->tokens;
        atomic_fetch_sub(&left[task - tasks], done);
        if (task->stage == MOEV_GATE_UP) {
            atomic_fetch_sub(&gate_up[task->expert], done);
        }
    }
}

static moev_run make_run(const moev_schedule *schedule, uint32_t harts)
{
    return (moev_run){.schedule = schedule,
                      .tasks = tasks,
                      .num_tasks = TASKS,
                      .num_experts = EXPERTS,
                      .batch_tokens = BATCH,
                      .layer = LAYER,
                      .workers = workers,
                      .num_workers = harts,
                      .run_block = run_block};
}

/* Exactly the size asked for, so that the address sanitizer sees any overrun. */
static void *new_workspace(const moev_run *run)
{
    void *workspace;
    size_t bytes = moev_run_workspace_bytes(run->num_tasks, run->num_experts, run->num_workers);
    CHECK(posix_memalign(&workspace, MOEV_WORKSPACE_ALIGN, bytes) == 0, "out of memory");
    memset(workspace, 0xa5, bytes);
    return workspace;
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

static moev_status run_threads(const moev_schedule *schedule, uint32_t harts)
{
    static pthread_t threads[MANY_HARTS];
    static thread_args args[MANY_HARTS];
    moev_run run = make_run(schedule, harts);
    void *workspace = new_workspace(&run);
    for (uint32_t i = 0; i < TASKS; i++) {
        atomic_init(&ran_on[i], 0);
        atomic_init(&started[i], 0);
        atomic_init(&left[i], (uint64_t) tasks[i].weight_bytes * tasks[i].tokens);
    }
    for (uint32_t e = 0; e < EXPERTS; e++) {
        atomic_init(&gate_up[e], 2ull * PANELS * WEIGHTS * expert_tokens[e]);
    }
    moev_status status = moev_run_init(&run, workspace);
    if (status == MOEV_OK) {
        for (uint32_t h = 0; h < harts; h++) {
            args[h] = (thread_args){&run, h};
            CHECK(pthread_create(&threads[h], NULL, thread_main, &args[h]) == 0, "thread %u", h);
        }
        for (uint32_t h = 0; h < harts; h++) {
            CHECK(pthread_join(threads[h], NULL) == 0, "thread %u", h);
        }
        status = moev_run_finish(&run);
        for (uint32_t i = 0; i < TASKS && status == MOEV_OK; i++) {
            CHECK(atomic_load(&left[i]) == 0, "task %u was not done once", i);
        }
    }
    free(workspace);
    return status;
}

/* What the rules mean, written again without regard for speed. */
static bool condition_holds(const moev_condition *c, const moev_task *task)
{
    uint64_t total = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        total += expert_tokens[e];
    }
    uint64_t value = c->value;
    uint64_t fact = c->fact == MOEV_FACT_TOKENS         ? task->tokens
                    : c->fact == MOEV_FACT_BATCH_TOKENS ? BATCH
                    : c->fact == MOEV_FACT_EXPERT       ? task->expert
                    : c->fact == MOEV_FACT_LAYER        ? LAYER
                    : c->fact == MOEV_FACT_KIND         ? task->kind
                                                        : 0;
    if (c->fact == MOEV_FACT_LOAD) { /* tokens / (total / experts) against value / 100 */
        fact = (uint64_t) task->tokens * EXPERTS * 100;
        value *= total;
    }
    return c->compare == MOEV_LESS        ? fact < value
           : c->compare == MOEV_AT_MOST   ? fact <= value
           : c->compare == MOEV_EQUAL     ? fact == value
           : c->compare == MOEV_AT_LEAST  ? fact >= value
           : c->compare == MOEV_MORE      ? fact > value
           : c->compare == MOEV_NOT_EQUAL ? fact != value
                                          : fact < 32 && (value >> fact & 1);
}

static uint32_t list_of(const moev_rules *rules, const moev_task *task)
{
    for (uint32_t i = 0;; i++) {
        const moev_list *list = &rules->lists[i];
        bool all = true;
        for (uint32_t c = 0; c < list->num_conditions; c++) {
            all = all && condition_holds(&list->when[c], task);
        }
        if (all) {
            return i;
        }
    }
}

static void check_allowed(const moev_rules *rules, const moev_task *task, uint32_t hart,
                          uint32_t seed)
{
    const moev_hart_rules *h = &rules->harts[hart];
    bool takes = false;
    for (uint32_t t = 0; t < h->num_takes; t++) {
        takes = takes || h->takes[t].list == list_of(rules, task);
    }
    CHECK(takes, "seed %u: hart %u does not take from the list", seed, hart);
    for (uint32_t i = 0; i < rules->num_only; i++) {
        const moev_only *only = &rules->only[i];
        if (!(h->only >> i & 1) ||
            (only->num_conditions > 0 && !condition_holds(only->when, task))) {
            continue;
        }
        CHECK(only->kinds == 0 || (only->kinds >> task->kind & 1), "seed %u: kind %u on hart %u",
              seed, (unsigned) task->kind, hart);
        CHECK(only->num_experts == 0 || (task->expert >= only->first_expert &&
                                         task->expert < only->first_expert + only->num_experts),
              "seed %u: expert %u on hart %u", seed, task->expert, hart);
    }
}

static void test_random_rules(void)
{
    for (uint32_t seed = 0; seed < 200; seed++) {
        for (uint32_t harts = 1; harts <= 4; harts++) {
            rules_fixture f;
            rules_random(&f, seed, harts);
            yields = seed % 10 == 0; /* slow if other programs are running */
            moev_status status = run_threads(&f.schedule, harts);
            CHECK(status == MOEV_OK, "seed %u, %u harts: status %d", seed, harts, (int) status);
            for (uint32_t i = 0; i < TASKS; i++) {
                for (uint32_t h = 0; h < harts; h++) {
                    if (atomic_load(&ran_on[i]) >> h & 1) {
                        check_allowed(&f.rules, &tasks[i], h, seed);
                    }
                }
            }
        }
    }
    yields = true;
}

/* The seven schedules of docs/studies/scheduling. */
enum {
    SHARED_MIXED,
    SHARED_LARGEST_FIRST,
    SAME_EXPERTS,
    SAME_WORK,
    PLANNED,
    OWN_THEN_HELP,
    TWO_ENDS,
    NUM_SCHEDULES
};
enum { STUDY_HARTS = 4 };
static const uint32_t speeds[STUDY_HARTS] = {477, 477, 1091, 1091};

static void as_rules(rules_fixture *f, int which)
{
    rules_simple(f, STUDY_HARTS);
    f->lists[0].order = which == SHARED_LARGEST_FIRST || which == TWO_ENDS
                            ? MOEV_ORDER_LARGEST_FIRST
                            : MOEV_ORDER_MIXED;
    f->lists[0].divide = which == SAME_EXPERTS ? MOEV_DIVIDE_EXPERTS : MOEV_DIVIDE_WORK;
    for (uint32_t h = 0; h < STUDY_HARTS; h++) {
        f->harts[h].speed = which == SAME_WORK ? 1 : speeds[h];
        f->takes[h][0] = (moev_take){
            .part = which >= SAME_EXPERTS && which <= OWN_THEN_HELP ? h : 0,
            .help = which == OWN_THEN_HELP,
            .from_back = which == TWO_ENDS && h < 2,
        };
    }
}

/* The same schedules as in the study, for one hart at a time. */
typedef struct {
    const moev_task *lists[2][STUDY_HARTS][TASKS];
    uint32_t lengths[2][STUDY_HARTS];
    uint32_t taken[2][STUDY_HARTS];
    uint32_t back[2];
    uint32_t stage[STUDY_HARTS];
} study;

static uint64_t work(const moev_task *task)
{
    return (uint64_t) task->tokens * task->weight_bytes;
}

static void plan(study *s, int which)
{
    const moev_task *sorted[TASKS];
    memset(s, 0, sizeof *s);
    for (uint32_t i = 0; i < TASKS; i++) { /* insertion sort, largest first */
        uint32_t place = i;
        for (; place > 0 && work(sorted[place - 1]) < work(&tasks[i]); place--) {
            sorted[place] = sorted[place - 1];
        }
        sorted[place] = &tasks[i];
    }
    bool shared = which <= SHARED_LARGEST_FIRST || which == TWO_ENDS;
    for (uint32_t stage = 0; stage < 2; stage++) {
        uint64_t load[STUDY_HARTS] = {0};
        for (uint32_t i = 0; i < TASKS; i++) {
            if (sorted[i]->stage != stage) {
                continue;
            }
            uint32_t best = which == SAME_EXPERTS ? sorted[i]->expert % STUDY_HARTS : 0;
            for (uint32_t h = 1; h < STUDY_HARTS && !shared && which != SAME_EXPERTS; h++) {
                uint64_t a = which == SAME_WORK ? 1 : speeds[h];
                uint64_t b = which == SAME_WORK ? 1 : speeds[best];
                if ((load[h] + work(sorted[i])) * b < (load[best] + work(sorted[i])) * a) {
                    best = h;
                }
            }
            load[best] += work(sorted[i]);
            s->lists[stage][best][s->lengths[stage][best]++] = sorted[i];
        }
        for (uint32_t h = 0; h < STUDY_HARTS; h++) {
            const moev_task *copy[TASKS];
            uint32_t count = s->lengths[stage][h];
            memcpy(copy, s->lists[stage][h], sizeof copy);
            for (uint32_t i = 0; i < count && which != SHARED_LARGEST_FIRST && which != TWO_ENDS;
                 i++) {
                s->lists[stage][h][i] = copy[i % 2 ? count - 1 - i / 2 : i / 2];
            }
        }
    }
}

static const moev_task *study_next(study *s, int which, uint32_t hart)
{
    for (uint32_t *stage = &s->stage[hart]; *stage < 2; ++*stage) {
        bool shared = which <= SHARED_LARGEST_FIRST || which == TWO_ENDS;
        for (uint32_t i = 0; i < (which == OWN_THEN_HELP ? STUDY_HARTS : 1); i++) {
            uint32_t from = shared ? 0 : (hart + i) % STUDY_HARTS;
            uint32_t length = s->lengths[*stage][from];
            if (s->taken[*stage][from] + s->back[*stage] >= length) {
                continue;
            }
            if (which == TWO_ENDS && hart < 2) {
                return s->lists[*stage][from][length - 1 - s->back[*stage]++];
            }
            return s->lists[*stage][from][s->taken[*stage][from]++];
        }
    }
    return NULL;
}

/* The rules keep equal tasks together when they divide them, so panel numbers differ. */
static bool is_equal(const moev_task *a, const moev_task *b)
{
    return a->expert == b->expert && a->kind == b->kind;
}

static void test_schedules_of_the_study(void)
{
    for (int which = 0; which < NUM_SCHEDULES; which++) {
        static study s;
        rules_fixture f;
        as_rules(&f, which);
        plan(&s, which);
        moev_run run = make_run(&f.schedule, STUDY_HARTS);
        void *workspace = new_workspace(&run);
        CHECK(moev_run_init(&run, workspace) == MOEV_OK, "schedule %d", which);
        uint32_t random = 1;
        uint32_t count = 0;
        for (uint32_t finished = 0; finished != (1u << STUDY_HARTS) - 1;) {
            uint32_t hart = next_random(&random) % STUDY_HARTS;
            const moev_task *wanted = study_next(&s, which, hart);
            const moev_task *task = moev_next_by_rules(&run, NULL, hart).task;
            CHECK(task && wanted ? is_equal(task, wanted) : task == wanted,
                  "schedule %d: call %u, of hart %u", which, count, hart);
            count += task != NULL;
            finished |= task ? 0 : 1u << hart;
        }
        CHECK(count == TASKS, "schedule %d: %u tasks", which, count);
        free(workspace);
        CHECK(run_threads(&f.schedule, STUDY_HARTS) == MOEV_OK, "schedule %d", which);
    }
}

/* One list in mixed order is the built-in schedule. */
static void test_same_as_built_in(void)
{
    rules_fixture f;
    rules_simple(&f, 1);
    f.only[1].num_experts = 3; /* no hart has this limit, so it must not change the order */
    moev_run a = make_run(&f.schedule, 1);
    moev_run b = make_run(&moev_default_schedule, 1);
    void *workspace_a = new_workspace(&a);
    void *workspace_b = new_workspace(&b);
    CHECK(moev_run_init(&a, workspace_a) == MOEV_OK, "rules");
    CHECK(moev_run_init(&b, workspace_b) == MOEV_OK, "built-in");
    for (uint32_t i = 0; i <= TASKS; i++) {
        CHECK(moev_next_by_rules(&a, NULL, 0).task == moev_next_shared(&b, NULL, 0).task, "task %u",
              i);
    }
    free(workspace_a);
    free(workspace_b);
}

/* A limit of a hart that takes nothing from a list must not change its order. */
static void test_limit_elsewhere(void)
{
    rules_fixture f;
    rules_simple(&f, 2);
    f.only[0] = (moev_only){.first_expert = 4, .num_experts = 2};
    f.harts[1].only = 1;
    f.harts[1].num_takes = 0;
    moev_run a = make_run(&f.schedule, 2);
    moev_run b = make_run(&moev_default_schedule, 2);
    void *workspace_a = new_workspace(&a);
    void *workspace_b = new_workspace(&b);
    CHECK(moev_run_init(&a, workspace_a) == MOEV_OK, "rules");
    CHECK(moev_run_init(&b, workspace_b) == MOEV_OK, "built-in");
    for (uint32_t i = 0; i <= TASKS; i++) {
        CHECK(moev_next_by_rules(&a, NULL, 0).task == moev_next_shared(&b, NULL, 0).task, "task %u",
              i);
    }
    free(workspace_a);
    free(workspace_b);
}

enum { RACE_HARTS = 4, RACE_ROUNDS = 4000 };
static pthread_barrier_t race_start;
static moev_run race_run;
static atomic_uint claims[TASKS];

static void *claim_all(void *hart)
{
    for (uint32_t round = 0; round < RACE_ROUNDS; round++) {
        pthread_barrier_wait(&race_start);
        const moev_task *task;
        while ((task = moev_next_by_rules(&race_run, NULL, *(uint32_t *) hart).task)) {
            atomic_fetch_add_explicit(&claims[task - tasks], 1, memory_order_relaxed);
        }
        pthread_barrier_wait(&race_start);
    }
    return NULL;
}

/* Harts do nothing but take tasks from both ends of one list, to find tasks that are
 * handed out twice or never. */
static void test_races(void)
{
    rules_fixture f;
    rules_simple(&f, RACE_HARTS);
    f.takes[1][0].from_back = f.takes[3][0].from_back = true;
    race_run = make_run(&f.schedule, RACE_HARTS);
    void *workspace = new_workspace(&race_run);
    CHECK(pthread_barrier_init(&race_start, NULL, RACE_HARTS + 1) == 0, "barrier");
    pthread_t threads[RACE_HARTS];
    uint32_t numbers[RACE_HARTS];
    for (uint32_t h = 0; h < RACE_HARTS; h++) {
        numbers[h] = h;
        CHECK(pthread_create(&threads[h], NULL, claim_all, &numbers[h]) == 0, "thread %u", h);
    }
    for (uint32_t round = 0; round < RACE_ROUNDS; round++) {
        CHECK(moev_run_init(&race_run, workspace) == MOEV_OK, "round %u", round);
        pthread_barrier_wait(&race_start);
        pthread_barrier_wait(&race_start);
        for (uint32_t i = 0; i < TASKS; i++) {
            uint32_t count = atomic_exchange(&claims[i], 0);
            CHECK(count == 1, "round %u: task %u was handed out %u times", round, i, count);
        }
    }
    for (uint32_t h = 0; h < RACE_HARTS; h++) {
        CHECK(pthread_join(threads[h], NULL) == 0, "thread %u", h);
    }
    pthread_barrier_destroy(&race_start);
    free(workspace);
}

static void test_one_kind(void)
{
    enum { HARTS = 4, TOKENS = 10 };
    rules_fixture f;
    rules_simple(&f, HARTS);
    f.only[0].kinds = 1u << MOEV_KIND_DOWN;
    f.only[1].kinds = 1u << MOEV_KIND_SHARES;
    f.harts[1].only = 1;
    f.harts[2].only = 2;
    CHECK(run_threads(&f.schedule, HARTS) == MOEV_OK, "one kind");
    for (uint32_t i = 0; i < TASKS; i++) {
        uint32_t harts = atomic_load(&ran_on[i]);
        CHECK(!(harts & 4) && (!(harts & 2) || tasks[i].kind == MOEV_KIND_DOWN),
              "task %u on harts %x", i, harts);
    }
    CHECK(!moev_may_do(&f.schedule, 1, MOEV_KIND_HEADS), "heads");
    CHECK(moev_may_do(&f.schedule, 1, MOEV_KIND_DOWN), "down");
    CHECK(moev_may_do(&f.schedule, 3, MOEV_KIND_HEADS), "no limit");
    static const moev_share wanted[HARTS] = {{0, 3}, {0, 0}, {3, 6}, {6, 10}};
    for (uint32_t h = 0; h < HARTS; h++) {
        moev_share share = moev_share_of(&f.schedule, HARTS, h, TOKENS);
        CHECK(share.begin == wanted[h].begin && share.end == wanted[h].end, "hart %u: %zu to %zu",
              h, share.begin, share.end);
    }
}

/* Two harts share a part, and don't help the other two. */
static void test_parts(void)
{
    rules_fixture f;
    rules_simple(&f, 4);
    f.lists[0].divide = MOEV_DIVIDE_EXPERTS;
    f.takes[2][0].part = f.takes[3][0].part = 1;
    CHECK(run_threads(&f.schedule, 4) == MOEV_OK, "parts");
    for (uint32_t i = 0; i < TASKS; i++) {
        uint32_t hart = (uint32_t) __builtin_ctz(atomic_load(&ran_on[i]));
        CHECK(hart / 2 == tasks[i].expert % 2, "expert %u on hart %u", tasks[i].expert, hart);
    }
}

/* Two memories, with the experts dealt out between them. Hart h takes busy tasks and then
 * others from its own memory, and only then helps, again with busy tasks first. */
static void test_near_then_busy(void)
{
    enum { HARTS = 2, BUSY = 12 };
    rules_fixture f;
    rules_simple(&f, HARTS);
    f.rules.num_lists = 2;
    f.conditions[0][0] = (moev_condition){MOEV_FACT_TOKENS, MOEV_AT_LEAST, BUSY};
    f.lists[0].num_conditions = 1;
    f.lists[0].divide = f.lists[1].divide = MOEV_DIVIDE_EXPERTS;
    for (uint32_t h = 0; h < HARTS; h++) {
        for (uint32_t t = 0; t < 4; t++) {
            f.takes[h][t] = (moev_take){.list = t % 2, .part = h, .help = t >= 2};
        }
        f.harts[h].num_takes = 4;
    }
    for (uint32_t hart = 0; hart < HARTS; hart++) { /* alone, so it does everything */
        moev_run run = make_run(&f.schedule, HARTS);
        void *workspace = new_workspace(&run);
        CHECK(moev_run_init(&run, workspace) == MOEV_OK, "init");
        uint32_t before = 0;
        for (uint32_t i = 0; i < TASKS; i++) {
            const moev_task *task = moev_next_by_rules(&run, NULL, hart).task;
            CHECK(task, "hart %u: task %u", hart, i);
            bool is_down = task->stage == MOEV_DOWN;
            bool is_far = task->expert % HARTS != hart;
            uint32_t place = is_down * 4u + is_far * 2u + (task->tokens < BUSY);
            CHECK(place >= before, "hart %u: task %u comes too late", hart, i);
            before = place;
        }
        CHECK(!moev_next_by_rules(&run, NULL, hart).task, "hart %u: too many tasks", hart);
        free(workspace);
    }
    CHECK(run_threads(&f.schedule, HARTS) == MOEV_OK, "near, then busy");
}

static void test_many_workers(void)
{
    static moev_hart_rules harts[MANY_HARTS];
    static moev_take takes[MANY_HARTS];
    moev_list list = {.order = MOEV_ORDER_MIXED};
    for (uint32_t h = 0; h < MANY_HARTS; h++) {
        harts[h] = (moev_hart_rules){.takes = &takes[h], .num_takes = 1};
    }
    moev_rules rules = {.lists = &list, .num_lists = 1, .harts = harts, .num_harts = MANY_HARTS};
    moev_schedule schedule = {.rules = &rules};
    for (uint32_t per = 1; per <= MANY_HARTS; per *= 8) { /* harts for each part */
        for (uint32_t h = 0; h < MANY_HARTS; h++) {
            takes[h] = (moev_take){.part = h / per, .help = true};
        }
        CHECK(run_threads(&schedule, MANY_HARTS) == MOEV_OK, "per %u", per);
    }
    CHECK(run_threads(&moev_default_schedule, MANY_HARTS) == MOEV_OK, "built-in");
}

/* Plays one hart after another, and compares the slices of each task with what the work
 * that is left asks for. Every owner has the experts with the same remainder. */
static void check_slices(const moev_list *list, uint32_t per_owner, uint32_t helper)
{
    enum { HARTS = 4 };
    rules_fixture f;
    rules_simple(&f, HARTS);
    f.lists[0] = *list;
    f.lists[0].divide = MOEV_DIVIDE_EXPERTS;
    for (uint32_t h = 0; h < HARTS; h++) {
        f.takes[h][0].part = h / per_owner;
        f.takes[h][0].help = h == helper;
    }
    moev_run run = make_run(&f.schedule, HARTS);
    void *workspace = new_workspace(&run);
    CHECK(moev_run_init(&run, workspace) == MOEV_OK, "slices");

    const uint32_t owners = HARTS / per_owner;
    uint64_t rest[2][HARTS] = {{0}};
    for (uint32_t i = 0; i < TASKS; i++) {
        rest[tasks[i].stage][tasks[i].expert % owners] += work(&tasks[i]);
    }
    uint32_t seen = 0;
    for (uint32_t o = 0; o < owners; o++) {
        for (moev_slice s; (s = moev_next_by_rules(&run, NULL, o * per_owner)).task;) {
            const moev_task *task = s.task;
            CHECK(task->expert % owners == o || o * per_owner == helper, "another owner");
            uint64_t *now = &rest[task->stage][task->expert % owners];
            uint32_t most = list->by_tokens ? (task->tokens + 3) / 4
                            : list->slices  ? (uint32_t) task->weight_bytes / CUT
                                            : (uint32_t) task->weight_bytes / MOEV_SMALLEST_SLICE;
            most = most > MOEV_MAX_SLICES ? MOEV_MAX_SLICES : most;
            bool alone = per_owner == 1 && (helper >= HARTS || helper == task->expert % owners);
            uint32_t wanted = 1;
            while (wanted < most &&
                   (list->slices ? wanted < list->slices
                                 : list->share_left && !alone &&
                                       (double) work(task) / wanted >
                                           (double) list->share_left / 100 * (double) *now /
                                               per_owner * (1 + 1e-12))) {
                wanted++;
            }
            CHECK(s.count == wanted, "%u slices instead of %u, with %u per owner", s.count, wanted,
                  per_owner);
            CHECK(s.by_tokens == list->by_tokens, "the other kind of slice");
            for (uint32_t i = 1; i < s.count; i++) { /* one after another */
                moev_slice next = moev_next_by_rules(&run, NULL, o * per_owner);
                CHECK(next.task == task && next.number == i && next.count == s.count, "slice %u",
                      i);
            }
            CHECK(s.number == 0, "starts with slice %u", s.number);
            *now -= work(task);
            seen++;
        }
    }
    CHECK(seen == TASKS, "%u tasks", seen);
    free(workspace);
}

static void test_slices(void)
{
    static const uint32_t shares[] = {1, 25, 50, 100, 400, 10000};
    for (uint32_t i = 0; i < 2 * 3 * 3 * 3; i++) {
        moev_list list = {.by_tokens = i % 2, .order = (enum moev_order)(i / 2 % 3)};
        uint32_t per_owner = 1u << i / 6 % 3;
        uint32_t helper = i / 18 == 0 ? UINT32_MAX : i / 18 == 1 ? 0 : 2;
        check_slices(&list, per_owner, helper);
        for (uint32_t n = 1; n <= MOEV_MAX_SLICES; n++) {
            list.slices = n;
            check_slices(&list, per_owner, helper);
        }
        list.slices = 0;
        for (uint32_t n = 0; n < sizeof shares / sizeof shares[0]; n++) {
            list.share_left = shares[n];
            check_slices(&list, per_owner, helper);
        }
    }
}

/* A next_task that cuts every task in three, and can make a mistake. */
enum {
    NO_MISTAKE,
    REPEATS,
    SKIPS,
    MIXES,
    TOO_MANY,
    NO_SUCH_SLICE,
    NO_SUCH_GATE_SLICE,
    NUM_MISTAKES
};
typedef struct {
    atomic_uint next;
    int mistake;
} cutter;

static moev_slice next_third(const moev_run *run, void *state, uint32_t hart)
{
    cutter *c = state;
    (void) hart;
    const uint32_t last = 3 * TASKS - 1; /* of a down task, so that nobody waits for it */
    uint32_t i = atomic_fetch_add(&c->next, 1);
    if (i == 0 && c->mistake == NO_SUCH_GATE_SLICE) { /* the down tasks of its expert wait */
        return (moev_slice){.task = run->list[0], .number = 5, .count = 3};
    }
    if (i > last || (i == last && c->mistake == SKIPS)) {
        return (moev_slice){0};
    }
    moev_slice slice = {.task = run->list[i / 3], .number = i % 3, .count = 3};
    if (i == last) {
        slice.number = c->mistake == REPEATS ? 1 : c->mistake == NO_SUCH_SLICE ? 3 : 2;
        slice.count = c->mistake == MIXES ? 4 : c->mistake == TOO_MANY ? 17 : 3;
    }
    return slice;
}

static void test_slices_from_function(void)
{
    for (int mistake = 0; mistake < NUM_MISTAKES; mistake++) {
        cutter c = {.mistake = mistake};
        moev_schedule schedule = {.next_task = next_third, .state = &c};
        moev_status status = run_threads(&schedule, 3);
        CHECK(status == (mistake ? MOEV_ERR_TASKS : MOEV_OK), "mistake %d: status %d", mistake,
              (int) status);
    }
}

static void test_refusals(void)
{
#define REFUSED(change, wanted)                                                                    \
    do {                                                                                           \
        rules_fixture f;                                                                           \
        rules_simple(&f, 2);                                                                       \
        change;                                                                                    \
        moev_status status = run_threads(&f.schedule, 2);                                          \
        CHECK(status == (wanted), "%s: status %d", #change, (int) status);                         \
    } while (0)
    REFUSED((void) 0, MOEV_OK);
    REFUSED(f.rules.num_harts = 3, MOEV_ERR_SCHEDULE);
    REFUSED(f.rules.num_harts = 1, MOEV_ERR_SCHEDULE);
    REFUSED(f.rules.num_lists = 0, MOEV_ERR_SCHEDULE);
    REFUSED(f.rules.num_lists = 2, MOEV_ERR_SCHEDULE);         /* the second can't be reached */
    REFUSED(f.lists[0].num_conditions = 1, MOEV_ERR_SCHEDULE); /* a task may have no list */
    REFUSED(f.lists[0].order = (enum moev_order) 3, MOEV_ERR_SCHEDULE);
    REFUSED(f.lists[0].divide = MOEV_NUM_DIVIDES, MOEV_ERR_SCHEDULE);
    REFUSED((f.rules.num_lists = 2, f.lists[0].num_conditions = 1,
             f.conditions[0][0].fact = MOEV_NUM_FACTS),
            MOEV_ERR_SCHEDULE);
    REFUSED((f.rules.num_lists = 2, f.lists[0].num_conditions = 1,
             f.conditions[0][0].compare = MOEV_NUM_COMPARES),
            MOEV_ERR_SCHEDULE);
    REFUSED((f.rules.num_lists = 2, f.lists[0].num_conditions = 1,
             f.conditions[0][0] = (moev_condition){MOEV_FACT_LOAD, MOEV_ONE_OF, 1}),
            MOEV_ERR_SCHEDULE);
    REFUSED(f.takes[1][0].list = 1, MOEV_ERR_SCHEDULE);
    REFUSED(f.lists[0].slices = MOEV_MAX_SLICES + 1, MOEV_ERR_SCHEDULE);
    REFUSED(f.lists[0].slices = f.lists[0].share_left = 2, MOEV_ERR_SCHEDULE);
    REFUSED(f.lists[0].share_left = 10001, MOEV_ERR_SCHEDULE);
    REFUSED(f.harts[1].only = 1u << RULES_ONLY, MOEV_ERR_SCHEDULE);
    REFUSED((f.only[0].when = f.conditions[0], f.only[0].num_conditions = 1,
             f.conditions[0][0].fact = MOEV_NUM_FACTS),
            MOEV_ERR_SCHEDULE);
    REFUSED(f.rules.num_only = MOEV_MAX_ONLY + 1, MOEV_ERR_SCHEDULE);
    REFUSED(f.only[3].kinds = 1u << MOEV_NUM_KINDS, MOEV_ERR_SCHEDULE);
    REFUSED(f.takes[1][0].part = 2, MOEV_ERR_SCHEDULE);
    /* Two different parts of one list. */
    REFUSED((f.takes[1][1].part = 1, f.harts[1].num_takes = 2), MOEV_ERR_SCHEDULE);
    REFUSED(f.harts[1].speed = 65536, MOEV_ERR_SCHEDULE);
    REFUSED(f.harts[1].blocks_ahead = MOEV_MAX_BLOCKS_AHEAD + 1, MOEV_ERR_SCHEDULE);
    REFUSED(f.harts[1].block_bytes = 8 * BLOCK + 1, MOEV_ERR_FAST_MEMORY);
    REFUSED(f.harts[1].block_bytes = CUT - 1, MOEV_ERR_BLOCK_SIZE);
    /* Nobody for the heads, for the shares, for a list, and for one expert. */
    REFUSED((f.only[0].kinds = ~(1u << MOEV_KIND_HEADS) & ((1u << MOEV_NUM_KINDS) - 1),
             f.harts[0].only = f.harts[1].only = 1),
            MOEV_ERR_NO_WORKER);
    REFUSED((f.only[0].kinds = ~(1u << MOEV_KIND_SHARES) & ((1u << MOEV_NUM_KINDS) - 1),
             f.harts[0].only = f.harts[1].only = 1),
            MOEV_ERR_NO_WORKER);
    REFUSED(f.harts[0].num_takes = f.harts[1].num_takes = 0, MOEV_ERR_NO_WORKER);
    REFUSED((f.only[0].num_experts = EXPERTS - 1, f.harts[0].only = f.harts[1].only = 1),
            MOEV_ERR_NO_WORKER);
    /* A hart that takes nothing is fine. */
    REFUSED(f.harts[1].num_takes = 0, MOEV_OK);
#undef REFUSED
}

int main(void)
{
    make_tasks();
    test_same_as_built_in();
    test_schedules_of_the_study();
    test_random_rules();
    test_slices();
    test_slices_from_function();
    test_limit_elsewhere();
    test_races();
    test_one_kind();
    test_parts();
    test_near_then_busy();
    test_refusals();
    test_many_workers();
    return EXIT_SUCCESS;
}
