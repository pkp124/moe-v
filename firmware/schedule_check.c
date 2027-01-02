/* Runs a small two-stage layer with several schedules and compares the results
 * with a plain matrix multiply. The harts share the tasks and the weights, and
 * each uses the kernel for its own vector length. */
#include "baremetal.h"
#include "moev/kernel.h"
#include "moev/panels.h"
#include "moev/schedule.h"
#include "moev_platform.h"
#include "rules_fixture.h"

#include <stdbool.h>
#include <stddef.h>

/* MIDDLE is the output of the first matrix and the input of the second. It is
 * not a multiple of the panel width. */
enum { EXPERTS = 4, MAX_TOKENS = 9, DEPTH = 65, MIDDLE = 150, COLS = 70 };
enum { PANELS_1 = 3, PANELS_2 = 2, TASKS = EXPERTS * (PANELS_1 + PANELS_2) };

static const uint32_t expert_tokens[EXPERTS] = {2, 9, 1, 5};

typedef struct {
    moev_panels_i8 first;  /* gate and up tasks */
    moev_panels_i8 second; /* down tasks */
    uint32_t tokens;
    int8_t inputs[MAX_TOKENS * DEPTH];
    int32_t middle[MAX_TOKENS * MIDDLE];
    int32_t results[MAX_TOKENS * COLS];
    int32_t expected[MAX_TOKENS * COLS];
} expert_data;

static expert_data experts[EXPERTS];
static int8_t packed_1[EXPERTS][PANELS_1 * MOEV_PANEL_COLS * DEPTH];
static int8_t packed_2[EXPERTS][PANELS_2 * MOEV_PANEL_COLS * MIDDLE];

static moev_task tasks[TASKS];
static uint32_t task_panels[TASKS];
static moev_worker workers[MOEV_NUM_HARTS];
static uint32_t tasks_of_hart[MOEV_NUM_HARTS];
static uint32_t blocks_of_hart[MOEV_NUM_HARTS];
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[8192];
static moev_run run;
static bool ready;

static int8_t to_int8(int32_t sum)
{
    return (int8_t) (sum >> 12);
}

static uint32_t next_random(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

static void multiply(const int8_t *weights, size_t cols, size_t depth, const int8_t *x,
                     size_t tokens, int32_t *out)
{
    for (size_t t = 0; t < tokens; t++) {
        for (size_t c = 0; c < cols; c++) {
            int32_t sum = 0;
            for (size_t k = 0; k < depth; k++) {
                sum += x[t * depth + k] * weights[c * depth + k];
            }
            out[t * cols + c] = sum;
        }
    }
}

static bool prepare_expert(uint32_t e, uint32_t *seed)
{
    static int8_t weights_1[MIDDLE * DEPTH];
    static int8_t weights_2[COLS * MIDDLE];
    static int32_t middle[MAX_TOKENS * MIDDLE];
    static int8_t middle_int8[MAX_TOKENS * MIDDLE];
    expert_data *x = &experts[e];

    for (size_t i = 0; i < sizeof weights_1; i++) {
        weights_1[i] = (int8_t) ((int) (next_random(seed) % 255) - 127);
    }
    for (size_t i = 0; i < sizeof weights_2; i++) {
        weights_2[i] = (int8_t) ((int) (next_random(seed) % 255) - 127);
    }
    for (size_t i = 0; i < sizeof x->inputs; i++) {
        x->inputs[i] = (int8_t) (next_random(seed) & 0xff);
    }

    x->tokens = expert_tokens[e];
    multiply(weights_1, MIDDLE, DEPTH, x->inputs, x->tokens, middle);
    for (size_t i = 0; i < x->tokens * MIDDLE; i++) {
        middle_int8[i] = to_int8(middle[i]);
    }
    multiply(weights_2, COLS, MIDDLE, middle_int8, x->tokens, x->expected);

    return moev_panels_i8_pack(weights_1, MIDDLE, DEPTH, packed_1[e], &x->first) == MOEV_OK &&
           moev_panels_i8_pack(weights_2, COLS, MIDDLE, packed_2[e], &x->second) == MOEV_OK;
}

static bool prepare(void)
{
    uint32_t seed = 1;
    uint32_t count = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        if (!prepare_expert(e, &seed)) {
            return false;
        }
        for (uint32_t p = 0; p < PANELS_1 + PANELS_2; p++, count++) {
            bool down = p >= PANELS_1;
            const moev_panels_i8 *w = down ? &experts[e].second : &experts[e].first;
            size_t bytes = MOEV_PANEL_COLS * w->depth;
            task_panels[count] = down ? p - PANELS_1 : p;
            tasks[count] = (moev_task){
                .expert = e,
                .stage = down ? MOEV_DOWN : MOEV_GATE_UP,
                .tokens = experts[e].tokens,
                .weights = w->data + task_panels[count] * bytes,
                .weight_bytes = bytes,
                .cut_bytes = 2 * MOEV_PANEL_COLS,
                .args = &task_panels[count],
            };
        }
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
    }
    return true;
}

static void run_block(const moev_block *block, uint32_t hart, void *context)
{
    (void) context;
    const moev_kernel_i8 *kernel =
        moev_kernel_i8_for_vlen(moev_classes[moev_cores[hart].processor].vlen_bits);
    const moev_task *task = block->task;
    expert_data *x = &experts[task->expert];
    bool down = task->stage == MOEV_DOWN;
    const moev_panels_i8 *w = down ? &x->second : &x->first;
    size_t first_col = *(const uint32_t *) task->args * (size_t) MOEV_PANEL_COLS;
    size_t cols = w->cols - first_col < MOEV_PANEL_COLS ? w->cols - first_col : MOEV_PANEL_COLS;
    size_t first = block->offset / MOEV_PANEL_COLS; /* input */
    size_t depth = block->bytes / MOEV_PANEL_COLS;
    int32_t *out = (down ? x->results : x->middle) + first_col;

    const int8_t *inputs = x->inputs;
    int8_t converted[MAX_TOKENS * MIDDLE];
    if (down) {
        for (size_t i = 0; i < x->tokens * MIDDLE; i++) {
            converted[i] = to_int8(x->middle[i]);
        }
        inputs = converted;
    }
    /* start() has set the sums to zero. */
    kernel->fn((const int8_t *) task->weights + block->offset, cols, depth, inputs + first,
               w->depth, x->tokens, out, w->cols, MOEV_FETCH_FIRST_PASS);

    blocks_of_hart[hart]++;
    tasks_of_hart[hart] += moev_block_is_last(block);
}

/* A schedule of its own: every hart gets the same number of tasks. */
static moev_slice next_equal_split(const moev_run *r, void *state, uint32_t hart)
{
    uint32_t i = ((uint32_t *) state)[hart]++ * r->num_workers + hart;
    return (moev_slice){.task = i < r->num_tasks ? r->list[i] : NULL};
}

static bool start(const moev_schedule *schedule)
{
    for (uint32_t e = 0; e < EXPERTS; e++) {
        for (size_t i = 0; i < MAX_TOKENS * MIDDLE; i++) {
            experts[e].middle[i] = 0;
        }
        for (size_t i = 0; i < MAX_TOKENS * COLS; i++) {
            experts[e].results[i] = 0;
        }
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        tasks_of_hart[h] = 0;
        blocks_of_hart[h] = 0;
    }
    run = (moev_run){
        .schedule = schedule,
        .tasks = tasks,
        .num_tasks = TASKS,
        .num_experts = EXPERTS,
        .workers = workers,
        .num_workers = MOEV_NUM_HARTS,
        .run_block = run_block,
    };
    return moev_run_workspace_bytes(TASKS, EXPERTS, MOEV_NUM_HARTS) <= sizeof workspace &&
           moev_run_init(&run, workspace) == MOEV_OK;
}

static int finish(const char *name)
{
    uint64_t wrong = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        for (size_t i = 0; i < experts[e].tokens * COLS; i++) {
            wrong += experts[e].results[i] != experts[e].expected[i];
        }
    }
    bool once = moev_run_finish(&run) == MOEV_OK;

    print_text(name);
    print_text(once ? ": every task ran once" : ": tasks were SKIPPED or REPEATED");
    print_text(", wrong values: ");
    print_number(wrong);
    print_text(", tasks (blocks) per hart:");
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        print_text(" ");
        print_number(tasks_of_hart[h]);
        print_text(" (");
        print_number(blocks_of_hart[h]);
        print_text(")");
    }
    print_text("\n");
    return wrong != 0 || !once;
}

/* Every hart calls this. */
static int check(uint32_t hart, const char *name, const moev_schedule *schedule)
{
    hart_barrier();
    if (hart == 0) {
        ready = start(schedule);
        if (!ready) {
            print_text(name);
            print_text(": REFUSED\n");
        }
    }
    hart_barrier();
    if (!ready) {
        return 1;
    }
    moev_run_worker(&run, hart);
    hart_barrier();
    return hart == 0 ? finish(name) : 0;
}

int hart_main(uint32_t hart)
{
    /* Expert 1 may only run on the last hart. */
    static uint64_t last_hart_only[EXPERTS] = {~0ull, 1ull << (MOEV_NUM_HARTS - 1), ~0ull, ~0ull};
    static uint32_t positions[MOEV_NUM_HARTS];
    static const moev_schedule nothing_ahead = {.order = MOEV_ORDER_LARGEST_FIRST};
    static rules_fixture with_harts; /* written by hart 0 */
    static const moev_schedule cut = {.blocks_ahead = 1, .block_bytes = 1024};
    static const moev_schedule equal_split = {
        .blocks_ahead = 1, .next_task = next_equal_split, .state = positions};

    int failed = 0;
    if (hart == 0) {
        rules_masks(&with_harts, last_hart_only, EXPERTS, false, MOEV_NUM_HARTS);
    }
    if (hart == 0 && !prepare()) {
        print_text("the weights could not be packed\n");
        failed = 1; /* and carry on, because the other harts wait at the barrier */
    }
    failed |= check(hart, "default schedule", &moev_default_schedule);
    failed |= check(hart, "largest first, nothing ahead", &nothing_ahead);
    failed |= check(hart, "expert 1 on the last hart", &with_harts.schedule);
    failed |= check(hart, "equal split", &equal_split);
    failed |= check(hart, "tasks cut into blocks, one ahead", &cut);
    return failed;
}
