#include "moev/moe.h"

#include "float_math.h"
#include "moev/matmul.h"

#include <stdatomic.h>
#include <stdbool.h>

/* Tokens given to a kernel at a time. The most that any kernel takes at once. */
enum { BATCH = 8 };

/* What a task multiplies. */
typedef struct {
    enum { GATE, UP, DOWN } matrix;
    uint32_t panel;
} task_args;

/* A row is one token in one expert. The rows of an expert are next to each
 * other, in token order. */
struct moev_moe_state {
    moev_run run;
    atomic_uint out_of_range; /* set by any hart that finds an overflow */

    int8_t *inputs;      /* [token][width] */
    float *input_scales; /* [token] */

    uint32_t *chosen;     /* [token][experts_per_token], lowest expert first */
    float *scores;        /* the same shape */
    uint32_t *chosen_row; /* the same shape */

    uint32_t *first_row;     /* [expert], and the total at the end */
    uint32_t *row_token;     /* [row] */
    atomic_uint *unfinished; /* [expert]: gate and up tasks still to finish */

    float *gate;          /* [row][hidden], after silu */
    float *up;            /* [row][hidden] */
    int8_t *middle;       /* [row][hidden]: gate * up in int8 */
    float *middle_scales; /* [row] */
    float *down;          /* [row][width] */

    moev_task *tasks;
    task_args *args;
    int8_t *gathered; /* [hart][BATCH][width] */
    int32_t *sums;    /* [hart][token][MOEV_PANEL_COLS], for the task that a hart works on */
    float *softmax;   /* [hart][expert] */
    void *run_workspace;
};

/* Tasks if every expert gets a token, which is the most there can be. */
static size_t max_tasks(const moev_moe *layer)
{
    return layer->num_experts *
           (2 * moev_panel_count(layer->hidden) + moev_panel_count(layer->width));
}

/* Gives out the next `bytes` of the workspace, or only counts them if `base` is
 * NULL. Every piece starts on its own cache line. */
static void *place(char *base, size_t *used, size_t bytes)
{
    void *piece = base ? base + *used : NULL;
    *used += (bytes + MOEV_WORKSPACE_ALIGN - 1) / MOEV_WORKSPACE_ALIGN * MOEV_WORKSPACE_ALIGN;
    return piece;
}

/* Divides the workspace, and returns its size. */
static size_t lay_out(struct moev_moe_state *s, char *base, const moev_moe *layer, size_t tokens,
                      uint32_t num_workers)
{
    size_t rows = tokens * layer->experts_per_token;
    size_t tasks = max_tasks(layer);
    size_t used = 0;

    place(base, &used, sizeof *s);
    s->inputs = place(base, &used, tokens * layer->width);
    s->input_scales = place(base, &used, tokens * sizeof(float));
    s->chosen = place(base, &used, rows * sizeof(uint32_t));
    s->scores = place(base, &used, rows * sizeof(float));
    s->chosen_row = place(base, &used, rows * sizeof(uint32_t));
    s->first_row = place(base, &used, ((size_t) layer->num_experts + 1) * sizeof(uint32_t));
    s->row_token = place(base, &used, rows * sizeof(uint32_t));
    s->unfinished = place(base, &used, layer->num_experts * sizeof(atomic_uint));
    s->gate = place(base, &used, rows * layer->hidden * sizeof(float));
    s->up = place(base, &used, rows * layer->hidden * sizeof(float));
    s->middle = place(base, &used, rows * layer->hidden);
    s->middle_scales = place(base, &used, rows * sizeof(float));
    s->down = place(base, &used, rows * layer->width * sizeof(float));
    s->tasks = place(base, &used, tasks * sizeof(moev_task));
    s->args = place(base, &used, tasks * sizeof(task_args));
    s->gathered = place(base, &used, num_workers * BATCH * layer->width);
    s->sums = place(base, &used, num_workers * tokens * MOEV_PANEL_COLS * sizeof(int32_t));
    s->softmax = place(base, &used, (size_t) num_workers * layer->num_experts * sizeof(float));
    s->run_workspace = place(
        base, &used, moev_run_workspace_bytes((uint32_t) tasks, layer->num_experts, num_workers));
    return used;
}

size_t moev_moe_workspace_bytes(const moev_moe *layer, uint32_t tokens, uint32_t num_workers)
{
    struct moev_moe_state unused;
    return lay_out(&unused, NULL, layer, tokens, num_workers);
}

static bool has_shape(const moev_linear_i8 *m, size_t depth, size_t cols)
{
    return m->weights.depth == depth && m->weights.cols == cols && depth <= MOEV_MAX_DEPTH;
}

static moev_status check(const moev_moe_pass *pass)
{
    const moev_moe *layer = pass->layer;
    if ((uintptr_t) pass->workspace % MOEV_WORKSPACE_ALIGN) {
        return MOEV_ERR_SCHEDULE;
    }
    if (layer->width == 0 || layer->hidden == 0 || layer->experts_per_token == 0 ||
        layer->experts_per_token > layer->num_experts || max_tasks(layer) > UINT32_MAX ||
        (uint64_t) pass->tokens * layer->experts_per_token > UINT32_MAX) {
        return MOEV_ERR_SHAPE;
    }
    for (uint32_t e = 0; e < layer->num_experts; e++) {
        const moev_expert *expert = &layer->experts[e];
        if (!has_shape(&expert->gate, layer->width, layer->hidden) ||
            !has_shape(&expert->up, layer->width, layer->hidden) ||
            !has_shape(&expert->down, layer->hidden, layer->width)) {
            return MOEV_ERR_SHAPE;
        }
    }
    return MOEV_OK;
}

/* False if any value is infinite or not a number. The run then ends with
 * MOEV_ERR_RANGE. */
static bool check_range(struct moev_moe_state *s, const float *x, size_t count)
{
    float zero = 0.0f;
    for (size_t i = 0; i < count; i++) {
        zero += x[i] * 0.0f; /* infinity * 0 is not a number */
    }
    if (zero == 0.0f) {
        return true;
    }
    atomic_store_explicit(&s->out_of_range, 1, memory_order_relaxed);
    return false;
}

/* Turns a row into int8 and returns its scale. */
static float quantize(struct moev_moe_state *s, const float *x, size_t count, int8_t *out)
{
    bool in_range = check_range(s, x, count);
    float largest = 0.0f;
    for (size_t i = 0; i < count; i++) {
        float size = x[i] < 0.0f ? -x[i] : x[i];
        largest = size > largest ? size : largest;
    }
    /* Below this limit 127 / largest could overflow. */
    if (!in_range || largest < 1e-36f) {
        for (size_t i = 0; i < count; i++) {
            out[i] = 0;
        }
        return 0.0f;
    }
    float inverse = 127.0f / largest;
    for (size_t i = 0; i < count; i++) {
        out[i] = (int8_t) moev_round(x[i] * inverse);
    }
    return largest / 127.0f;
}

/* Finds the experts with the highest scores. Between equal scores, the expert
 * with the lower number wins. */
static void choose_experts(struct moev_moe_state *s, const moev_moe *layer, const float *x,
                           float *softmax, uint32_t *chosen, float *scores)
{
    float largest = 0.0f;
    for (uint32_t e = 0; e < layer->num_experts; e++) {
        const float *weights = layer->router + e * layer->width;
        float sum = 0.0f;
        for (size_t i = 0; i < layer->width; i++) {
            sum += weights[i] * x[i];
        }
        softmax[e] = sum;
        largest = e == 0 || sum > largest ? sum : largest;
    }
    check_range(s, softmax, layer->num_experts);
    float total = 0.0f;
    for (uint32_t e = 0; e < layer->num_experts; e++) {
        softmax[e] = moev_expf(softmax[e] - largest);
        total += softmax[e];
    }

    /* `chosen` is kept with the highest score first while experts are added. */
    uint32_t count = 0;
    for (uint32_t e = 0; e < layer->num_experts; e++) {
        uint32_t place = count;
        while (place > 0 && softmax[e] > softmax[chosen[place - 1]]) {
            place--;
        }
        if (place == layer->experts_per_token) {
            continue;
        }
        count += count < layer->experts_per_token;
        for (uint32_t i = count - 1; i > place; i--) {
            chosen[i] = chosen[i - 1];
        }
        chosen[place] = e;
    }

    /* Results are added lowest expert first. */
    for (uint32_t i = 1; i < count; i++) {
        uint32_t expert = chosen[i];
        uint32_t place = i;
        for (; place > 0 && chosen[place - 1] > expert; place--) {
            chosen[place] = chosen[place - 1];
        }
        chosen[place] = expert;
    }
    for (uint32_t i = 0; i < count; i++) {
        scores[i] = softmax[chosen[i]] / total;
    }
}

/* The first token of a hart's share. */
static uint32_t share_begin(const moev_moe_pass *pass, uint32_t hart)
{
    return (uint32_t) ((uint64_t) pass->tokens * hart / pass->num_workers);
}

static void route(const moev_moe_pass *pass, uint32_t hart)
{
    const moev_moe *layer = pass->layer;
    struct moev_moe_state *s = pass->state;

    for (size_t t = share_begin(pass, hart); t < share_begin(pass, hart + 1); t++) {
        const float *x = pass->x + t * layer->width;
        size_t first = t * layer->experts_per_token;
        s->input_scales[t] = quantize(s, x, layer->width, s->inputs + t * layer->width);
        choose_experts(s, layer, x, s->softmax + (size_t) hart * layer->num_experts,
                       s->chosen + first, s->scores + first);
    }
}

static uint32_t add_tasks(struct moev_moe_state *s, uint32_t count, uint32_t expert,
                          const moev_linear_i8 *m, task_args args)
{
    size_t bytes = m->weights.depth * MOEV_PANEL_COLS;
    size_t panels = moev_panel_count(m->weights.cols);
    for (args.panel = 0; args.panel < panels; args.panel++, count++) {
        s->args[count] = args;
        s->tasks[count] = (moev_task){
            .expert = expert,
            .stage = args.matrix == DOWN ? MOEV_DOWN : MOEV_GATE_UP,
            .tokens = s->first_row[expert + 1] - s->first_row[expert],
            .weight_bytes = bytes,
            .cut_bytes = 2 * MOEV_PANEL_COLS, /* kernels take inputs in pairs */
            .weights = m->weights.data + args.panel * bytes,
            .args = &s->args[count],
        };
    }
    return count;
}

/* Multiplies gate and up, and quantizes the result. */
static void run_middle(const moev_moe_pass *pass, uint32_t expert)
{
    const size_t hidden = pass->layer->hidden;
    struct moev_moe_state *s = pass->state;
    for (size_t row = s->first_row[expert]; row < s->first_row[expert + 1]; row++) {
        float *gate = s->gate + row * hidden;
        const float *up = s->up + row * hidden;
        for (size_t i = 0; i < hidden; i++) {
            gate[i] *= up[i];
        }
        s->middle_scales[row] = quantize(s, gate, hidden, s->middle + row * hidden);
    }
}

/* Adds the products of one block to the sums of its task. */
static void multiply(const moev_moe_pass *pass, const moev_block *block, size_t cols, uint32_t hart,
                     int32_t *sums)
{
    const size_t width = pass->layer->width;
    const size_t hidden = pass->layer->hidden;
    struct moev_moe_state *s = pass->state;
    const moev_kernel_i8 *kernel = moev_kernel_i8_for_vlen(moev_hart_vlen());
    const int8_t *weights = (const int8_t *) block->task->weights + block->offset;
    const size_t first = block->offset / MOEV_PANEL_COLS; /* input */
    const size_t depth = block->bytes / MOEV_PANEL_COLS;
    int8_t *gathered = s->gathered + hart * BATCH * width;
    const uint32_t *token = s->row_token + s->first_row[block->task->expert];

    for (size_t row = 0; row < block->task->tokens; row += BATCH) {
        size_t left = block->task->tokens - row;
        size_t count = left < BATCH ? left : BATCH;
        const int8_t *x = gathered;
        size_t stride = depth;
        if (block->task->stage == MOEV_DOWN) {
            x = s->middle + (s->first_row[block->task->expert] + row) * hidden + first;
            stride = hidden;
        } else {
            for (size_t i = 0; i < count; i++) {
                __builtin_memcpy(gathered + i * depth, s->inputs + token[row + i] * width + first,
                                 depth);
            }
        }
        /* The runtime makes blocks that fit in L1, so later batches find the
         * weights there. */
        kernel->fn(weights, cols, depth, x, stride, count, sums + row * MOEV_PANEL_COLS,
                   MOEV_PANEL_COLS, row == 0 ? MOEV_FETCH_FIRST_PASS : MOEV_FETCH_NONE);
    }
}

/* Turns the sums of a task into its results. */
static void finish(const moev_moe_pass *pass, const moev_task *task, size_t cols,
                   const int32_t *sums)
{
    const moev_moe *layer = pass->layer;
    const moev_expert *expert = &layer->experts[task->expert];
    struct moev_moe_state *s = pass->state;
    const task_args *args = task->args;
    const size_t first_col = (size_t) args->panel * MOEV_PANEL_COLS;
    const moev_linear_i8 *m = args->matrix == GATE ? &expert->gate
                              : args->matrix == UP ? &expert->up
                                                   : &expert->down;
    float *out = args->matrix == GATE ? s->gate : args->matrix == UP ? s->up : s->down;

    for (size_t i = 0; i < task->tokens; i++) {
        size_t row = s->first_row[task->expert] + i;
        float input_scale =
            args->matrix == DOWN ? s->middle_scales[row] : s->input_scales[s->row_token[row]];
        float *dst = out + row * m->weights.cols + first_col;
        for (size_t c = 0; c < cols; c++) {
            float value =
                (float) sums[i * MOEV_PANEL_COLS + c] * (input_scale * m->scales[first_col + c]);
            dst[c] = args->matrix == GATE ? moev_silu(value) : value;
        }
    }
}

static void run_block(const moev_block *block, uint32_t hart, void *context)
{
    const moev_moe_pass *pass = context;
    struct moev_moe_state *s = pass->state;
    const moev_task *task = block->task;
    const task_args *args = task->args;
    size_t left = (args->matrix == DOWN ? pass->layer->width : pass->layer->hidden) -
                  (size_t) args->panel * MOEV_PANEL_COLS;
    size_t cols = left < MOEV_PANEL_COLS ? left : MOEV_PANEL_COLS;
    int32_t *sums = s->sums + (size_t) hart * pass->tokens * MOEV_PANEL_COLS;

    if (block->offset == 0) {
        for (size_t i = 0; i < (size_t) task->tokens * MOEV_PANEL_COLS; i++) {
            sums[i] = 0;
        }
    }
    multiply(pass, block, cols, hart, sums);
    if (block->offset + block->bytes < task->weight_bytes) {
        return;
    }
    finish(pass, task, cols, sums);

    /* Whoever finishes last sees the results of all the others. Down tasks can't
     * start before this returns, because this task has not finished yet. */
    if (task->stage == MOEV_GATE_UP &&
        atomic_fetch_sub_explicit(&s->unfinished[task->expert], 1, memory_order_acq_rel) == 1) {
        run_middle(pass, task->expert);
    }
}

/* Groups the tokens by expert, and makes the tasks. */
static moev_status group(moev_moe_pass *pass)
{
    const moev_moe *layer = pass->layer;
    struct moev_moe_state *s = pass->state;
    size_t rows = (size_t) pass->tokens * layer->experts_per_token;

    for (uint32_t e = 0; e <= layer->num_experts; e++) {
        s->first_row[e] = 0;
    }
    for (size_t i = 0; i < rows; i++) {
        s->first_row[s->chosen[i] + 1]++;
    }
    for (uint32_t e = 0; e < layer->num_experts; e++) {
        s->first_row[e + 1] += s->first_row[e];
    }
    /* Here first_row[e] counts up to where expert e + 1 starts. */
    for (size_t i = 0; i < rows; i++) {
        uint32_t row = s->first_row[s->chosen[i]]++;
        s->chosen_row[i] = row;
        s->row_token[row] = (uint32_t) (i / layer->experts_per_token);
    }
    for (uint32_t e = layer->num_experts; e > 0; e--) {
        s->first_row[e] = s->first_row[e - 1];
    }
    s->first_row[0] = 0;

    uint32_t count = 0;
    for (uint32_t e = 0; e < layer->num_experts; e++) {
        if (s->first_row[e] == s->first_row[e + 1]) {
            continue;
        }
        uint32_t before = count;
        count = add_tasks(s, count, e, &layer->experts[e].gate, (task_args){.matrix = GATE});
        count = add_tasks(s, count, e, &layer->experts[e].up, (task_args){.matrix = UP});
        atomic_init(&s->unfinished[e], count - before);
        count = add_tasks(s, count, e, &layer->experts[e].down, (task_args){.matrix = DOWN});
    }

    s->run = (moev_run){
        .schedule = pass->schedule,
        .tasks = s->tasks,
        .num_tasks = count,
        .num_experts = layer->num_experts,
        .workers = pass->workers,
        .num_workers = pass->num_workers,
        .run_block = run_block,
        .context = pass,
    };
    return moev_run_init(&s->run, s->run_workspace);
}

static void merge(const moev_moe_pass *pass, uint32_t hart)
{
    const moev_moe *layer = pass->layer;
    struct moev_moe_state *s = pass->state;

    for (size_t t = share_begin(pass, hart); t < share_begin(pass, hart + 1); t++) {
        float *y = pass->y + t * layer->width;
        for (size_t i = 0; i < layer->width; i++) {
            y[i] = 0.0f;
        }
        for (uint32_t k = 0; k < layer->experts_per_token; k++) {
            size_t i = t * layer->experts_per_token + k;
            const float *down = s->down + s->chosen_row[i] * layer->width;
            for (size_t c = 0; c < layer->width; c++) {
                y[c] += s->scores[i] * down[c];
            }
        }
        check_range(s, y, layer->width);
    }
}

moev_status moev_moe_forward(moev_moe_pass *pass, uint32_t hart)
{
    if (hart == 0) {
        pass->status = check(pass);
        if (pass->status == MOEV_OK) {
            pass->state = pass->workspace;
            lay_out(pass->state, pass->workspace, pass->layer, pass->tokens, pass->num_workers);
            atomic_init(&pass->state->out_of_range, 0);
        }
    }
    pass->barrier(pass->barrier_context);
    if (pass->status != MOEV_OK) {
        return pass->status;
    }

    route(pass, hart);
    pass->barrier(pass->barrier_context);
    if (hart == 0) {
        pass->status = group(pass);
    }
    pass->barrier(pass->barrier_context);
    if (pass->status != MOEV_OK) {
        return pass->status;
    }

    moev_run_worker(&pass->state->run, hart);
    pass->barrier(pass->barrier_context);
    merge(pass, hart);
    pass->barrier(pass->barrier_context);
    if (hart == 0) {
        pass->status = moev_run_finish(&pass->state->run);
        if (pass->status == MOEV_OK &&
            atomic_load_explicit(&pass->state->out_of_range, memory_order_relaxed)) {
            pass->status = MOEV_ERR_RANGE;
        }
    }
    pass->barrier(pass->barrier_context);
    return pass->status;
}
