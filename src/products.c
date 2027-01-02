#include "products.h"

#include "kernels/float_ops.h"
#include "moev/kernel.h"
#include "sums.h"
#include "workspace.h"

/* Rows given to a kernel at a time. The most that any kernel takes at once. */
enum { BATCH = 8 };

static void run_block(const moev_block *block, uint32_t hart, void *context)
{
    const moev_products *p = context;
    const moev_task *task = block->task;
    const uint32_t product = task->expert - p->first_expert;
    const moev_linear_i8 *m = p->products[product].matrix;
    const moev_kernel_i8 *kernel = moev_kernel_i8_for_vlen(moev_hart_vlen());
    const moev_float_ops *ops = moev_float_ops_for_vlen(moev_hart_vlen());
    int32_t *sums = p->sums + (size_t) hart * p->rows * MOEV_PANEL_COLS;

    const int8_t *weights = task->weights;
    const size_t panel = (size_t) (weights - m->weights.data) / task->weight_bytes;
    const size_t first_col = panel * MOEV_PANEL_COLS;
    const size_t left = m->weights.cols - first_col;
    const size_t cols = left < MOEV_PANEL_COLS ? left : MOEV_PANEL_COLS;

    if (block->done == 0) {
        for (size_t i = 0; i < (size_t) block->tokens * MOEV_PANEL_COLS; i++) {
            sums[i] = 0;
        }
    }
    for (size_t row = 0; row < block->tokens; row += BATCH) {
        size_t rows = block->tokens - row < BATCH ? block->tokens - row : BATCH;
        const int8_t *x =
            p->x + (block->first_token + row) * m->weights.depth + block->offset / MOEV_PANEL_COLS;
        /* Blocks fit in L1, so later batches find the weights there. */
        kernel->fn(weights + block->offset, cols, block->bytes / MOEV_PANEL_COLS, x,
                   m->weights.depth, rows, sums + row * MOEV_PANEL_COLS, MOEV_PANEL_COLS,
                   row == 0 ? MOEV_FETCH_FIRST_PASS : MOEV_FETCH_NONE);
    }
    float *out = p->products[product].out + block->first_token * m->weights.cols + first_col;
    if (!moev_block_is_last(block) ||
        !moev_add_sums(&p->run, block, hart, ops, sums, cols, out, m->weights.cols)) {
        return;
    }
    for (size_t row = 0; row < block->tokens; row++) {
        ops->scale(sums + row * MOEV_PANEL_COLS, m->scales + first_col,
                   p->x_scales[block->first_token + row], cols, out + row * m->weights.cols);
    }
}

size_t moev_products_workspace_bytes(size_t panels, uint32_t experts, uint32_t rows,
                                     uint32_t num_workers)
{
    size_t used = 0;
    moev_place(NULL, &used, panels * sizeof(moev_task));
    moev_place(NULL, &used, (size_t) num_workers * rows * MOEV_PANEL_COLS * sizeof(int32_t));
    moev_place(NULL, &used, moev_run_workspace_bytes((uint32_t) panels, experts, num_workers));
    return used;
}

moev_status moev_products_init(moev_products *p, void *workspace)
{
    size_t panels = 0;
    for (uint32_t i = 0; i < p->count; i++) {
        panels += moev_panel_count(p->products[i].matrix->weights.cols);
    }
    size_t used = 0;
    moev_task *tasks = moev_place(workspace, &used, panels * sizeof *tasks);
    p->sums = moev_place(workspace, &used,
                         (size_t) p->num_workers * p->rows * MOEV_PANEL_COLS * sizeof(int32_t));

    uint32_t count = 0;
    for (uint32_t i = 0; i < p->count; i++) {
        const moev_panels_i8 *weights = &p->products[i].matrix->weights;
        size_t bytes = weights->depth * MOEV_PANEL_COLS;
        for (size_t panel = 0; panel < moev_panel_count(weights->cols); panel++) {
            tasks[count++] = (moev_task){
                .expert = p->first_expert + i,
                .stage = MOEV_GATE_UP,
                .kind = (enum moev_kind)(p->first_kind + i),
                .tokens = p->rows,
                .weight_bytes = bytes,
                .cut_bytes = 2 * MOEV_PANEL_COLS, /* kernels take inputs in pairs */
                .cut_tokens = BATCH,
                .weights = weights->data + panel * bytes,
            };
        }
    }
    p->run = (moev_run){
        .schedule = p->schedule,
        .tasks = tasks,
        .num_tasks = count,
        .num_experts = p->first_expert + p->count,
        .batch_tokens = p->rows,
        .layer = p->layer_number,
        .workers = p->workers,
        .num_workers = p->num_workers,
        .run_block = run_block,
        .context = p,
    };
    return moev_run_init(&p->run, (char *) workspace + used);
}
