/* Times tasks of one 128 kB panel each, cut into blocks of several sizes, with
 * weights that are only in DRAM. Works through a task as src/moe.c does, up to
 * the sums, but reads the inputs in place instead of gathering them. Results are
 * not checked. */
#include "baremetal.h"
#include "moev/kernel.h"
#include "moev/panels.h"
#include "moev_platform.h"

#include <stddef.h>

enum { DEPTH = 2048, PANEL_BYTES = DEPTH * MOEV_PANEL_COLS, BATCH = 8, MAX_TOKENS = 32 };
enum { TASKS = 3 * MOEV_NUM_HARTS, SIZES = 4, CASES = 3 };

/* 0: the whole panel, prefetched in every pass. */
static const uint32_t sizes[SIZES] = {0, 8192, 16384, 32768};
static const uint32_t tokens[CASES] = {1, 8, MAX_TOKENS};

/* Every run has weights of its own, which nothing has read before. */
static int8_t weights[CASES * SIZES][TASKS][PANEL_BYTES] MOEV_NOINIT;
static int8_t inputs[MAX_TOKENS][DEPTH] MOEV_NOINIT;
static int32_t sums[MOEV_NUM_HARTS][MAX_TOKENS * MOEV_PANEL_COLS] MOEV_NOINIT;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[1 << 16];
static moev_task tasks[TASKS];
static moev_worker workers[MOEV_NUM_HARTS];
static moev_schedule schedule;
static moev_run run;
static uint64_t start;

static void run_block(const moev_block *block, uint32_t hart, void *context)
{
    const moev_task *task = block->task;
    unsigned vlen = moev_classes[moev_cores[hart].processor].vlen_bits;
    size_t first = block->offset / MOEV_PANEL_COLS;
    size_t depth = block->bytes / MOEV_PANEL_COLS;
    (void) context;

    if (block->done == 0) {
        for (size_t i = 0; i < task->tokens * MOEV_PANEL_COLS; i++) {
            sums[hart][i] = 0;
        }
    }
    for (size_t t = 0; t < task->tokens; t += BATCH) {
        size_t count = task->tokens - t < BATCH ? task->tokens - t : BATCH;
        enum moev_fetch fetch = block->bytes == PANEL_BYTES ? MOEV_FETCH_EVERY_PASS
                                : t == 0                    ? MOEV_FETCH_FIRST_PASS
                                                            : MOEV_FETCH_NONE;
        moev_kernel_i8_for_vlen(vlen)->fn((const int8_t *) task->weights + block->offset,
                                          MOEV_PANEL_COLS, depth, inputs[t] + first, DEPTH, count,
                                          sums[hart] + t * MOEV_PANEL_COLS, MOEV_PANEL_COLS, fetch);
    }
}

static void prepare(uint32_t set)
{
    for (size_t i = 0; i < sizeof inputs; i += 64) {
        (void) *(volatile int8_t *) &inputs[0][i];
    }
    for (uint32_t i = 0; i < TASKS; i++) {
        /* Never the next panel in memory, as in a real layer. */
        tasks[i] = (moev_task){.tokens = tokens[set / SIZES],
                               .weights = weights[set][i * 5 % TASKS],
                               .weight_bytes = PANEL_BYTES,
                               .cut_bytes = 2 * MOEV_PANEL_COLS};
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h].fast_bytes = SIZE_MAX;
    }
    schedule = (moev_schedule){.block_bytes = sizes[set % SIZES], .order = MOEV_ORDER_AS_LISTED};
    run = (moev_run){.schedule = &schedule,
                     .tasks = tasks,
                     .num_tasks = TASKS,
                     .num_experts = 1,
                     .workers = workers,
                     .num_workers = MOEV_NUM_HARTS,
                     .run_block = run_block};
    if (moev_run_init(&run, workspace) != MOEV_OK) {
        print_text("REFUSED\n");
    }
}

int hart_main(uint32_t hart)
{
    for (uint32_t set = 0; set < CASES * SIZES; set++) {
        hart_barrier();
        if (hart == 0) {
            prepare(set);
            start = read_cycles();
        }
        hart_barrier();
        moev_run_worker(&run, hart);
        hart_barrier();
        if (hart == 0) {
            uint64_t cycles = read_cycles() - start;
            uint64_t macs = (uint64_t) TASKS * PANEL_BYTES * tokens[set / SIZES];
            print_text("BLOCKS harts ");
            print_number(MOEV_NUM_HARTS);
            print_text(", tokens ");
            print_number(tokens[set / SIZES]);
            print_text(", block bytes ");
            print_number(sizes[set % SIZES] ? sizes[set % SIZES] : PANEL_BYTES);
            print_text(": cycles ");
            print_number(cycles);
            print_text(", MAC per 100 cycles ");
            print_number(macs * 100 / cycles);
            print_text("\n");
        }
    }
    return 0;
}
