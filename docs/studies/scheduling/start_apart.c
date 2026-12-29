/* Times tasks of one 128 kB panel each, with weights that are only in DRAM, for
 * one distance between the starts of the harts and one between the panels. Works
 * like block_size.c, but runs one case, so that gem5's statistics belong to it.
 * Results are not checked. */
#include "baremetal.h"
#include "moev/kernel.h"
#include "moev/panels.h"
#include "moev_platform.h"

#include <stddef.h>

/* The settings. Cuts come after every second input, as in the layer. */
#ifndef START_APART
#define START_APART 10368
#endif
#ifndef GAP /* unused bytes after each panel */
#define GAP 0
#endif
#ifndef BLOCK
#define BLOCK 16384
#endif
#ifndef TOKENS
#define TOKENS 8
#endif

enum { DEPTH = 2048, PANEL_BYTES = DEPTH * MOEV_PANEL_COLS, BATCH = 8 };
enum { TASKS = 3 * MOEV_NUM_HARTS };

static int8_t weights[TASKS][PANEL_BYTES + GAP] MOEV_NOINIT;
static int8_t inputs[TOKENS][DEPTH] MOEV_NOINIT;
static int32_t sums[MOEV_NUM_HARTS][TOKENS * MOEV_PANEL_COLS] MOEV_NOINIT;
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

static void prepare(void)
{
    for (size_t i = 0; i < sizeof inputs; i += 64) {
        (void) *(volatile int8_t *) &inputs[0][i];
    }
    for (uint32_t i = 0; i < TASKS; i++) {
        /* Never the next panel in memory, as in a real layer. */
        tasks[i] = (moev_task){.tokens = TOKENS,
                               .weights = weights[i * 5 % TASKS],
                               .weight_bytes = PANEL_BYTES,
                               .cut_bytes = 2 * MOEV_PANEL_COLS};
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h].fast_bytes = SIZE_MAX;
    }
    schedule = (moev_schedule){
        .block_bytes = BLOCK, .start_apart = START_APART, .order = MOEV_ORDER_AS_LISTED};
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
    if (hart == 0) {
        prepare();
        start = read_cycles();
    }
    hart_barrier();
    moev_run_worker(&run, hart);
    hart_barrier();
    if (hart == 0) {
        uint64_t cycles = read_cycles() - start;
        print_text("STARTS harts ");
        print_number(MOEV_NUM_HARTS);
        print_text(", tokens ");
        print_number(TOKENS);
        print_text(", block bytes ");
        print_number(BLOCK);
        print_text(", starts apart ");
        print_number(START_APART);
        print_text(", gap ");
        print_number(GAP);
        print_text(": cycles ");
        print_number(cycles);
        print_text("\n");
    }
    return 0;
}
