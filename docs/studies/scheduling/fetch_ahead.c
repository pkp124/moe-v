/* Times tasks of one panel each, with weights that are only in DRAM, with and
 * without fetching the next panel ahead. Results are not checked.
 *
 * Settings: PANEL_DEPTH (64 bytes of weights each), GAP (unused bytes after
 * each panel) and MOEV_ROWS_AHEAD (see panel_i8.h). */
#include "baremetal.h"
#include "moev/kernel.h"
#include "moev/panels.h"
#include "moev_platform.h"

#include <stddef.h>

#ifndef PANEL_DEPTH
#define PANEL_DEPTH 2048
#endif
#ifndef GAP
#define GAP 0
#endif

/* 8 panels of 128 kB for each hart on a small system, 3 on a large one. */
enum { PANEL_BYTES = PANEL_DEPTH * MOEV_PANEL_COLS, STRIDE = PANEL_BYTES + GAP };
enum { TASKS = MOEV_NUM_HARTS * (MOEV_NUM_HARTS > 2 ? 3 : 8) * (2048 / PANEL_DEPTH) };
enum { CASES = 4, MAX_TOKENS = 8 };

/* Every case has weights of its own, which nothing has read before. */
static int8_t weights[CASES][TASKS * STRIDE] MOEV_NOINIT;
static int8_t inputs[MAX_TOKENS * PANEL_DEPTH] MOEV_NOINIT;
static int32_t results[MOEV_NUM_HARTS][MAX_TOKENS * MOEV_PANEL_COLS] MOEV_NOINIT;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[1 << 16];
static moev_task tasks[TASKS];
static moev_worker workers[MOEV_NUM_HARTS];
static moev_run run;
static uint64_t start;
static uint64_t fetching; /* by hart 0 */

static void timed_fetch(const void *block, size_t bytes)
{
    uint64_t before = read_cycles();
    moev_fetch_to_cache(block, bytes);
    fetching += read_cycles() - before;
}

static void run_block(const moev_block *block, uint32_t hart, void *context)
{
    const moev_task *task = block->task; /* never cut */
    (void) context;
    unsigned vlen = moev_classes[moev_cores[hart].processor].vlen_bits;
    moev_kernel_i8_for_vlen(vlen)->fn(task->weights, MOEV_PANEL_COLS, PANEL_DEPTH, inputs,
                                      PANEL_DEPTH, task->tokens, results[hart], MOEV_PANEL_COLS,
                                      MOEV_FETCH_EVERY_PASS);
}

static void prepare(uint32_t set, uint32_t tokens, const moev_schedule *schedule)
{
    for (size_t i = 0; i < sizeof inputs; i += 64) {
        (void) *(volatile int8_t *) &inputs[i];
    }
    for (uint32_t i = 0; i < TASKS; i++) {
        /* 5 has no factor in common with TASKS. So the next task is never the
         * next panel in memory, as in a real layer. */
        tasks[i] = (moev_task){.tokens = tokens,
                               .weights = weights[set] + (size_t) (i * 5 % TASKS) * STRIDE,
                               .weight_bytes = PANEL_BYTES};
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
        workers[h].fast_bytes = SIZE_MAX; /* run blocks that don't fit too */
    }
    workers[0].fetch = timed_fetch;
    run = (moev_run){.schedule = schedule,
                     .tasks = tasks,
                     .num_tasks = TASKS,
                     .num_experts = 1,
                     .workers = workers,
                     .num_workers = MOEV_NUM_HARTS,
                     .run_block = run_block};
    if (moev_run_init(&run, workspace) != MOEV_OK) {
        print_text("REFUSED\n");
    }
    fetching = 0;
}

int hart_main(uint32_t hart)
{
    static const uint32_t tokens[] = {1, MAX_TOKENS};
    static const moev_schedule schedules[] = {
        {.blocks_ahead = 0, .order = MOEV_ORDER_AS_LISTED},
        {.blocks_ahead = 1, .order = MOEV_ORDER_AS_LISTED},
    };

    for (uint32_t i = 0; i < CASES; i++) {
        hart_barrier();
        if (hart == 0) {
            prepare(i, tokens[i / 2], &schedules[i % 2]);
            start = read_cycles();
        }
        hart_barrier();
        moev_run_worker(&run, hart);
        hart_barrier();
        if (hart == 0) {
            uint64_t cycles = read_cycles() - start;
            print_text("AHEAD harts ");
            print_number(MOEV_NUM_HARTS);
            print_text(", tokens ");
            print_number(tokens[i / 2]);
            print_text(", blocks ahead ");
            print_number(schedules[i % 2].blocks_ahead);
            print_text(": cycles ");
            print_number(cycles);
            print_text(", of which hart 0 fetched for ");
            print_number(fetching);
            print_text("\n");
        }
    }
    return 0;
}
