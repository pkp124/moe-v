/* Times 8 tasks of one 128 kB panel each, read from DRAM, with and without
 * fetching the next panel ahead. Results are not checked. */
#include "baremetal.h"
#include "moev/kernel.h"
#include "moev/panels.h"
#include "moev_platform.h"

#include <stddef.h>

enum { DEPTH = 2048, TASKS = 8, MAX_TOKENS = 8, PANEL_BYTES = DEPTH * MOEV_PANEL_COLS };
enum { SET_BYTES = TASKS * PANEL_BYTES, SETS = 3 };

static int8_t weights[SETS * SET_BYTES] MOEV_NOINIT;
static int8_t inputs[MAX_TOKENS * DEPTH] MOEV_NOINIT;
static int32_t results[MOEV_NUM_HARTS][MAX_TOKENS * MOEV_PANEL_COLS] MOEV_NOINIT;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[4096];
static moev_task tasks[TASKS];
static moev_worker workers[MOEV_NUM_HARTS];
static moev_run run;
static uint64_t start;

static void run_task(const moev_task *task, uint32_t hart, void *context)
{
    (void) context;
    unsigned vlen = moev_classes[moev_cores[hart].processor].vlen_bits;
    moev_kernel_i8_for_vlen(vlen)->fn(task->weights, MOEV_PANEL_COLS, DEPTH, inputs, DEPTH,
                                      task->tokens, results[hart], MOEV_PANEL_COLS);
}

/* Uses a set of weights that is in no cache, because the other sets were read
 * after it and are as large as every cache together. */
static void prepare(uint32_t set, uint32_t tokens, const moev_schedule *schedule)
{
    volatile int8_t sink;
    for (size_t i = 0; i < sizeof weights; i += 64) {
        if (i / SET_BYTES != set) {
            sink = weights[i];
        }
    }
    (void) sink;
    for (uint32_t i = 0; i < TASKS; i++) {
        tasks[i] = (moev_task){.tokens = tokens,
                               .weights = weights + set * SET_BYTES + i * PANEL_BYTES,
                               .weight_bytes = PANEL_BYTES};
    }
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
    }
    run = (moev_run){.schedule = schedule,
                     .tasks = tasks,
                     .num_tasks = TASKS,
                     .num_experts = 1,
                     .workers = workers,
                     .num_workers = MOEV_NUM_HARTS,
                     .run_task = run_task};
    if (moev_run_init(&run, workspace) != MOEV_OK) {
        print_text("REFUSED\n");
    }
}

int hart_main(uint32_t hart)
{
    static const uint32_t tokens[] = {1, MAX_TOKENS};
    static const moev_schedule schedules[] = {{.blocks_ahead = 0}, {.blocks_ahead = 1}};

    for (uint32_t i = 0; i < 4; i++) {
        hart_barrier();
        if (hart == 0) {
            prepare(i % SETS, tokens[i / 2], &schedules[i % 2]);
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
            print_text("\n");
        }
    }
    return 0;
}
