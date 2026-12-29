/* Runs the synthetic model on all harts. The result must have the checksum in
 * synthetic_model.c, which test_model compares with a plain version. */
#include "baremetal.h"
#include "moev_platform.h"
#include "plain_moe.h"
#include "synthetic_model.h"

#include <stdbool.h>

static model_run run;
static model_result result;
static moev_worker workers[MOEV_NUM_HARTS];
static uint32_t tasks_taken[MOEV_NUM_HARTS];
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[128 << 10] MOEV_NOINIT;

static void wait_for_all(void *context)
{
    (void) context;
    hart_barrier();
}

/* The shared list. Counts how many tasks each hart takes. */
static const moev_task *next_counted(const moev_run *moe_run, void *state, uint32_t hart)
{
    const moev_task *task = moev_next_shared(moe_run, NULL, hart);
    ((uint32_t *) state)[hart] += task != NULL;
    return task;
}

/* With small blocks, every task is cut into 3 or more, and one is fetched ahead. */
static bool prepare(uint32_t prompt_step, bool small_blocks)
{
    static moev_schedule schedule;
    schedule = moev_default_schedule;
    schedule.next_task = next_counted;
    schedule.block_bytes = small_blocks ? 2048 : 0;
    schedule.blocks_ahead = small_blocks ? 1 : 0;
    schedule.state = tasks_taken;
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
        tasks_taken[h] = 0;
    }
    run.prompt_step = prompt_step;
    run.schedule = &schedule;
    run.workers = workers;
    run.num_workers = MOEV_NUM_HARTS;
    run.barrier = wait_for_all;
    run.workspace = workspace;
    run.result = &result;
    return moev_moe_workspace_bytes(model_layer(0), MODEL_PROMPT, MOEV_NUM_HARTS) <=
           sizeof workspace;
}

static int check(moev_status status)
{
    bool same = plain_checksum(&result, sizeof result) == model_checksum;
    bool all_worked = true;
    print_text("prompt tokens at once: ");
    print_number(run.prompt_step);
    print_text(run.schedule->block_bytes ? ", small blocks" : ", whole tasks");
    print_text(", status ");
    print_number((uint64_t) status);
    print_text(same ? ", same bits as other targets, tasks of each hart:"
                    : ", OTHER BITS than other targets, tasks of each hart:");
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        print_text(" ");
        print_number(tasks_taken[h]);
        all_worked &= tasks_taken[h] > 0;
    }
    print_text(all_worked ? "\n" : ", A HART DID NOTHING\n");
    return status != MOEV_OK || !same || !all_worked;
}

int hart_main(uint32_t hart)
{
    static const uint32_t prompt_steps[] = {MODEL_PROMPT, 1};
    static bool fits;
    int failed = 0;

    if (hart == 0) {
        model_init();
    }
    for (size_t i = 0; i < sizeof prompt_steps / sizeof prompt_steps[0]; i++) {
        hart_barrier();
        if (hart == 0) {
            fits = prepare(prompt_steps[i], i == 1);
        }
        hart_barrier();
        if (!fits) {
            print_text("the workspace is too small\n");
            return 1;
        }
        moev_status status = model_generate(&run, hart);
        if (hart == 0) {
            failed |= check(status);
        }
    }
    return failed;
}
