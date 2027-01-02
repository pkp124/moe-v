/* Runs the policies in a table that test_policy.py makes, and prints which hart took what.
 *
 * One thread plays all harts, and each hart is busy for the time that its speed gives. The
 * tasks are taken through the real runtime. Input, one case per line:
 *
 *   policy layer batch, and then for each group of equal tasks:
 *   expert kind tokens bytes panels, up to a line with a single -1
 *
 * Output: a line with the status, and one with "hart,task,slices,by_tokens" for each slice, in
 * order. The last number is 1 if the slices divide the tokens. */
#include "moev/schedule.h"
#include "policies.h" /* made by test_policy.py */

#include <stdio.h>
#include <stdlib.h>

enum { MAX_TASKS = 1 << 16 };

static moev_task tasks[MAX_TASKS];

static void run_block(const moev_block *block, uint32_t hart, void *context)
{
    (void) block;
    (void) hart;
    (void) context;
}

static void *allocate(size_t align, size_t bytes)
{
    void *memory = aligned_alloc(align, (bytes + align - 1) / align * align);
    if (!memory) {
        abort();
    }
    return memory;
}

static void play(const moev_run *run)
{
    const moev_hart_rules *harts = run->schedule->rules->harts;
    double *free_at = calloc(run->num_workers, sizeof *free_at);
    for (uint32_t left = run->num_workers; left > 0;) {
        uint32_t hart = UINT32_MAX;
        for (uint32_t h = 0; h < run->num_workers; h++) { /* the fastest of those that are free */
            if (free_at[h] >= 0 &&
                (hart == UINT32_MAX || free_at[h] < free_at[hart] ||
                 (free_at[h] <= free_at[hart] && harts[h].speed > harts[hart].speed))) {
                hart = h;
            }
        }
        moev_slice slice = moev_next_by_rules(run, NULL, hart);
        if (!slice.task) {
            free_at[hart] = -1;
            left--;
            continue;
        }
        printf("%u,%td,%u,%d ", hart, slice.task - run->tasks, slice.count, slice.by_tokens);
        free_at[hart] += (double) slice.task->tokens * (double) slice.task->weight_bytes /
                         slice.count / harts[hart].speed;
    }
    free(free_at);
}

int main(void)
{
    unsigned policy, layer, batch, expert, kind, tokens, bytes, panels;
    while (scanf("%u %u %u", &policy, &layer, &batch) == 3) {
        uint32_t count = 0;
        uint32_t experts = 0;
        int first;
        while (scanf("%d", &first) == 1 && first >= 0) {
            expert = (unsigned) first;
            if (scanf("%u %u %u %u", &kind, &tokens, &bytes, &panels) != 4) {
                return EXIT_FAILURE;
            }
            for (uint32_t p = 0; p < panels && count < MAX_TASKS; p++) {
                tasks[count++] =
                    (moev_task){.expert = expert,
                                .stage = kind == MOEV_KIND_DOWN ? MOEV_DOWN : MOEV_GATE_UP,
                                .kind = (enum moev_kind) kind,
                                .tokens = tokens,
                                .weight_bytes = bytes,
                                .cut_bytes = 128,
                                .cut_tokens = 8};
            }
            experts = expert >= experts ? expert + 1 : experts;
        }
        const moev_schedule *schedule = policies[policy];
        uint32_t harts = schedule->rules->num_harts;
        moev_worker *workers = calloc(harts, sizeof *workers);
        for (uint32_t h = 0; h < harts; h++) {
            workers[h].fast_bytes = SIZE_MAX;
        }
        moev_run run = {.schedule = schedule,
                        .tasks = tasks,
                        .num_tasks = count,
                        .num_experts = experts,
                        .batch_tokens = batch,
                        .layer = layer,
                        .workers = workers,
                        .num_workers = harts,
                        .run_block = run_block};
        void *workspace =
            allocate(MOEV_WORKSPACE_ALIGN, moev_run_workspace_bytes(count, experts, harts));
        moev_status status = moev_run_init(&run, workspace);
        printf("%d\n", (int) status);
        if (status == MOEV_OK) {
            play(&run);
        }
        printf("\n");
        free(workspace);
        free(workers);
    }
    return EXIT_SUCCESS;
}
