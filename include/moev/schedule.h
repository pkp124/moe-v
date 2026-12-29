/* Shares the tasks of one MoE layer between harts.
 *
 *   1. One hart fills in a moev_run and calls moev_run_init().
 *   2. Every hart calls moev_run_worker(), which returns when no tasks are left.
 *   3. After a barrier, one hart calls moev_run_finish().
 *
 * All scheduling choices sit in moev_schedule. They change speed, never
 * results: the runtime makes every task wait for the tasks it depends on. */
#ifndef MOEV_SCHEDULE_H
#define MOEV_SCHEDULE_H

#include "moev/status.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOEV_MAX_WORKERS 64
#define MOEV_MAX_BLOCKS_AHEAD 7
#define MOEV_WORKSPACE_ALIGN 64

/* Down tasks wait for all gate and up tasks of the same expert. */
enum moev_stage { MOEV_GATE_UP, MOEV_DOWN };

/* One weight panel, applied to all tokens of its expert. If the weights are
 * larger than a block, the hart that takes the task cuts them into several. */
typedef struct {
    uint32_t expert;
    enum moev_stage stage;
    uint32_t tokens;
    size_t weight_bytes;
    size_t cut_bytes; /* a cut can be made after every multiple of this. 0: nowhere */
    const void *weights;
    const void *args; /* for the function that runs the task */
} moev_task;

/* A part of the weights of a task. */
typedef struct {
    const moev_task *task;
    size_t offset; /* in bytes, from the start of the weights */
    size_t bytes;
    size_t done; /* bytes in earlier blocks of the task: 0 for its first block */
} moev_block;

/* Whether the task is finished after this block. */
static inline bool moev_block_is_last(const moev_block *block)
{
    return block->done + block->bytes == block->task->weight_bytes;
}

/* What the runtime needs to know about a hart. */
typedef struct {
    /* Memory for blocks, from which kernels need no prefetch: its scratchpad,
     * or the part of its L1 that weights may fill. */
    size_t fast_bytes;

    /* Starts moving weights to fast memory, and returns without waiting. NULL
     * if nothing should be moved. */
    void (*fetch)(const void *weights, size_t bytes);
} moev_worker;

/* A `fetch` for harts whose fast memory is a cache. Uses prefetch.r, which
 * harts without the Zicbop extension ignore. */
void moev_fetch_to_cache(const void *weights, size_t bytes);

enum moev_order {
    MOEV_ORDER_MIXED,         /* alternates large and small tasks */
    MOEV_ORDER_LARGEST_FIRST, /* by tokens times weight_bytes */
    MOEV_ORDER_AS_LISTED,
};

typedef struct moev_run moev_run;

/* Hands out the next task for `hart`, or NULL when there are none left.
 *
 * Harts call it at the same time. It must hand out every task in run->tasks
 * exactly once, only to harts that may run it, and give each hart all its gate
 * and up tasks before any down task. Otherwise the run can hang. */
typedef const moev_task *(*moev_next_task_fn)(const moev_run *run, void *state, uint32_t hart);

/* {0} is a valid schedule: tasks in mixed order that any hart may run, and
 * nothing fetched ahead. */
typedef struct {
    size_t block_bytes;    /* 0: fast_bytes / (blocks_ahead + 1) */
    uint32_t blocks_ahead; /* blocks fetched before they are needed */

    /* Hart h starts each task h * start_apart bytes into its weights, or a little
     * earlier, where a cut can be made. It does the part before that last. This
     * keeps harts from reading the same DRAM banks at the same time (ADR 0019).
     * 0: every hart starts at the beginning. */
    size_t start_apart;

    enum moev_order order;
    const uint64_t *expert_harts; /* for each expert, bit h: hart h may run it. NULL: any hart */
    moev_next_task_fn next_task;  /* NULL: moev_next_shared */
    void *state; /* passed to next_task, which must reset it itself before each run */
} moev_schedule;

/* Mixed order (ADR 0013) and starts a little over 10 kB apart (ADR 0019), for harts whose fast
 * memory is a cache. Nothing is fetched ahead here, because the kernels do that themselves (ADR
 * 0016). */
extern const moev_schedule moev_default_schedule;

/* The built-in next_task: one shared list. Each hart takes the first task that
 * is left and that it may run. */
const moev_task *moev_next_shared(const moev_run *run, void *state, uint32_t hart);

/* One layer being run. The caller fills in everything above `list`, and keeps
 * what it points to unchanged until the run is finished. */
struct moev_run {
    const moev_schedule *schedule;
    const moev_task *tasks;
    uint32_t num_tasks;
    uint32_t num_experts;
    const moev_worker *workers; /* indexed by hart */
    uint32_t num_workers;

    /* Runs one block. The blocks of a task run one after another on the same
     * hart, and cover all its weights once. The first is not always at offset 0. */
    void (*run_block)(const moev_block *block, uint32_t hart, void *context);
    void *context;

    const moev_task *const *list; /* the tasks in the order of the schedule */
    struct moev_run_state *state;
};

/* Memory that moev_run_init() needs, aligned to MOEV_WORKSPACE_ALIGN. */
size_t moev_run_workspace_bytes(uint32_t num_tasks, uint32_t num_experts, uint32_t num_workers);

/* Checks the schedule and puts the tasks in order. If it does not return
 * MOEV_OK, the run must not be started. */
moev_status moev_run_init(moev_run *run, void *workspace);

/* Runs tasks on the calling hart until none are left. */
void moev_run_worker(const moev_run *run, uint32_t hart);

/* Call after every worker has returned. MOEV_ERR_TASKS means that next_task
 * broke its rules, so the results can't be used. */
moev_status moev_run_finish(const moev_run *run);

#ifdef __cplusplus
}
#endif

#endif
