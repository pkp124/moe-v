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

#define MOEV_MAX_BLOCKS_AHEAD 7
#define MOEV_MAX_SLICES 16 /* of one task */
#define MOEV_WORKSPACE_ALIGN 64

/* Down tasks wait for all gate and up tasks of the same expert. */
enum moev_stage { MOEV_GATE_UP, MOEV_DOWN };

/* What kind of work something is, for schedules that treat kinds differently. */
enum moev_kind {
    MOEV_KIND_GATE, /* the matrices of the experts */
    MOEV_KIND_UP,
    MOEV_KIND_DOWN,
    MOEV_KIND_Q, /* the matrices of attention */
    MOEV_KIND_K,
    MOEV_KIND_V,
    MOEV_KIND_O,
    MOEV_KIND_OUTPUT, /* the output matrix of the model */
    MOEV_KIND_HEADS,  /* scores of attention. Not tasks: harts take them from a counter */
    MOEV_KIND_SHARES, /* work that harts divide equally, such as routing and normalizing */
    MOEV_NUM_KINDS
};

/* One weight panel, applied to all tokens of its expert. If the weights are
 * larger than a block, the hart that takes the task cuts them into several. */
typedef struct {
    uint32_t expert;
    enum moev_stage stage;
    enum moev_kind kind;
    uint32_t tokens;
    size_t weight_bytes;
    size_t cut_bytes;    /* a cut can be made after every multiple of this. 0: nowhere */
    uint32_t cut_tokens; /* the same, for a cut between tokens */
    const void *weights;
    const void *args; /* for the function that runs the task */
} moev_task;

/* A task, or one of the equal parts that it was cut into, which can run on different
 * harts at the same time (ADR 0023). */
typedef struct {
    const moev_task *task;
    uint32_t number; /* below count */
    uint32_t count;  /* slices of the task. 0 and 1: it is not cut */
    bool by_tokens;  /* slices have all weights and some tokens, instead of the reverse */
} moev_slice;

/* How many slices a task can have at most. */
uint32_t moev_most_slices(const moev_task *task, bool by_tokens);

/* A part of the weights of a slice, with all its tokens. */
typedef struct {
    const moev_task *task;
    size_t offset; /* in bytes, from the start of the weights of the task */
    size_t bytes;
    size_t done; /* bytes in earlier blocks of the slice: 0 for its first block */
    size_t slice_bytes;
    uint32_t first_token;
    uint32_t tokens;
    moev_slice slice;
} moev_block;

/* Whether the slice is finished after this block. */
static inline bool moev_block_is_last(const moev_block *block)
{
    return block->done + block->bytes == block->slice_bytes;
}

/* Whether the slice has only some of the weights, so that its sums must be added to
 * those of the other slices. */
static inline bool moev_block_needs_sums(const moev_block *block)
{
    return block->slice.count > 1 && !block->slice.by_tokens;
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

/* Rules that sort the tasks into lists after routing, and say which harts take
 * tasks from which list (ADR 0022). All of it is constant. */

/* Something about a task that a rule can use. */
enum moev_fact {
    MOEV_FACT_TOKENS,       /* of the task */
    MOEV_FACT_LOAD,         /* in hundredths: 100 for the average of the experts in use */
    MOEV_FACT_BATCH_TOKENS, /* of the run. 1 for the output matrix */
    MOEV_FACT_EXPERT,       /* never holds for a matrix that belongs to no expert */
    MOEV_FACT_LAYER,        /* for the output matrix, the number of layers */
    MOEV_FACT_KIND,         /* an enum moev_kind */
    MOEV_NUM_FACTS
};

enum moev_compare {
    MOEV_LESS,
    MOEV_AT_MOST,
    MOEV_EQUAL,
    MOEV_AT_LEAST,
    MOEV_MORE,
    MOEV_NOT_EQUAL,
    MOEV_ONE_OF, /* of the numbers n for which bit n of the value is 1. Not for a load */
    MOEV_NUM_COMPARES
};

typedef struct {
    enum moev_fact fact;
    enum moev_compare compare;
    uint32_t value;
} moev_condition;

/* How a list is divided in advance, if harts take from different parts of it. */
enum moev_divide {
    MOEV_DIVIDE_WORK, /* each task to the part that would finish it first */
    /* The experts in use are dealt out in turn. This counts all experts of the layer, so
     * a list with only some of them can be divided unevenly. */
    MOEV_DIVIDE_EXPERTS,
    MOEV_NUM_DIVIDES
};

/* By depth, a cut for `share_left` leaves at least this much of the weights to a slice. */
#define MOEV_SMALLEST_SLICE 8192

/* A task goes to the first list for which all conditions hold.
 *
 * Its tasks can be cut. Each one gets the same number of `slices`, or as few slices as
 * possible so that each is at most `share_left` / 100 of what a hart still has to do on
 * average. That is the work from this task to the end of its part of the list, for all
 * harts that start with this part. Gate and up tasks are counted without down tasks, and
 * tasks that other harts may run are counted apart. If that is a single hart, and no other hart
 * helps, its tasks stay whole. */
typedef struct {
    const moev_condition *when;
    uint32_t num_conditions; /* 0 for the last list, and only for that one */
    enum moev_order order;
    enum moev_divide divide;
    uint32_t slices;     /* at most MOEV_MAX_SLICES. 0: see share_left */
    uint32_t share_left; /* at most 10000. 0: tasks are not cut */
    bool by_tokens;      /* as in moev_slice */
} moev_list;

/* A hart takes from one part of a list. Harts with the same part number share that
 * part, so a list can be divided between harts, clusters, processors or memories. If
 * all numbers are 0, the list has one part for all.
 *
 * A hart can take from a list more than once. For example, its own parts of two lists
 * first, and then those of others. */
typedef struct {
    uint32_t list;  /* index */
    uint32_t part;  /* below num_harts, and the same each time it takes from this list */
    bool help;      /* then takes from the other parts of the list, from the next number up */
    bool from_back; /* takes the last tasks first */
} moev_take;

/* A limit on what a hart may run, even if it has nothing else to do. Tasks of a list
 * that fewer harts may run are handed out first, and the order of the list holds among
 * tasks that the same harts may run.
 *
 * Hart 0 does some work on its own, whatever its limit: it makes the lists of tasks,
 * and quantizes the input of the output matrix and finds the best score. */
typedef struct {
    uint32_t kinds;        /* bit k: kind k. 0: all kinds */
    uint32_t first_expert; /* matrices that belong to no expert are not limited by these */
    uint32_t num_experts;  /* 0: all experts */
    /* If there are conditions, the limit is only for tasks for which all of them hold.
     * It then doesn't cover work that is not a task: the heads and the shares. */
    const moev_condition *when;
    uint32_t num_conditions;
} moev_only;

#define MOEV_MAX_ONLY 64

/* What one hart does. The block settings are as in moev_schedule. */
typedef struct {
    const moev_take *takes; /* gate and up tasks of all these lists, then the down tasks */
    uint32_t num_takes;
    uint64_t only;  /* bit n: only[n] of the rules. All of them hold. 0: no limit */
    uint32_t speed; /* compared with other harts, to divide work. At most 65535. 0: 1 */
    size_t block_bytes;
    uint32_t blocks_ahead;
    size_t start_apart;
} moev_hart_rules;

typedef struct {
    const moev_list *lists;
    uint32_t num_lists;
    const moev_only *only;
    uint32_t num_only; /* at most MOEV_MAX_ONLY */
    const moev_hart_rules *harts;
    uint32_t num_harts; /* exactly the workers of the run */
} moev_rules;

/* Hands out the next task for `hart`, or a slice without a task when there are none left.
 * A return value of {.task = t} is the whole task t.
 *
 * Harts call it at the same time. It must hand out every task in run->tasks
 * exactly once, or every slice of it, only to harts that may run it, and give each hart
 * all its gate and up tasks before any down task. Otherwise the run can hang. A slice that
 * can't exist is not run, and moev_run_finish() returns MOEV_ERR_TASKS. */
typedef moev_slice (*moev_next_task_fn)(const moev_run *run, void *state, uint32_t hart);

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

    enum moev_order order;       /* of run->list */
    moev_next_task_fn next_task; /* NULL: moev_next_by_rules with rules, or else moev_next_shared */
    void *state; /* passed to next_task, which must reset it itself before each run */

    /* NULL: one list that every hart takes from. Otherwise the rules also have the
     * block settings of each hart, and block_bytes, blocks_ahead and start_apart
     * above are not used. */
    const moev_rules *rules;
} moev_schedule;

/* Mixed order (ADR 0013) and starts a little over 10 kB apart (ADR 0019), for harts whose fast
 * memory is a cache. Nothing is fetched ahead here, because the kernels do that themselves (ADR
 * 0016). */
extern const moev_schedule moev_default_schedule;

/* The built-in next_task: one shared list. Each hart takes the first task that
 * is left. It knows nothing about rules. */
moev_slice moev_next_shared(const moev_run *run, void *state, uint32_t hart);

/* The next task that the rules of the schedule have for a hart. Only for schedules with
 * rules. */
moev_slice moev_next_by_rules(const moev_run *run, void *state, uint32_t hart);

/* Whether the schedule is complete, for so many workers. moev_run_init() checks
 * this too. The functions below need a schedule that passed. */
moev_status moev_schedule_check(const moev_schedule *schedule, uint32_t num_workers);

/* Whether a hart may do this kind of work, for some expert at least. */
bool moev_may_do(const moev_schedule *schedule, uint32_t hart, enum moev_kind kind);

/* The part of `count` equal pieces of work that a hart does, from `begin` up to
 * `end`. Harts that may not do MOEV_KIND_SHARES get nothing. */
typedef struct {
    size_t begin;
    size_t end;
} moev_share;
moev_share moev_share_of(const moev_schedule *schedule, uint32_t num_workers, uint32_t hart,
                         size_t count);

/* One layer being run. The caller fills in everything above `list`, and keeps
 * what it points to unchanged until the run is finished. */
struct moev_run {
    const moev_schedule *schedule;
    const moev_task *tasks;
    uint32_t num_tasks;
    uint32_t num_experts;
    uint32_t batch_tokens;      /* only for the rules of a schedule */
    uint32_t layer;             /* the same */
    const moev_worker *workers; /* indexed by hart */
    uint32_t num_workers;

    /* Runs one block. The blocks of a slice run one after another on the same
     * hart, and cover all its weights once. The first is not always at the start. */
    void (*run_block)(const moev_block *block, uint32_t hart, void *context);
    void *context;

    /* The tasks in the order of the schedule. NULL if its rules hand them out. */
    const moev_task *const *list;
    struct moev_run_state *state;
};

/* Memory that moev_run_init() needs, aligned to MOEV_WORKSPACE_ALIGN. Enough for any
 * schedule, and most of it is only used with rules. */
size_t moev_run_workspace_bytes(uint32_t num_tasks, uint32_t num_experts, uint32_t num_workers);

/* Checks the schedule and puts the tasks in order. If it does not return
 * MOEV_OK, the run must not be started. */
moev_status moev_run_init(moev_run *run, void *workspace);

/* For run_block, after the last block of a slice for which moev_block_needs_sums().
 * Between these two calls, no other hart works on the sums of the same task. The first
 * returns how many slices have added theirs. If all others have, this hart finishes the
 * task, and need not call the second. */
uint32_t moev_sums_lock(const moev_run *run, const moev_block *block);
void moev_sums_unlock(const moev_run *run, const moev_block *block);

/* Runs tasks on the calling hart until none are left. */
void moev_run_worker(const moev_run *run, uint32_t hart);

/* Call after every worker has returned. MOEV_ERR_TASKS means that next_task
 * broke its rules, so the results can't be used. */
moev_status moev_run_finish(const moev_run *run);

#ifdef __cplusplus
}
#endif

#endif
