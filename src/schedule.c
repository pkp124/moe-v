#include "moev/schedule.h"

#include "moev/trace.h"
#include "rules.h"

#include <stdalign.h>
#include <stdatomic.h>
#include <stdbool.h>

struct moev_run_state {
    alignas(MOEV_WORKSPACE_ALIGN) atomic_uint next;
    alignas(MOEV_WORKSPACE_ALIGN) atomic_uint broken_rules;
    atomic_uint *unfinished; /* per expert: gate and up tasks to finish, in units of WHOLE */
    atomic_uint *started;    /* per task: its number of slices << 16, and a bit for each */
    atomic_uint *summed;     /* per task: slices that have added their sums, and LOCKED */
    struct moev_rules_state *rules;
};

/* Numbers of slices are at most this, so every slice of a task has a whole part of it. */
enum { WHOLE = MOEV_MAX_SLICES, LOCKED = 1 << 16 };
_Static_assert(MOEV_MAX_SLICES <= 16, "the bits of started");

const moev_schedule moev_default_schedule = {.start_apart = 10368, .order = MOEV_ORDER_MIXED};

moev_slice moev_next_shared(const moev_run *run, void *state, uint32_t hart)
{
    (void) state;
    (void) hart;
    /* The tasks were written before the harts started, so the counter does not
     * have to order any other memory access. */
    uint32_t i = atomic_fetch_add_explicit(&run->state->next, 1, memory_order_relaxed);
    return (moev_slice){.task = i < run->num_tasks ? run->list[i] : NULL};
}

moev_slice moev_next_by_rules(const moev_run *run, void *state, uint32_t hart)
{
    (void) state;
    return moev_rules_next(run, run->state->rules, hart);
}

static uint64_t work(const moev_task *task)
{
    return (uint64_t) task->tokens * task->weight_bytes;
}

/* Gate and up tasks before down tasks, then most work first. Tasks that are
 * equal stay in the order in which they were listed. */
static bool goes_before(const moev_task *a, const moev_task *b, enum moev_order order)
{
    if (a->stage != b->stage) {
        return a->stage == MOEV_GATE_UP;
    }
    if (order != MOEV_ORDER_AS_LISTED && work(a) != work(b)) {
        return work(a) > work(b);
    }
    return a < b;
}

static void sift_down(const moev_task **list, size_t root, size_t count, enum moev_order order)
{
    for (size_t child; (child = 2 * root + 1) < count; root = child) {
        if (child + 1 < count && goes_before(list[child], list[child + 1], order)) {
            child++;
        }
        if (!goes_before(list[root], list[child], order)) {
            return;
        }
        const moev_task *swap = list[root];
        list[root] = list[child];
        list[child] = swap;
    }
}

/* Heapsort, because firmware has no qsort and it needs no extra memory. */
static void sort(const moev_task **list, size_t count, enum moev_order order)
{
    for (size_t root = count / 2; root-- > 0;) {
        sift_down(list, root, count, order);
    }
    for (size_t last = count; last-- > 1;) {
        const moev_task *swap = list[0];
        list[0] = list[last];
        list[last] = swap;
        sift_down(list, 0, last, order);
    }
}

/* The task after the last one that is next to `task` and equal to it for every
 * order. Tasks of one matrix are, so there are far fewer groups than tasks. */
static const moev_task *group_end(const moev_task *task, const moev_task *end)
{
    const moev_task *next = task + 1;
    while (next < end && next->stage == task->stage && work(next) == work(task)) {
        next++;
    }
    return next;
}

/* Puts the tasks in order, by sorting groups of equal tasks. `groups` has room
 * for a pointer to every task. */
static void sort_tasks(const moev_run *run, const moev_task **sorted, const moev_task **groups)
{
    const moev_task *end = run->tasks + run->num_tasks;
    size_t num_groups = 0;
    for (const moev_task *task = run->tasks; task < end; task = group_end(task, end)) {
        groups[num_groups++] = task;
    }
    sort(groups, num_groups, run->schedule->order);
    for (size_t g = 0; g < num_groups; g++) {
        const moev_task *after = group_end(groups[g], end);
        for (const moev_task *task = groups[g]; task < after; task++) {
            *sorted++ = task;
        }
    }
}

/* Turns a b c d e into a e b d c. */
static void alternate(const moev_task **dst, const moev_task *const *sorted, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        dst[i] = sorted[i % 2 ? count - 1 - i / 2 : i / 2];
    }
}

static uint32_t blocks_ahead(const moev_schedule *schedule, uint32_t hart)
{
    return schedule->rules ? schedule->rules->harts[hart].blocks_ahead : schedule->blocks_ahead;
}

/* The size of a block in the schedule, or 0. */
static size_t block_bytes(const moev_schedule *schedule, uint32_t hart)
{
    return schedule->rules ? schedule->rules->harts[hart].block_bytes : schedule->block_bytes;
}

/* The largest block that a hart may use. */
static size_t block_limit(const moev_run *run, uint32_t hart)
{
    size_t fixed = block_bytes(run->schedule, hart);
    return fixed ? fixed : run->workers[hart].fast_bytes / (blocks_ahead(run->schedule, hart) + 1);
}

/* The size of the next block of a task that has `left` bytes to go. The blocks
 * of a task differ by one cut at most, so that none is left with little work.
 * Only bytes after the last place for a cut can make the last one smaller.
 * Returns 0 if the task can't be cut into blocks within the limit. */
static size_t block_size(const moev_task *task, size_t left, size_t limit)
{
    size_t unit = task->cut_bytes;
    if (left <= limit) {
        return left;
    }
    if (unit == 0 || limit < unit) {
        return 0;
    }
    size_t units = (left - 1) / unit + 1;
    size_t blocks = (units - 1) / (limit / unit) + 1;
    return ((units - 1) / blocks + 1) * unit;
}

bool moev_task_fits(const moev_run *run, const moev_task *task, uint32_t hart)
{
    return task->weight_bytes == 0 ||
           block_size(task, task->weight_bytes, block_limit(run, hart)) != 0;
}

moev_status moev_schedule_check(const moev_schedule *schedule, uint32_t num_workers)
{
    if (num_workers == 0 || schedule->blocks_ahead > MOEV_MAX_BLOCKS_AHEAD ||
        schedule->order > MOEV_ORDER_AS_LISTED) {
        return MOEV_ERR_SCHEDULE;
    }
    return schedule->rules ? moev_rules_check(schedule->rules, num_workers) : MOEV_OK;
}

static moev_status check(const moev_run *run)
{
    const moev_schedule *schedule = run->schedule;
    moev_status status = moev_schedule_check(schedule, run->num_workers);
    if (status != MOEV_OK) {
        return status;
    }
    for (uint32_t h = 0; h < run->num_workers; h++) {
        if (block_bytes(schedule, h) >
            run->workers[h].fast_bytes / (blocks_ahead(schedule, h) + 1)) {
            return MOEV_ERR_FAST_MEMORY;
        }
    }
    for (uint32_t i = 0; i < run->num_tasks; i++) {
        const moev_task *task = &run->tasks[i];
        if (task->expert >= run->num_experts || task->stage > MOEV_DOWN ||
            task->kind >= MOEV_NUM_KINDS) {
            return MOEV_ERR_SCHEDULE;
        }
        if (schedule->rules || (i > 0 && task->weight_bytes == task[-1].weight_bytes &&
                                task->cut_bytes == task[-1].cut_bytes)) {
            continue; /* checked with the rules, or already */
        }
        for (uint32_t h = 0; h < run->num_workers; h++) {
            if (!moev_task_fits(run, task, h)) {
                return MOEV_ERR_BLOCK_SIZE;
            }
        }
    }
    return MOEV_OK;
}

static size_t align_up(size_t bytes)
{
    return (bytes + MOEV_WORKSPACE_ALIGN - 1) / MOEV_WORKSPACE_ALIGN * MOEV_WORKSPACE_ALIGN;
}

size_t moev_run_workspace_bytes(uint32_t num_tasks, uint32_t num_experts, uint32_t num_workers)
{
    /* The list is there twice, because mixed order is not made in place. */
    size_t bytes = sizeof(struct moev_run_state) + (size_t) num_tasks * 2 * sizeof(moev_task *) +
                   ((size_t) num_experts + (size_t) num_tasks * 2) * sizeof(atomic_uint);
    return align_up(bytes) + moev_rules_workspace_bytes(num_tasks, num_experts, num_workers);
}

moev_status moev_run_init(moev_run *run, void *workspace)
{
    if ((uintptr_t) workspace % MOEV_WORKSPACE_ALIGN) {
        return MOEV_ERR_SCHEDULE;
    }
    moev_status status = check(run);
    if (status != MOEV_OK) {
        return status;
    }

    /* Largest alignment first, so there are no gaps. */
    struct moev_run_state *s = workspace;
    const moev_task **sorted = (const moev_task **) (s + 1);
    const moev_task **list = sorted + run->num_tasks;
    s->unfinished = (atomic_uint *) (list + run->num_tasks);
    s->started = s->unfinished + run->num_experts;
    s->summed = s->started + run->num_tasks;
    s->rules = NULL;

    atomic_init(&s->next, 0);
    atomic_init(&s->broken_rules, 0);
    for (uint32_t e = 0; e < run->num_experts; e++) {
        atomic_init(&s->unfinished[e], 0);
    }

    size_t gate_up = 0;
    for (uint32_t i = 0; i < run->num_tasks; i++) {
        const moev_task *task = &run->tasks[i];
        atomic_init(&s->started[i], 0);
        atomic_init(&s->summed[i], 0);
        if (task->stage == MOEV_GATE_UP) {
            gate_up++;
            atomic_fetch_add_explicit(&s->unfinished[task->expert], WHOLE, memory_order_relaxed);
        }
    }

    run->state = s;
    run->list = NULL;
    if (run->schedule->rules) {
        size_t used = align_up((size_t) ((char *) (s->summed + run->num_tasks) - (char *) s));
        s->rules = (struct moev_rules_state *) ((char *) workspace + used);
        status = moev_rules_init(run, s->rules);
        if (status != MOEV_OK || !run->schedule->next_task) {
            return status;
        }
    }

    sort_tasks(run, sorted, list);
    run->list = sorted;
    if (run->schedule->order == MOEV_ORDER_MIXED) {
        alternate(list, sorted, gate_up);
        alternate(list + gate_up, sorted + gate_up, run->num_tasks - gate_up);
        run->list = list;
    }
    return MOEV_OK;
}

uint32_t moev_most_slices(const moev_task *task, bool by_tokens)
{
    uint64_t most = 1;
    if (by_tokens && task->cut_tokens) {
        most = ((uint64_t) task->tokens + task->cut_tokens - 1) / task->cut_tokens;
    } else if (!by_tokens && task->cut_bytes) {
        most = task->weight_bytes / task->cut_bytes;
    }
    return most < 1 ? 1 : most < MOEV_MAX_SLICES ? (uint32_t) most : MOEV_MAX_SLICES;
}

/* The end of the first `number` slices of `total` bytes or tokens. */
static size_t slice_end(size_t total, size_t unit, uint32_t number, uint32_t count, bool rounds_up)
{
    size_t units = (rounds_up ? total + unit - 1 : total) / unit;
    return number == count ? total : units * number / count * unit;
}

/* The slice as one block that is not started yet. */
static moev_block whole_slice(moev_slice slice)
{
    const moev_task *task = slice.task;
    moev_block block = {
        .task = task, .slice_bytes = task->weight_bytes, .tokens = task->tokens, .slice = slice};
    if (slice.count <= 1) {
        return block;
    }
    if (slice.by_tokens) {
        size_t unit = task->cut_tokens;
        size_t first = slice_end(task->tokens, unit, slice.number, slice.count, true);
        size_t end = slice_end(task->tokens, unit, slice.number + 1, slice.count, true);
        block.first_token = (uint32_t) first;
        block.tokens = (uint32_t) (end - first);
    } else {
        /* Bytes after the last place for a cut go to the last slice. */
        size_t unit = task->cut_bytes;
        block.offset = slice_end(task->weight_bytes, unit, slice.number, slice.count, false);
        block.slice_bytes =
            slice_end(task->weight_bytes, unit, slice.number + 1, slice.count, false) -
            block.offset;
    }
    return block;
}

/* Before the first block of a slice. False if it must not run. */
static bool start_slice(const moev_run *run, const moev_slice *slice, uint32_t hart)
{
    struct moev_run_state *s = run->state;
    const moev_task *task = slice->task;
    /* Tasks that the rules handed out themselves need no check. */
    if (run->schedule->next_task && s->rules && !moev_rules_allow(run, s->rules, task, hart)) {
        atomic_store_explicit(&s->broken_rules, 1, memory_order_relaxed);
    }
    uint32_t cut = slice->count << 16 | (uint32_t) slice->by_tokens << 31;
    uint32_t started = atomic_fetch_or_explicit(&s->started[task - run->tasks],
                                                cut | 1u << slice->number, memory_order_relaxed);
    if (started && (started >> 16 != cut >> 16 || (started >> slice->number & 1))) {
        atomic_store_explicit(&s->broken_rules, 1, memory_order_relaxed);
        return false;
    }

    if (task->stage == MOEV_DOWN) {
        /* Acquire pairs with the release below: the results of the gate and up
         * tasks are visible once the counter reads 0. */
        if (atomic_load_explicit(&s->unfinished[task->expert], memory_order_acquire) != 0) {
            MOEV_TRACE_BEGIN(hart, WAIT_EXPERT, task->expert);
            bool is_broken = false;
            while (!is_broken &&
                   atomic_load_explicit(&s->unfinished[task->expert], memory_order_acquire) != 0) {
                /* A slice that was not run never finishes. The run is refused anyway. */
                is_broken = atomic_load_explicit(&s->broken_rules, memory_order_relaxed);
            }
            MOEV_TRACE_END(hart, WAIT_EXPERT);
            if (is_broken) {
                return false;
            }
        }
    }
    return true;
}

/* After its last block. */
static void end_slice(const moev_run *run, const moev_slice *slice)
{
    const moev_task *task = slice->task;
    if (task->stage == MOEV_GATE_UP) {
        /* These parts of WHOLE add up to it for every number of slices. */
        uint32_t part =
            WHOLE * (slice->number + 1) / slice->count - WHOLE * slice->number / slice->count;
        atomic_fetch_sub_explicit(&run->state->unfinished[task->expert], part,
                                  memory_order_release);
    }
}

uint32_t moev_sums_lock(const moev_run *run, const moev_block *block)
{
    atomic_uint *summed = &run->state->summed[block->task - run->tasks];
    uint32_t count = atomic_load_explicit(summed, memory_order_relaxed);
    /* Acquire pairs with the release below: this hart sees the sums so far. */
    while ((count & LOCKED) ||
           !atomic_compare_exchange_weak_explicit(summed, &count, count | LOCKED,
                                                  memory_order_acquire, memory_order_relaxed)) {
        count = atomic_load_explicit(summed, memory_order_relaxed);
    }
    return count;
}

void moev_sums_unlock(const moev_run *run, const moev_block *block)
{
    atomic_uint *summed = &run->state->summed[block->task - run->tasks];
    uint32_t count = atomic_load_explicit(summed, memory_order_relaxed);
    atomic_store_explicit(summed, (count & ~(uint32_t) LOCKED) + 1, memory_order_release);
}

/* Where a hart starts in the weights of a slice, from the start of the slice. */
static size_t start_offset(const moev_run *run, const moev_block *slice, uint32_t hart)
{
    const size_t unit = slice->task->cut_bytes;
    size_t cuts = unit ? slice->slice_bytes / unit : 0;
    const moev_schedule *schedule = run->schedule;
    size_t start_apart =
        schedule->rules ? schedule->rules->harts[hart].start_apart : schedule->start_apart;
    size_t apart = cuts ? start_apart % slice->slice_bytes : 0;
    return cuts ? hart * apart / unit % cuts * unit : 0;
}

/* The next task or slice from the schedule. False if there are none left. */
static bool next_slice(const moev_run *run, uint32_t hart, moev_slice *slice)
{
    const moev_schedule *schedule = run->schedule;
    moev_next_task_fn next = schedule->next_task ? schedule->next_task
                             : schedule->rules   ? moev_next_by_rules
                                                 : moev_next_shared;
    for (;;) {
        *slice = next(run, schedule->state, hart);
        if (!slice->task) {
            return false;
        }
        slice->count = slice->count ? slice->count : 1;
        slice->by_tokens = slice->by_tokens && slice->count > 1;
        if (slice->number < slice->count &&
            slice->count <= moev_most_slices(slice->task, slice->by_tokens)) {
            return true;
        }
        /* next_task made a slice that can't exist. */
        atomic_store_explicit(&run->state->broken_rules, 1, memory_order_relaxed);
    }
}

/* Moves on to the next block, and claims a slice if the last one has no blocks
 * left. False if there are no slices left either. */
static bool next_block(const moev_run *run, uint32_t hart, moev_block *block)
{
    moev_block slice;
    size_t done = 0;
    if (block->task && !moev_block_is_last(block)) {
        slice = whole_slice(block->slice);
        done = block->done + block->bytes;
    } else {
        moev_slice next;
        if (!next_slice(run, hart, &next)) {
            return false;
        }
        slice = whole_slice(next);
    }
    /* From the start to the end of the weights, then the part before the start. */
    size_t start = start_offset(run, &slice, hart);
    size_t end = slice.slice_bytes;
    size_t offset = start + done;
    if (offset >= end) {
        offset -= end;
        end = start;
    }
    size_t size = block_size(slice.task, end - offset, block_limit(run, hart));
    if (size == 0) {
        size = end - offset; /* next_task gave the task to a hart that it does not fit on */
    }
    *block = slice;
    block->offset += offset;
    block->bytes = size;
    block->done = done;
    return true;
}

void moev_run_worker(const moev_run *run, uint32_t hart)
{
    const uint32_t ahead = blocks_ahead(run->schedule, hart);
    const moev_worker *worker = &run->workers[hart];

    /* Blocks that are not run yet, oldest at `first`. */
    moev_block blocks[MOEV_MAX_BLOCKS_AHEAD + 1];
    moev_block newest = {.task = NULL};
    uint32_t first = 0;
    uint32_t count = 0;
    bool more = true;
    bool runs = false; /* the slice that the hart is working on */

    /* Looks only once whether the hart is recorded. The weights push most other data out
     * of the caches, so looking again would cost about 1% of the time. */
    const uint32_t traced = moev_trace_is_on(hart) ? hart : MOEV_TRACE_MAX_HARTS;
    MOEV_TRACE_BEGIN(traced, RUN, run->num_tasks);

    for (;;) {
        while (more && count <= ahead) {
            more = next_block(run, hart, &newest);
            if (!more) {
                break;
            }
            /* A block that runs right away gains nothing from a fetch. */
            if (count > 0 && worker->fetch) {
                MOEV_TRACE_BEGIN(traced, FETCH, newest.bytes);
                worker->fetch((const char *) newest.task->weights + newest.offset, newest.bytes);
                MOEV_TRACE_END(traced, FETCH);
            }
            blocks[(first + count++) % (MOEV_MAX_BLOCKS_AHEAD + 1)] = newest;
        }
        if (count == 0) {
            break;
        }

        const moev_block *block = &blocks[first];
        if (block->done == 0) {
            runs = start_slice(run, &block->slice, hart);
            if (runs) {
                MOEV_TRACE_BEGIN(traced, TASK, (uint64_t) (block->task - run->tasks),
                                 block->task->expert, block->task->stage, block->tokens,
                                 block->slice.number, block->slice.count);
            }
        }
        if (runs) {
            MOEV_TRACE_BEGIN(traced, BLOCK, block->offset, block->bytes);
            run->run_block(block, hart, run->context);
            MOEV_TRACE_END(traced, BLOCK);
            if (moev_block_is_last(block)) {
                MOEV_TRACE_END(traced, TASK); /* before down tasks can start */
                end_slice(run, &block->slice);
            }
        }
        first = (first + 1) % (MOEV_MAX_BLOCKS_AHEAD + 1);
        count--;
    }
    MOEV_TRACE_END(traced, RUN);
}

moev_status moev_run_finish(const moev_run *run)
{
    struct moev_run_state *s = run->state;
    if (atomic_load_explicit(&s->broken_rules, memory_order_relaxed)) {
        return MOEV_ERR_TASKS;
    }
    for (uint32_t i = 0; i < run->num_tasks; i++) {
        uint32_t started = atomic_load_explicit(&s->started[i], memory_order_relaxed);
        uint32_t count = started >> 16 & 0x7fff;
        if (count == 0 || (started & UINT16_MAX) != (1u << count) - 1) {
            return MOEV_ERR_TASKS;
        }
    }
    return MOEV_OK;
}
