/* Applies the rules of a schedule (ADR 0022).
 *
 * Equal tasks next to each other form a group, and only groups are sorted. A list
 * is stored as one or more bins. All tasks of a bin belong to the same list and
 * stage, and the same harts may run them, so a hart never searches inside a bin.
 * A bin has one part for each part number that its harts use:
 *
 *   bin > part > piece (some tasks of one group)
 *
 * If tasks are cut, the pieces are in the order in which tasks are handed out. Otherwise
 * they are in sorted order, and mixed order is worked out when a task is taken.
 *
 * Every part has one counter. A hart adds 1 to take the next task from the front
 * or the back, and then looks up which task that is. */
#include "rules.h"

#include <stdalign.h>
#include <stdatomic.h>

#define NONE UINT32_MAX

/* In hundredths. Keeps the sums in slices_for() below 64 bits. */
#define MAX_SHARE_LEFT 10000

typedef struct {
    const moev_task *first;
    uint32_t count;
    uint32_t list;
    uint64_t limits; /* bit n: the limit only[n] allows these tasks */
} group;

typedef struct {
    uint32_t first;  /* task */
    uint32_t slices; /* of each task */
    uint32_t end;    /* slices in this piece and the ones before it */
} piece;

typedef struct {
    /* Slices taken from the front, and in the upper 32 bits those from the back. */
    alignas(MOEV_WORKSPACE_ALIGN) _Atomic uint64_t taken;
    uint32_t owner; /* part number */
    uint32_t count; /* of the slices. A task that is not cut is one */
    uint32_t first_piece;
    uint32_t num_pieces;
} part;

typedef struct {
    uint64_t limits; /* as in its groups */
    uint32_t list;
    enum moev_stage stage;
    uint32_t num_harts; /* that can take from it */
    uint32_t helpers;   /* those of them that take from all parts */
    uint32_t first_part;
    uint32_t num_parts;
} bin;

/* Where a hart is. All of it only moves forward. */
typedef struct {
    alignas(MOEV_WORKSPACE_ALIGN) uint32_t stage;
    uint32_t take;
    uint32_t bin;
    uint32_t visited; /* parts of that bin that are empty */
} cursor;

/* A possible owner of parts, while a bin is divided. */
typedef struct {
    uint64_t speed;
    uint64_t load;
    uint32_t id;
    uint32_t harts;
    uint32_t helpers;
    uint32_t count;
    uint32_t first_link; /* its pieces, as a list */
    uint32_t last_link;
} owner;

typedef struct {
    uint32_t group;
    uint32_t first; /* task */
    uint32_t count;
    uint32_t next;
    uint32_t before;
} link;

struct moev_rules_state {
    uint64_t experts_in_use;
    uint64_t total_tokens; /* of these experts */
    uint32_t num_bins;
    /* No bin, part, piece or link is empty, so there are at most as many as tasks. */
    part *parts;
    cursor *cursors; /* per hart */
    group *groups;
    bin *bins;
    owner *owners; /* per hart */
    piece *pieces;
    link *links;
    uint32_t *given; /* per group: tasks that have a piece */
    uint32_t *rank;  /* per expert: its place among those in use, or NONE */
};

static bool is_of_expert(enum moev_kind kind)
{
    return kind <= MOEV_KIND_DOWN;
}

static bool may_do(const moev_rules *rules, uint32_t hart, enum moev_kind kind)
{
    for (uint32_t i = 0; i < rules->num_only; i++) {
        const moev_only *only = &rules->only[i];
        if ((rules->harts[hart].only >> i & 1) && only->num_conditions == 0 && only->kinds &&
            !(only->kinds >> kind & 1)) {
            return false;
        }
    }
    return true;
}

bool moev_may_do(const moev_schedule *schedule, uint32_t hart, enum moev_kind kind)
{
    return !schedule->rules || may_do(schedule->rules, hart, kind);
}

moev_share moev_share_of(const moev_schedule *schedule, uint32_t num_workers, uint32_t hart,
                         size_t count)
{
    size_t place = hart;
    size_t harts = num_workers;
    if (schedule->rules) {
        if (!may_do(schedule->rules, hart, MOEV_KIND_SHARES)) {
            return (moev_share){0, 0};
        }
        harts = 0;
        for (uint32_t h = 0; h < num_workers; h++) {
            place = h == hart ? harts : place;
            harts += may_do(schedule->rules, h, MOEV_KIND_SHARES);
        }
    }
    return (moev_share){count * place / harts, count * (place + 1) / harts};
}

static bool are_valid(const moev_condition *when, uint32_t count)
{
    for (uint32_t c = 0; c < count; c++) {
        if (when[c].fact >= MOEV_NUM_FACTS || when[c].compare >= MOEV_NUM_COMPARES ||
            (when[c].fact == MOEV_FACT_LOAD && when[c].compare == MOEV_ONE_OF)) {
            return false;
        }
    }
    return true;
}

static bool is_list_valid(const moev_list *list, bool is_last)
{
    if ((list->num_conditions == 0) != is_last || list->order > MOEV_ORDER_AS_LISTED ||
        list->divide >= MOEV_NUM_DIVIDES || list->slices > MOEV_MAX_SLICES ||
        list->share_left > MAX_SHARE_LEFT || (list->slices && list->share_left)) {
        return false;
    }
    return are_valid(list->when, list->num_conditions);
}

/* The first time that a hart takes from a list, or NULL if it never does. */
static const moev_take *find_take(const moev_hart_rules *hart, uint32_t list)
{
    for (uint32_t t = 0; t < hart->num_takes; t++) {
        if (hart->takes[t].list == list) {
            return &hart->takes[t];
        }
    }
    return NULL;
}

static bool is_hart_valid(const moev_rules *rules, const moev_hart_rules *hart)
{
    if ((rules->num_only < MOEV_MAX_ONLY && hart->only >> rules->num_only) ||
        hart->speed > UINT16_MAX || hart->blocks_ahead > MOEV_MAX_BLOCKS_AHEAD) {
        return false;
    }
    for (uint32_t t = 0; t < hart->num_takes; t++) {
        const moev_take *take = &hart->takes[t];
        if (take->list >= rules->num_lists || take->part >= rules->num_harts ||
            find_take(hart, take->list)->part != take->part) {
            return false;
        }
    }
    return true;
}

moev_status moev_rules_check(const moev_rules *rules, uint32_t num_workers)
{
    if (rules->num_harts != num_workers || rules->num_lists == 0 ||
        rules->num_only > MOEV_MAX_ONLY) {
        return MOEV_ERR_SCHEDULE;
    }
    for (uint32_t i = 0; i < rules->num_lists; i++) {
        if (!is_list_valid(&rules->lists[i], i + 1 == rules->num_lists)) {
            return MOEV_ERR_SCHEDULE;
        }
    }
    for (uint32_t i = 0; i < rules->num_only; i++) {
        if (rules->only[i].kinds >> MOEV_NUM_KINDS ||
            !are_valid(rules->only[i].when, rules->only[i].num_conditions)) {
            return MOEV_ERR_SCHEDULE;
        }
    }
    bool heads = false;
    bool shares = false;
    for (uint32_t h = 0; h < rules->num_harts; h++) {
        if (!is_hart_valid(rules, &rules->harts[h])) {
            return MOEV_ERR_SCHEDULE;
        }
        heads |= may_do(rules, h, MOEV_KIND_HEADS);
        shares |= may_do(rules, h, MOEV_KIND_SHARES);
    }
    return heads && shares ? MOEV_OK : MOEV_ERR_NO_WORKER;
}

/* Divides the workspace, and returns its size. Every array starts on its own cache
 * line. */
static size_t lay_out(struct moev_rules_state *s, char *base, size_t tasks, size_t experts,
                      size_t workers)
{
    size_t used = 0;
#define PLACE(bytes)                                                                               \
    (void *) (base ? base + used : NULL);                                                          \
    used += ((bytes) + MOEV_WORKSPACE_ALIGN - 1) / MOEV_WORKSPACE_ALIGN * MOEV_WORKSPACE_ALIGN
    used += (sizeof *s + MOEV_WORKSPACE_ALIGN - 1) / MOEV_WORKSPACE_ALIGN * MOEV_WORKSPACE_ALIGN;
    s->parts = PLACE(tasks * sizeof *s->parts);
    s->cursors = PLACE(workers * sizeof *s->cursors);
    s->groups = PLACE(tasks * sizeof *s->groups);
    s->bins = PLACE(tasks * sizeof *s->bins);
    s->owners = PLACE(workers * sizeof *s->owners);
    s->pieces = PLACE(tasks * sizeof *s->pieces);
    s->links = PLACE(tasks * sizeof *s->links);
    s->given = PLACE(tasks * sizeof *s->given);
    s->rank = PLACE(experts * sizeof *s->rank);
#undef PLACE
    return used;
}

size_t moev_rules_workspace_bytes(uint32_t num_tasks, uint32_t num_experts, uint32_t num_workers)
{
    struct moev_rules_state unused;
    return lay_out(&unused, NULL, num_tasks, num_experts, num_workers);
}

static bool cuts(const moev_list *list)
{
    return list->slices > 1 || list->share_left;
}

static uint64_t work(const moev_task *task)
{
    return (uint64_t) task->tokens * task->weight_bytes;
}

static bool compares(uint64_t a, enum moev_compare compare, uint64_t b)
{
    switch (compare) {
    case MOEV_LESS:
        return a < b;
    case MOEV_AT_MOST:
        return a <= b;
    case MOEV_EQUAL:
        return a == b;
    case MOEV_AT_LEAST:
        return a >= b;
    case MOEV_MORE:
        return a > b;
    case MOEV_NOT_EQUAL:
        return a != b;
    default:
        return a < 32 && (b >> a & 1);
    }
}

static bool holds(const moev_run *run, const struct moev_rules_state *s, const moev_task *task,
                  const moev_condition *c)
{
    switch (c->fact) {
    case MOEV_FACT_TOKENS:
        return compares(task->tokens, c->compare, c->value);
    case MOEV_FACT_LOAD: /* no overflow, because a layer refuses 2^32 tokens in all */
        return compares(task->tokens * s->experts_in_use * 100, c->compare,
                        c->value * s->total_tokens);
    case MOEV_FACT_BATCH_TOKENS:
        return compares(run->batch_tokens, c->compare, c->value);
    case MOEV_FACT_EXPERT:
        return is_of_expert(task->kind) && compares(task->expert, c->compare, c->value);
    case MOEV_FACT_LAYER:
        return compares(run->layer, c->compare, c->value);
    default:
        return compares(task->kind, c->compare, c->value);
    }
}

static bool all_hold(const moev_run *run, const struct moev_rules_state *s, const moev_task *task,
                     const moev_condition *when, uint32_t count)
{
    uint32_t c = 0;
    while (c < count && holds(run, s, task, &when[c])) {
        c++;
    }
    return c == count;
}

static bool allows(const moev_run *run, const struct moev_rules_state *s, const moev_only *only,
                   const moev_task *task)
{
    if (only->num_conditions > 0 && !all_hold(run, s, task, only->when, only->num_conditions)) {
        return true;
    }
    if (only->kinds && !(only->kinds >> task->kind & 1)) {
        return false;
    }
    return only->num_experts == 0 || !is_of_expert(task->kind) ||
           (task->expert >= only->first_expert &&
            task->expert - only->first_expert < only->num_experts);
}

static uint32_t list_of(const moev_run *run, const struct moev_rules_state *s,
                        const moev_task *task)
{
    const moev_rules *rules = run->schedule->rules;
    uint32_t i = 0;
    for (; i + 1 < rules->num_lists; i++) {
        const moev_list *list = &rules->lists[i];
        if (all_hold(run, s, task, list->when, list->num_conditions)) {
            break;
        }
    }
    return i;
}

bool moev_rules_allow(const moev_run *run, const struct moev_rules_state *s, const moev_task *task,
                      uint32_t hart)
{
    const moev_rules *rules = run->schedule->rules;
    for (uint32_t i = 0; i < rules->num_only; i++) {
        if ((rules->harts[hart].only >> i & 1) && !allows(run, s, &rules->only[i], task)) {
            return false;
        }
    }
    return find_take(&rules->harts[hart], list_of(run, s, task)) != NULL;
}

/* Counts the experts in use and their tokens. */
static void count_experts(const moev_run *run, struct moev_rules_state *s)
{
    s->experts_in_use = 0;
    s->total_tokens = 0;
    for (uint32_t e = 0; e < run->num_experts; e++) {
        s->rank[e] = NONE;
    }
    for (uint32_t i = 0; i < run->num_tasks; i++) {
        const moev_task *task = &run->tasks[i];
        if (s->rank[task->expert] == NONE) {
            s->rank[task->expert] = (uint32_t) s->experts_in_use++;
            s->total_tokens += task->tokens;
        }
    }
}

static bool are_equal(const moev_task *a, const moev_task *b)
{
    return a->expert == b->expert && a->stage == b->stage && a->kind == b->kind &&
           a->tokens == b->tokens && a->weight_bytes == b->weight_bytes &&
           a->cut_bytes == b->cut_bytes;
}

/* Leaves out the limits that make no difference for a list: groups that the same harts
 * may run get the same limits, and so go to the same bin. */
static uint64_t limits_that_count(const moev_rules *rules, uint32_t list, uint64_t limits)
{
    uint64_t found = 0;
    for (uint32_t h = 0; h < rules->num_harts; h++) {
        const moev_hart_rules *hart = &rules->harts[h];
        if ((limits & hart->only) == hart->only && find_take(hart, list)) {
            found |= hart->only;
        }
    }
    return found;
}

static uint32_t make_groups(const moev_run *run, struct moev_rules_state *s)
{
    const moev_rules *rules = run->schedule->rules;
    const moev_task *end = run->tasks + run->num_tasks;
    uint32_t count = 0;
    for (const moev_task *task = run->tasks, *next; task < end; task = next) {
        for (next = task + 1; next < end && are_equal(task, next); next++) {
        }
        uint64_t limits = 0;
        for (uint32_t i = 0; i < rules->num_only; i++) {
            limits |= (uint64_t) allows(run, s, &rules->only[i], task) << i;
        }
        uint32_t list = list_of(run, s, task);
        s->groups[count++] = (group){
            .first = task,
            .count = (uint32_t) (next - task),
            .list = list,
            .limits = limits_that_count(rules, list, limits),
        };
    }
    return count;
}

static bool same_bin(const group *a, const group *b)
{
    return a->list == b->list && a->first->stage == b->first->stage && a->limits == b->limits;
}

/* By bin, and then in the order of the list. Mixed order starts from largest first. */
static bool goes_before(const group *a, const group *b, const moev_rules *rules)
{
    if (a->list != b->list) {
        return a->list < b->list;
    }
    if (a->first->stage != b->first->stage) {
        return a->first->stage < b->first->stage;
    }
    if (a->limits != b->limits) {
        return a->limits > b->limits;
    }
    if (rules->lists[a->list].order != MOEV_ORDER_AS_LISTED && work(a->first) != work(b->first)) {
        return work(a->first) > work(b->first);
    }
    return a->first < b->first;
}

static void sift_down(group *groups, size_t root, size_t count, const moev_rules *rules)
{
    for (size_t child; (child = 2 * root + 1) < count; root = child) {
        if (child + 1 < count && goes_before(&groups[child], &groups[child + 1], rules)) {
            child++;
        }
        if (!goes_before(&groups[root], &groups[child], rules)) {
            return;
        }
        group swap = groups[root];
        groups[root] = groups[child];
        groups[child] = swap;
    }
}

/* Heapsort, as in schedule.c. */
static void sort(group *groups, size_t count, const moev_rules *rules)
{
    for (size_t root = count / 2; root-- > 0;) {
        sift_down(groups, root, count, rules);
    }
    for (size_t last = count; last-- > 1;) {
        group swap = groups[0];
        groups[0] = groups[last];
        groups[last] = swap;
        sift_down(groups, 0, last, rules);
    }
}

static bool helps_with(const moev_hart_rules *hart, uint32_t list)
{
    for (uint32_t t = 0; t < hart->num_takes; t++) {
        if (hart->takes[t].list == list && hart->takes[t].help) {
            return true;
        }
    }
    return false;
}

static bool may_take(const bin *b, const moev_hart_rules *hart)
{
    return (b->limits & hart->only) == hart->only;
}

/* Finds the harts that can take from a bin, and the owners of its parts, in the
 * order of their numbers. Returns the number of owners. */
static uint32_t find_owners(const moev_rules *rules, struct moev_rules_state *s, bin *b)
{
    for (uint32_t i = 0; i < rules->num_harts; i++) {
        s->owners[i] = (owner){.speed = 0};
    }
    b->num_harts = 0;
    b->helpers = 0;
    for (uint32_t h = 0; h < rules->num_harts; h++) {
        const moev_hart_rules *hart = &rules->harts[h];
        const moev_take *take = find_take(hart, b->list);
        if (may_take(b, hart) && take) {
            bool helps = helps_with(hart, b->list);
            b->num_harts++;
            b->helpers += helps;
            s->owners[take->part].harts++;
            s->owners[take->part].helpers += helps;
            s->owners[take->part].speed += hart->speed ? hart->speed : 1;
        }
    }
    uint32_t count = 0;
    for (uint32_t i = 0; i < rules->num_harts; i++) {
        if (s->owners[i].harts) {
            owner o = s->owners[i];
            o.id = i;
            o.first_link = NONE;
            o.last_link = NONE;
            s->owners[count++] = o;
        }
    }
    return count;
}

/* Whether every hart that can take from a bin can hold the blocks of its tasks. */
static bool all_fit(const moev_run *run, const bin *b, const group *first, const group *end)
{
    const moev_rules *rules = run->schedule->rules;
    for (const group *g = first; g < end; g++) {
        if (g > first && g->first->weight_bytes == g[-1].first->weight_bytes &&
            g->first->cut_bytes == g[-1].first->cut_bytes) {
            continue;
        }
        for (uint32_t h = 0; h < rules->num_harts; h++) {
            const moev_hart_rules *hart = &rules->harts[h];
            if (may_take(b, hart) && find_take(hart, b->list) &&
                !moev_task_fits(run, g->first, h)) {
                return false;
            }
        }
    }
    return true;
}

static void give(struct moev_rules_state *s, owner *o, uint32_t group_index, uint32_t count,
                 uint32_t *num_links)
{
    o->count += count;
    o->load += count * work(s->groups[group_index].first);
    if (o->last_link != NONE && s->links[o->last_link].group == group_index) {
        s->links[o->last_link].count += count;
        return;
    }
    uint32_t new = (*num_links)++;
    s->links[new] =
        (link){.group = group_index, .count = count, .next = NONE, .before = o->last_link};
    if (o->last_link == NONE) {
        o->first_link = new;
    } else {
        s->links[o->last_link].next = new;
    }
    o->last_link = new;
}

/* Gives the tasks of the groups from `first` up to `end` to the owners. */
static void divide(struct moev_rules_state *s, const moev_list *list, uint32_t first, uint32_t end,
                   uint32_t num_owners)
{
    uint32_t num_links = 0;
    for (uint32_t g = first; g < end; g++) {
        const moev_task *task = s->groups[g].first;
        const uint32_t count = s->groups[g].count;
        if (num_owners == 1 || list->divide == MOEV_DIVIDE_EXPERTS) {
            give(s, &s->owners[s->rank[task->expert] % num_owners], g, count, &num_links);
            continue;
        }
        for (uint32_t i = 0; i < count; i++) {
            owner *best = &s->owners[0];
            for (owner *o = best + 1; o < s->owners + num_owners; o++) {
                if ((o->load + work(task)) * best->speed < (best->load + work(task)) * o->speed) {
                    best = o;
                }
            }
            give(s, best, g, 1, &num_links);
        }
    }
}

/* The number of slices for a task, if there is so much work left from this task to the end
 * of its part, which belongs to so many harts. */
static uint32_t slices_for(const moev_list *list, const moev_task *task, uint64_t left,
                           uint32_t harts)
{
    uint32_t most = moev_most_slices(task, list->by_tokens);
    if (list->slices) {
        return list->slices < most ? list->slices : most;
    }
    if (!list->by_tokens && task->weight_bytes / MOEV_SMALLEST_SLICE < most) {
        most = (uint32_t) (task->weight_bytes / MOEV_SMALLEST_SLICE);
    }
    uint64_t mine = work(task);
    for (; left >> 40; left >>= 1) {
        mine >>= 1;
    }
    uint32_t count = 1;
    while (count < most && mine * harts * 100 > count * list->share_left * left) {
        count++;
    }
    return count;
}

static uint32_t add_piece(struct moev_rules_state *s, const part *p, uint32_t *num_pieces,
                          piece next)
{
    if (*num_pieces > p->first_piece && s->pieces[*num_pieces - 1].slices == next.slices) {
        piece *last = &s->pieces[*num_pieces - 1];
        uint32_t begin = *num_pieces - 1 > p->first_piece ? last[-1].end : 0;
        if (last->first + (last->end - begin) / last->slices == next.first) {
            last->end = next.end;
            return next.end;
        }
    }
    s->pieces[(*num_pieces)++] = next;
    return next.end;
}

/* Stores the tasks of an owner in the order of the list, and cuts them. Returns the number
 * of slices. */
static uint32_t cut(const moev_run *run, struct moev_rules_state *s, const moev_list *list,
                    const bin *b, const owner *o, const part *p, uint32_t *num_pieces)
{
    bool is_shared = o->harts > 1 || b->helpers > o->helpers;
    bool is_mixed = list->order == MOEV_ORDER_MIXED;
    uint64_t left = o->load;
    uint32_t end = 0;
    uint32_t front = o->first_link;
    uint32_t back = o->last_link;
    for (uint32_t i = 0; i < o->count; i++) { /* a b c d e becomes a e b d c */
        uint32_t *from = is_mixed && i % 2 ? &back : &front;
        link *l = &s->links[*from];
        l->count--;
        uint32_t first = from == &front ? l->first++ : l->first + l->count;
        const moev_task *task = &run->tasks[first];
        uint32_t slices = list->slices || is_shared ? slices_for(list, task, left, o->harts) : 1;
        left -= work(task);
        end = add_piece(s, p, num_pieces,
                        (piece){.first = first, .slices = slices, .end = end + slices});
        if (l->count == 0) {
            *from = from == &front ? l->next : l->before;
        }
    }
    return end;
}

/* Stores what every owner got as a part of the bin. */
static void store_parts(const moev_run *run, struct moev_rules_state *s, bin *b,
                        uint32_t num_owners, uint32_t *num_parts, uint32_t *num_pieces)
{
    const moev_list *list = &run->schedule->rules->lists[b->list];
    b->first_part = *num_parts;
    for (const owner *o = s->owners; o < s->owners + num_owners; o++) {
        if (o->count == 0) {
            continue;
        }
        part *p = &s->parts[(*num_parts)++];
        atomic_init(&p->taken, 0);
        p->owner = o->id;
        p->count = o->count;
        p->first_piece = *num_pieces;
        for (uint32_t i = o->first_link; i != NONE; i = s->links[i].next) {
            link *l = &s->links[i];
            l->first = (uint32_t) (s->groups[l->group].first - run->tasks) + s->given[l->group];
            s->given[l->group] += l->count;
        }
        if (cuts(list)) {
            p->count = cut(run, s, list, b, o, p, num_pieces);
        } else {
            uint32_t end = 0;
            for (uint32_t i = o->first_link; i != NONE; i = s->links[i].next) {
                const link *l = &s->links[i];
                end += l->count;
                s->pieces[(*num_pieces)++] = (piece){.first = l->first, .slices = 1, .end = end};
            }
        }
        p->num_pieces = *num_pieces - p->first_piece;
    }
    b->num_parts = *num_parts - b->first_part;
}

moev_status moev_rules_init(const moev_run *run, struct moev_rules_state *s)
{
    const moev_rules *rules = run->schedule->rules;
    if (run->num_tasks > UINT32_MAX / MOEV_MAX_SLICES) {
        return MOEV_ERR_SCHEDULE;
    }
    lay_out(s, (char *) s, run->num_tasks, run->num_experts, run->num_workers);
    for (uint32_t h = 0; h < run->num_workers; h++) {
        s->cursors[h] = (cursor){.stage = MOEV_GATE_UP};
    }
    count_experts(run, s);
    uint32_t num_groups = make_groups(run, s);
    sort(s->groups, num_groups, rules);

    uint32_t num_parts = 0;
    uint32_t num_pieces = 0;
    s->num_bins = 0;
    for (uint32_t first = 0, end; first < num_groups; first = end) {
        for (end = first; end < num_groups && same_bin(&s->groups[first], &s->groups[end]); end++) {
            s->given[end] = 0;
        }
        bin b = {.limits = s->groups[first].limits,
                 .list = s->groups[first].list,
                 .stage = s->groups[first].first->stage};
        uint32_t num_owners = find_owners(rules, s, &b);
        if (num_owners == 0) {
            return MOEV_ERR_NO_WORKER;
        }
        if (!all_fit(run, &b, &s->groups[first], &s->groups[end])) {
            return MOEV_ERR_BLOCK_SIZE;
        }
        divide(s, &rules->lists[b.list], first, end, num_owners);
        store_parts(run, s, &b, num_owners, &num_parts, &num_pieces);

        /* Harts start with tasks that few others may run, and leave the rest to
         * those who have nothing else. */
        uint32_t place = s->num_bins++;
        for (; place > 0 && s->bins[place - 1].list == b.list &&
               s->bins[place - 1].stage == b.stage && s->bins[place - 1].num_harts > b.num_harts;
             place--) {
            s->bins[place] = s->bins[place - 1];
        }
        s->bins[place] = b;
    }
    return MOEV_OK;
}

/* Which slice has place `i` in a part. */
static moev_slice slice_at(const moev_run *run, const struct moev_rules_state *s, const part *p,
                           uint32_t i)
{
    const piece *pieces = s->pieces + p->first_piece;
    uint32_t low = 0;
    uint32_t high = p->num_pieces - 1;
    while (low < high) {
        uint32_t middle = (low + high) / 2;
        if (i < pieces[middle].end) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    uint32_t place = i - (low ? pieces[low - 1].end : 0);
    uint32_t count = pieces[low].slices;
    return (moev_slice){.task = run->tasks + pieces[low].first + place / count,
                        .number = place % count,
                        .count = count};
}

static moev_slice take(const moev_run *run, struct moev_rules_state *s, part *p,
                       const moev_list *list, bool from_back)
{
    /* The tasks were written before the harts started, so the counter does not
     * have to order any other memory access. */
    uint64_t taken = atomic_load_explicit(&p->taken, memory_order_relaxed);
    if ((taken & UINT32_MAX) + (taken >> 32) >= p->count) {
        return (moev_slice){0}; /* without writing to a cache line that others read */
    }
    taken = atomic_fetch_add_explicit(&p->taken, from_back ? 1ull << 32 : 1, memory_order_relaxed);
    uint64_t front = taken & UINT32_MAX;
    uint64_t back = taken >> 32;
    if (front + back >= p->count) {
        return (moev_slice){0};
    }
    uint32_t i = (uint32_t) (from_back ? p->count - 1 - back : front);
    if (list->order == MOEV_ORDER_MIXED && !cuts(list)) { /* a b c d e becomes a e b d c */
        i = i % 2 ? p->count - 1 - i / 2 : i / 2;
    }
    moev_slice slice = slice_at(run, s, p, i);
    slice.by_tokens = list->by_tokens;
    return slice;
}

/* The next task from a bin, from the hart's own part first. */
static moev_slice take_from_bin(const moev_run *run, struct moev_rules_state *s, const bin *b,
                                const moev_take *from, uint32_t hart)
{
    const moev_list *list = &run->schedule->rules->lists[b->list];
    part *parts = s->parts + b->first_part;

    /* The first part whose owner has this number or a higher one. */
    uint32_t low = 0;
    uint32_t high = b->num_parts;
    while (low < high) {
        uint32_t middle = (low + high) / 2;
        if (parts[middle].owner < from->part) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    bool has_own = low < b->num_parts && parts[low].owner == from->part;
    uint32_t most = from->help ? b->num_parts : has_own;
    for (uint32_t *visited = &s->cursors[hart].visited; *visited < most; ++*visited) {
        part *p = &parts[(low + *visited) % b->num_parts];
        moev_slice slice = take(run, s, p, list, from->from_back);
        if (slice.task) {
            return slice;
        }
    }
    return (moev_slice){0};
}

moev_slice moev_rules_next(const moev_run *run, struct moev_rules_state *s, uint32_t hart)
{
    const moev_hart_rules *rules = &run->schedule->rules->harts[hart];
    cursor *c = &s->cursors[hart];
    for (; c->stage <= MOEV_DOWN; c->stage++, c->take = 0) {
        for (; c->take < rules->num_takes; c->take++, c->bin = 0) {
            const moev_take *from = &rules->takes[c->take];
            for (; c->bin < s->num_bins; c->bin++, c->visited = 0) {
                const bin *b = &s->bins[c->bin];
                if (b->list != from->list || b->stage != c->stage || !may_take(b, rules)) {
                    continue;
                }
                moev_slice slice = take_from_bin(run, s, b, from, hart);
                if (slice.task) {
                    return slice;
                }
            }
        }
    }
    return (moev_slice){0};
}
