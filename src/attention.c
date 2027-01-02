#include "moev/attention.h"

#include "float_math.h"
#include "kernels/float_ops.h"
#include "moev/kernel.h"
#include "moev/trace.h"
#include "products.h"
#include "workspace.h"

#include <stdatomic.h>
#include <stdbool.h>

/* The numbers of the matrices for a schedule. */
enum { Q, K, V, O, MATRICES };

struct moev_attention_state {
    _Alignas(MOEV_WORKSPACE_ALIGN) atomic_uint next_head; /* of all tokens */
    _Alignas(MOEV_WORKSPACE_ALIGN) atomic_uint out_of_range;

    moev_products qkv;
    moev_products output;

    int8_t *rows;  /* [token][width]: the inputs, and later the heads' results */
    float *scales; /* [token]: of the rows */
    float *q;      /* [token][width] */
    float *k;      /* the same shape */
    float *v;      /* the same shape */
    float *heads;  /* the same shape: the heads' results */
    float *scores; /* [hart][row_length(capacity)] */
    void *qkv_workspace;
    void *output_workspace;
};

/* Floats from one row of keys to the next. An odd number of cache lines, so that
 * the rows spread over all sets of a cache. */
static size_t row_length(uint32_t capacity)
{
    const size_t line = MOEV_WORKSPACE_ALIGN / sizeof(float);
    return (((size_t) capacity + line - 1) / line | 1) * line;
}

/* keys[head][input][position], with row_length() for each input. */
static float *head_keys(const moev_attention_pass *pass, size_t head)
{
    return pass->cache->memory +
           head * (pass->layer->width / pass->layer->heads) * row_length(pass->cache->capacity);
}

/* values[head][position][input], after all keys. */
static float *head_values(const moev_attention_pass *pass, size_t head)
{
    return head_keys(pass, pass->layer->heads) +
           head * (pass->layer->width / pass->layer->heads) * pass->cache->capacity;
}

size_t moev_attention_cache_bytes(const moev_attention *layer, uint32_t capacity)
{
    size_t used = 0;
    moev_place(NULL, &used, layer->width * (row_length(capacity) + capacity) * sizeof(float));
    return used;
}

/* Divides the workspace, and returns its size. */
static size_t lay_out(struct moev_attention_state *s, char *base, const moev_attention *layer,
                      size_t tokens, uint32_t capacity, uint32_t num_workers)
{
    size_t values = tokens * layer->width;
    size_t panels = moev_panel_count(layer->width);
    size_t used = 0;

    moev_place(base, &used, sizeof *s);
    s->rows = moev_place(base, &used, values);
    s->scales = moev_place(base, &used, tokens * sizeof(float));
    s->q = moev_place(base, &used, values * sizeof(float));
    s->k = moev_place(base, &used, values * sizeof(float));
    s->v = moev_place(base, &used, values * sizeof(float));
    s->heads = moev_place(base, &used, values * sizeof(float));
    s->scores = moev_place(base, &used, num_workers * row_length(capacity) * sizeof(float));
    s->qkv_workspace = moev_place(
        base, &used, moev_products_workspace_bytes(3 * panels, O, (uint32_t) tokens, num_workers));
    s->output_workspace =
        moev_place(base, &used,
                   moev_products_workspace_bytes(panels, MATRICES, (uint32_t) tokens, num_workers));
    return used;
}

size_t moev_attention_workspace_bytes(const moev_attention *layer, uint32_t tokens,
                                      uint32_t capacity, uint32_t num_workers)
{
    struct moev_attention_state unused;
    return lay_out(&unused, NULL, layer, tokens, capacity, num_workers);
}

static bool is_aligned(const void *memory)
{
    return (uintptr_t) memory % MOEV_WORKSPACE_ALIGN == 0;
}

static moev_status check(const moev_attention_pass *pass)
{
    const moev_attention *layer = pass->layer;
    const moev_attention_cache *cache = pass->cache;
    const moev_linear_i8 *matrices[MATRICES] = {&layer->q, &layer->k, &layer->v, &layer->o};

    if (!is_aligned(pass->workspace) || !is_aligned(cache->memory)) {
        return MOEV_ERR_SCHEDULE;
    }
    moev_status status = moev_schedule_check(pass->schedule, pass->num_workers);
    if (status != MOEV_OK) {
        return status;
    }
    if (layer->width == 0 || layer->width > MOEV_MAX_DEPTH || layer->heads == 0 ||
        layer->width % (2 * (size_t) layer->heads) != 0 ||
        (uint64_t) pass->tokens * layer->heads > UINT32_MAX - pass->num_workers) {
        return MOEV_ERR_SHAPE;
    }
    for (int i = 0; i < MATRICES; i++) {
        if (matrices[i]->weights.depth != layer->width ||
            matrices[i]->weights.cols != layer->width) {
            return MOEV_ERR_SHAPE;
        }
    }
    uint32_t most = cache->capacity < layer->positions ? cache->capacity : layer->positions;
    if (cache->length > most || pass->tokens > most - cache->length) {
        return MOEV_ERR_FULL;
    }
    return MOEV_OK;
}

/* What a hart uses for the float parts. */
static const moev_float_ops *float_ops(void)
{
    return moev_float_ops_for_vlen(moev_hart_vlen());
}

/* Ends the run with MOEV_ERR_RANGE if a value was infinite or not a number. */
static void check_range(struct moev_attention_state *s, bool finite)
{
    if (!finite) {
        atomic_store_explicit(&s->out_of_range, 1, memory_order_relaxed);
    }
}

/* Waits for all harts. */
static void wait_for_all(const moev_attention_pass *pass, uint32_t hart)
{
    MOEV_TRACE_BEGIN(hart, BARRIER, pass->num_workers);
    pass->barrier(pass->barrier_context);
    MOEV_TRACE_END(hart, BARRIER);
}

/* The part of `count` tokens or heads that a hart does. */
static moev_share share_of(const moev_attention_pass *pass, size_t count, uint32_t hart)
{
    return moev_share_of(pass->schedule, pass->num_workers, hart, count);
}

/* Sets up the workspace and the first list of tasks. */
static moev_status begin(moev_attention_pass *pass)
{
    const moev_attention *layer = pass->layer;
    struct moev_attention_state *s = pass->workspace;
    pass->state = s;
    lay_out(s, pass->workspace, layer, pass->tokens, pass->cache->capacity, pass->num_workers);
    atomic_init(&s->next_head, 0);
    atomic_init(&s->out_of_range, 0);

    s->qkv = (moev_products){
        .x = s->rows,
        .x_scales = s->scales,
        .rows = pass->tokens,
        .count = 3,
        .products = {{&layer->q, s->q}, {&layer->k, s->k}, {&layer->v, s->v}},
        .first_expert = Q,
        .first_kind = MOEV_KIND_Q,
        .layer_number = pass->layer_number,
        .schedule = pass->schedule,
        .workers = pass->workers,
        .num_workers = pass->num_workers,
    };
    return moev_products_init(&s->qkv, s->qkv_workspace);
}

/* Ends the first list of tasks and sets up the second. */
static moev_status prepare_output(moev_attention_pass *pass)
{
    struct moev_attention_state *s = pass->state;
    moev_status status = moev_run_finish(&s->qkv.run);
    if (status != MOEV_OK) {
        return status;
    }
    s->output = s->qkv;
    s->output.count = 1;
    s->output.products[0].matrix = &pass->layer->o;
    s->output.products[0].out = pass->y;
    s->output.first_expert = O;
    s->output.first_kind = MOEV_KIND_O;
    return moev_products_init(&s->output, s->output_workspace);
}

/* Turns a hart's share of the tokens into int8, for the next matrices. */
static void quantize(const moev_attention_pass *pass, const float *x, uint32_t hart)
{
    const size_t width = pass->layer->width;
    struct moev_attention_state *s = pass->state;
    const moev_share share = share_of(pass, pass->tokens, hart);
    MOEV_TRACE_BEGIN(hart, QUANTIZE, share.begin, share.end - share.begin);
    for (size_t t = share.begin; t < share.end; t++) {
        check_range(
            s, float_ops()->quantize(x + t * width, width, s->rows + t * width, &s->scales[t]));
    }
    MOEV_TRACE_END(hart, QUANTIZE);
}

static void normalize(const moev_attention_pass *pass, uint32_t hart)
{
    const moev_attention *layer = pass->layer;
    const size_t width = layer->width;
    struct moev_attention_state *s = pass->state;
    const moev_share share = share_of(pass, pass->tokens, hart);
    MOEV_TRACE_BEGIN(hart, NORMALIZE, share.begin, share.end - share.begin);
    for (size_t t = share.begin; t < share.end; t++) {
        float *q = s->q + t * width;
        float *k = s->k + t * width;
        check_range(s, float_ops()->normalize(q, layer->q_norm, layer->eps, width, q));
        check_range(s, float_ops()->normalize(k, layer->k_norm, layer->eps, width, k));
    }
    MOEV_TRACE_END(hart, NORMALIZE);
}

/* Rotates q and k and stores the keys and values, for a hart's share of the
 * heads. By head, so that harts share the work for a single token too, and don't
 * write to the same cache lines. */
static void store(const moev_attention_pass *pass, uint32_t hart)
{
    const moev_attention *layer = pass->layer;
    const moev_float_ops *ops = float_ops();
    const struct moev_attention_state *s = pass->state;
    const size_t inputs = layer->width / layer->heads;
    const size_t half = inputs / 2;
    const size_t stride = row_length(pass->cache->capacity);
    const moev_share share = share_of(pass, layer->heads, hart);

    MOEV_TRACE_BEGIN(hart, STORE, share.begin, share.end - share.begin);
    for (size_t head = share.begin; head < share.end; head++) {
        float *keys = head_keys(pass, head);
        float *values = head_values(pass, head);
        for (size_t t = 0; t < pass->tokens; t++) {
            size_t position = pass->cache->length + t;
            size_t first = t * layer->width + head * inputs;
            const float *cosines = layer->cosines + position * half;
            const float *sines = layer->sines + position * half;
            ops->rotate(s->q + first, cosines, sines, half);
            ops->rotate(s->k + first, cosines, sines, half);
            for (size_t i = 0; i < inputs; i++) {
                keys[i * stride + position] = s->k[first + i];
                values[position * inputs + i] = s->v[first + i];
            }
        }
    }
    MOEV_TRACE_END(hart, STORE);
}

/* Computes heads until none are left. */
static void attend(const moev_attention_pass *pass, uint32_t hart)
{
    const moev_attention *layer = pass->layer;
    const moev_float_ops *ops = float_ops();
    struct moev_attention_state *s = pass->state;
    const size_t inputs = layer->width / layer->heads;
    const size_t stride = row_length(pass->cache->capacity);
    const float factor = 1.0f / moev_sqrtf((float) inputs);
    const uint32_t count = pass->tokens * layer->heads;
    float *scores = s->scores + hart * stride;

    /* Everything that the heads read was written before the last barrier. */
    uint32_t i;
    while ((i = atomic_fetch_add_explicit(&s->next_head, 1, memory_order_relaxed)) < count) {
        size_t t = i / layer->heads;
        size_t head = i % layer->heads;
        size_t first = t * layer->width + head * inputs;
        size_t positions = pass->cache->length + t + 1;

        MOEV_TRACE_BEGIN(hart, HEAD, t, head);
        ops->sum_rows(head_keys(pass, head), stride, positions, inputs, s->q + first, factor,
                      scores);
        check_range(s, ops->all_finite(scores, positions)); /* softmax would hide it */
        float total = ops->softmax(scores, positions);
        ops->sum_rows(head_values(pass, head), inputs, inputs, positions, scores, 1.0f / total,
                      s->heads + first);
        MOEV_TRACE_END(hart, HEAD);
    }
}

static void check_results(const moev_attention_pass *pass, uint32_t hart)
{
    const size_t width = pass->layer->width;
    const moev_share share = share_of(pass, pass->tokens, hart);
    check_range(pass->state, float_ops()->all_finite(pass->y + share.begin * width,
                                                     (share.end - share.begin) * width));
}

static moev_status forward(moev_attention_pass *pass, uint32_t hart)
{
    if (hart == 0) {
        pass->status = check(pass);
        if (pass->status == MOEV_OK) {
            MOEV_TRACE_BEGIN(hart, PREPARE, pass->tokens);
            pass->status = begin(pass);
            MOEV_TRACE_END(hart, PREPARE);
        }
    }
    wait_for_all(pass, hart);
    if (pass->status != MOEV_OK) {
        return pass->status;
    }

    quantize(pass, pass->x, hart);
    wait_for_all(pass, hart);
    moev_run_worker(&pass->state->qkv.run, hart);
    wait_for_all(pass, hart);
    moev_status status = MOEV_OK;
    if (hart == 0) {
        MOEV_TRACE_BEGIN(hart, PREPARE, pass->tokens);
        status = prepare_output(pass);
        MOEV_TRACE_END(hart, PREPARE);
    }
    normalize(pass, hart);
    wait_for_all(pass, hart);
    if (hart == 0) {
        pass->status = status;
    }
    store(pass, hart);
    wait_for_all(pass, hart);
    if (pass->status != MOEV_OK) {
        return pass->status;
    }

    if (moev_may_do(pass->schedule, hart, MOEV_KIND_HEADS)) {
        attend(pass, hart);
    }
    wait_for_all(pass, hart);
    quantize(pass, pass->state->heads, hart);
    wait_for_all(pass, hart);
    moev_run_worker(&pass->state->output.run, hart);
    wait_for_all(pass, hart);
    check_results(pass, hart);
    wait_for_all(pass, hart);
    if (hart == 0) {
        pass->status = moev_run_finish(&pass->state->output.run);
        if (pass->status == MOEV_OK &&
            atomic_load_explicit(&pass->state->out_of_range, memory_order_relaxed)) {
            pass->status = MOEV_ERR_RANGE;
        }
        if (pass->status == MOEV_OK) {
            pass->cache->length += pass->tokens;
        }
    }
    wait_for_all(pass, hart);
    return pass->status;
}

moev_status moev_attention_forward(moev_attention_pass *pass, uint32_t hart)
{
    MOEV_TRACE_BEGIN(hart, ATTENTION, pass->cache->length, pass->tokens);
    moev_status status = forward(pass, hart);
    MOEV_TRACE_END(hart, ATTENTION);
    return status;
}
