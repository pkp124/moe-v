#include "kernels/float_ops.h"
#include "moev/kernel.h"
#include "moev/model.h"
#include "moev/trace.h"
#include "products.h"
#include "workspace.h"

#include <stdatomic.h>
#include <stdbool.h>

/* The number of the output matrix for a schedule, after the four of attention. */
enum { OUTPUT_EXPERT = 4 };

struct moev_model_state {
    atomic_uint out_of_range;

    float *x;     /* [token][width]: what goes through the layers */
    float *h;     /* [token][width]: x, normalized for the next step */
    float *y;     /* [token][width]: the result of a step */
    int8_t *last; /* [width]: the last row of h */
    float *scale; /* of `last` */
    void *shared; /* workspace of one step at a time */

    /* Hart 0 fills one in while no hart uses it: the harts are then between the
     * barrier after one kind of step and the one before the next of that kind. */
    moev_attention_cache cache; /* of one layer */
    moev_attention_pass attention;
    moev_moe_pass moe;
    moev_products output;
};

size_t moev_model_cache_bytes(const moev_model *model, uint32_t capacity)
{
    return model->num_layers * moev_attention_cache_bytes(&model->layers[0].attention, capacity);
}

static size_t largest(size_t a, size_t b)
{
    return a > b ? a : b;
}

/* Divides the workspace, and returns its size. */
static size_t lay_out(struct moev_model_state *s, char *base, const moev_model *model,
                      uint32_t num_tokens, uint32_t capacity, uint32_t num_workers)
{
    const moev_model_layer *layer = &model->layers[0]; /* all have the same sizes */
    size_t row_bytes = model->width * sizeof(float);
    size_t used = 0;

    moev_place(base, &used, sizeof *s);
    s->x = moev_place(base, &used, num_tokens * row_bytes);
    s->h = moev_place(base, &used, num_tokens * row_bytes);
    s->y = moev_place(base, &used, num_tokens * row_bytes);
    s->last = moev_place(base, &used, model->width);
    s->scale = moev_place(base, &used, sizeof(float));

    size_t attention =
        moev_attention_workspace_bytes(&layer->attention, num_tokens, capacity, num_workers);
    size_t moe = moev_moe_workspace_bytes(&layer->moe, num_tokens, num_workers);
    size_t output = moev_products_workspace_bytes(moev_panel_count(model->words), OUTPUT_EXPERT + 1,
                                                  1, num_workers);
    s->shared = moev_place(base, &used, largest(attention, largest(moe, output)));
    return used;
}

size_t moev_model_workspace_bytes(const moev_model *model, uint32_t num_tokens, uint32_t capacity,
                                  uint32_t num_workers)
{
    struct moev_model_state unused;
    return lay_out(&unused, NULL, model, num_tokens, capacity, num_workers);
}

static const moev_float_ops *float_ops(void)
{
    return moev_float_ops_for_vlen(moev_hart_vlen());
}

static void wait_for_all(const moev_model_pass *pass, uint32_t hart)
{
    MOEV_TRACE_BEGIN(hart, BARRIER, pass->num_workers);
    pass->barrier(pass->barrier_context);
    MOEV_TRACE_END(hart, BARRIER);
}

/* Ends the run with MOEV_ERR_RANGE if a value was infinite or not a number. */
static void check_range(struct moev_model_state *s, bool finite)
{
    if (!finite) {
        atomic_store_explicit(&s->out_of_range, 1, memory_order_relaxed);
    }
}

static moev_status begin(moev_model_pass *pass)
{
    const moev_model *model = pass->model;
    if ((uintptr_t) pass->workspace % MOEV_WORKSPACE_ALIGN != 0) {
        return MOEV_ERR_SCHEDULE;
    }
    if (pass->num_tokens == 0) {
        return MOEV_ERR_TOKEN;
    }
    for (uint32_t t = 0; t < pass->num_tokens; t++) {
        if (pass->tokens[t] >= model->words) {
            return MOEV_ERR_TOKEN;
        }
    }
    moev_status status = moev_schedule_check(pass->matrix_schedule, pass->num_workers);
    if (status == MOEV_OK) {
        status = moev_schedule_check(pass->moe_schedule, pass->num_workers);
    }
    if (status != MOEV_OK) {
        return status;
    }
    struct moev_model_state *s = pass->workspace;
    lay_out(s, pass->workspace, model, pass->num_tokens, pass->cache->capacity, pass->num_workers);
    atomic_init(&s->out_of_range, 0);
    s->attention = (moev_attention_pass){
        .x = s->h,
        .y = s->y,
        .tokens = pass->num_tokens,
        .cache = &s->cache,
        .schedule = pass->matrix_schedule,
        .workers = pass->workers,
        .num_workers = pass->num_workers,
        .barrier = pass->barrier,
        .barrier_context = pass->barrier_context,
        .workspace = s->shared,
    };
    s->moe = (moev_moe_pass){
        .x = s->h,
        .y = s->y,
        .tokens = pass->num_tokens,
        .schedule = pass->moe_schedule,
        .workers = pass->workers,
        .num_workers = pass->num_workers,
        .barrier = pass->barrier,
        .barrier_context = pass->barrier_context,
        .workspace = s->shared,
    };
    pass->state = s;
    return MOEV_OK;
}

/* Attention of this layer comes next. */
static void prepare_attention(moev_model_pass *pass, uint32_t layer)
{
    struct moev_model_state *s = pass->state;
    const moev_attention *attention = &pass->model->layers[layer].attention;
    const moev_attention_cache *all = pass->cache;
    size_t floats = moev_attention_cache_bytes(attention, all->capacity) / sizeof(float);
    s->cache = (moev_attention_cache){
        .memory = all->memory + layer * floats, .capacity = all->capacity, .length = all->length};
    s->attention.layer = attention;
    s->attention.layer_number = layer;
}

/* For a hart's share of the tokens: adds the result of the last step to x, or starts
 * x if there was none, and normalizes it for the next. */
static void between_steps(const moev_model_pass *pass, uint32_t hart, bool first, const float *norm)
{
    const moev_model *model = pass->model;
    const moev_float_ops *ops = float_ops();
    const size_t width = model->width;
    struct moev_model_state *s = pass->state;
    const moev_share share =
        moev_share_of(pass->matrix_schedule, pass->num_workers, hart, pass->num_tokens);
    MOEV_TRACE_BEGIN(hart, ADD_NORMALIZE, share.begin, share.end - share.begin);
    for (size_t t = share.begin; t < share.end; t++) {
        float *x = s->x + t * width;
        if (first) {
            const float *embedding = model->embeddings + pass->tokens[t] * width;
            ops->copy((int8_t *) x, (const int8_t *) embedding, width * sizeof *x);
        } else {
            ops->add_scaled(x, s->y + t * width, 1.0f, width);
        }
        check_range(s, ops->normalize(x, norm, model->eps, width, s->h + t * width));
    }
    MOEV_TRACE_END(hart, ADD_NORMALIZE);
}

/* Sets up the output matrix, for the last token only. */
static moev_status prepare_output(moev_model_pass *pass)
{
    const moev_model *model = pass->model;
    struct moev_model_state *s = pass->state;
    const float *last = s->h + (size_t) (pass->num_tokens - 1) * model->width;
    check_range(s, float_ops()->quantize(last, model->width, s->last, s->scale));
    s->output = (moev_products){
        .x = s->last,
        .x_scales = s->scale,
        .rows = 1,
        .count = 1,
        .products = {{&model->output, pass->scores}},
        .first_expert = OUTPUT_EXPERT,
        .first_kind = MOEV_KIND_OUTPUT,
        .layer_number = model->num_layers, /* after the last one */
        .schedule = pass->matrix_schedule,
        .workers = pass->workers,
        .num_workers = pass->num_workers,
    };
    return moev_products_init(&s->output, s->shared);
}

static moev_status finish(moev_model_pass *pass)
{
    struct moev_model_state *s = pass->state;
    const uint32_t words = pass->model->words;
    moev_status status = moev_run_finish(&s->output.run);
    if (status != MOEV_OK) {
        return status;
    }
    check_range(s, float_ops()->all_finite(pass->scores, words));
    if (atomic_load_explicit(&s->out_of_range, memory_order_relaxed)) {
        return MOEV_ERR_RANGE;
    }
    pass->next = 0;
    for (uint32_t w = 1; w < words; w++) {
        if (pass->scores[w] > pass->scores[pass->next]) {
            pass->next = w;
        }
    }
    pass->cache->length += pass->num_tokens;
    return MOEV_OK;
}

/* Multiplies by the output matrix and finds the best score. */
static moev_status choose_next(moev_model_pass *pass, uint32_t hart)
{
    if (hart == 0) {
        MOEV_TRACE_BEGIN(hart, PREPARE, 1);
        pass->status = prepare_output(pass);
        MOEV_TRACE_END(hart, PREPARE);
    }
    wait_for_all(pass, hart);
    if (pass->status != MOEV_OK) {
        return pass->status;
    }
    moev_run_worker(&pass->state->output.run, hart);
    wait_for_all(pass, hart);
    if (hart == 0) {
        pass->status = finish(pass);
    }
    wait_for_all(pass, hart);
    return pass->status;
}

static moev_status forward(moev_model_pass *pass, uint32_t hart)
{
    const moev_model *model = pass->model;
    if (hart == 0) {
        pass->status = begin(pass);
    }
    wait_for_all(pass, hart);
    if (pass->status != MOEV_OK) {
        return pass->status;
    }

    struct moev_model_state *s = pass->state;
    for (uint32_t i = 0; i < model->num_layers; i++) {
        const moev_model_layer *layer = &model->layers[i];
        MOEV_TRACE_BEGIN(hart, LAYER, i);
        between_steps(pass, hart, i == 0, layer->attention_norm);
        if (hart == 0) {
            prepare_attention(pass, i);
        }
        /* The parts begin with a wait of their own, but don't promise it. */
        wait_for_all(pass, hart);
        moev_status status = moev_attention_forward(&s->attention, hart);
        if (status == MOEV_OK) {
            between_steps(pass, hart, false, layer->moe_norm);
            if (hart == 0) {
                s->moe.layer = &layer->moe;
                s->moe.layer_number = i;
            }
            wait_for_all(pass, hart);
            status = moev_moe_forward(&s->moe, hart);
        }
        MOEV_TRACE_END(hart, LAYER);
        if (status != MOEV_OK) { /* the same for all harts */
            if (hart == 0) {
                pass->status = status;
            }
            return status;
        }
    }

    between_steps(pass, hart, false, model->norm);
    wait_for_all(pass, hart);
    MOEV_TRACE_BEGIN(hart, OUTPUT, model->words);
    moev_status status = choose_next(pass, hart);
    MOEV_TRACE_END(hart, OUTPUT);
    return status;
}

moev_status moev_model_forward(moev_model_pass *pass, uint32_t hart)
{
    MOEV_TRACE_BEGIN(hart, PASS, pass->cache->length, pass->num_tokens);
    moev_status status = forward(pass, hart);
    MOEV_TRACE_END(hart, PASS);
    return status;
}
