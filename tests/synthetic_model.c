#include "synthetic_model.h"

#include "plain_moe.h"

const uint32_t model_checksum = 0x7c130862;

enum { WIDTH_PANELS = 2, HIDDEN_PANELS = 2 };

typedef struct {
    int8_t gate[HIDDEN_PANELS * MOEV_PANEL_COLS * MODEL_WIDTH];
    int8_t up[HIDDEN_PANELS * MOEV_PANEL_COLS * MODEL_WIDTH];
    int8_t down[WIDTH_PANELS * MOEV_PANEL_COLS * MODEL_HIDDEN];
    float gate_scales[MODEL_HIDDEN];
    float up_scales[MODEL_HIDDEN];
    float down_scales[MODEL_WIDTH];
} expert_weights;

static expert_weights weights[MODEL_LAYERS][MODEL_EXPERTS];
static moev_expert experts[MODEL_LAYERS][MODEL_EXPERTS];
static float routers[MODEL_LAYERS][MODEL_EXPERTS * MODEL_WIDTH];
static moev_moe layers[MODEL_LAYERS];
static float word_vectors[MODEL_WORDS][MODEL_WIDTH];
static float word_scores[MODEL_WORDS][MODEL_WIDTH];

static uint32_t next_random(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

/* Between -1 and 1. */
static float random_float(uint32_t *state)
{
    return (float) (int32_t) (next_random(state) >> 8) / 8388608.0f - 1.0f;
}

/* Between -127 and 127. */
static int8_t random_weight(uint32_t *state)
{
    return (int8_t) ((int) (next_random(state) % 255) - 127);
}

/* Random weights, written straight into panels. The scales differ by up to a
 * factor of 3, and weights are at most `largest`. */
static moev_linear_i8 make_matrix(int8_t *data, float *scales, size_t cols, size_t depth,
                                  float largest, uint32_t *seed)
{
    size_t panels = moev_panel_count(cols);
    for (size_t i = 0; i < panels * depth; i++) {
        size_t first = i / depth * MOEV_PANEL_COLS;
        for (size_t c = first; c < first + MOEV_PANEL_COLS; c++) {
            *data++ = c < cols ? random_weight(seed) : 0;
        }
    }
    for (size_t c = 0; c < cols; c++) {
        scales[c] = largest / 127.0f * (2.0f + random_float(seed)) / 3.0f;
    }
    return (moev_linear_i8){
        .weights = {.data = data - panels * MOEV_PANEL_COLS * depth, .cols = cols, .depth = depth},
        .scales = scales,
    };
}

void model_init(void)
{
    uint32_t seed = 1;
    for (size_t l = 0; l < MODEL_LAYERS; l++) {
        for (size_t e = 0; e < MODEL_EXPERTS; e++) {
            expert_weights *w = &weights[l][e];
            experts[l][e] = (moev_expert){
                .gate =
                    make_matrix(w->gate, w->gate_scales, MODEL_HIDDEN, MODEL_WIDTH, 0.4f, &seed),
                .up = make_matrix(w->up, w->up_scales, MODEL_HIDDEN, MODEL_WIDTH, 0.4f, &seed),
                .down =
                    make_matrix(w->down, w->down_scales, MODEL_WIDTH, MODEL_HIDDEN, 0.4f, &seed),
            };
        }
        for (size_t i = 0; i < MODEL_EXPERTS * MODEL_WIDTH; i++) {
            size_t expert = i / MODEL_WIDTH;
            routers[l][i % MODEL_WIDTH * MODEL_EXPERTS + expert] = 0.3f * random_float(&seed);
        }
        layers[l] = (moev_moe){
            .width = MODEL_WIDTH,
            .hidden = MODEL_HIDDEN,
            .num_experts = MODEL_EXPERTS,
            .experts_per_token = MODEL_EXPERTS_PER_TOKEN,
            .router = routers[l],
            .experts = experts[l],
        };
    }
    for (size_t w = 0; w < MODEL_WORDS; w++) {
        for (size_t i = 0; i < MODEL_WIDTH; i++) {
            word_vectors[w][i] = random_float(&seed);
            word_scores[w][i] = random_float(&seed);
        }
    }
}

const moev_moe *model_layer(uint32_t layer)
{
    return &layers[layer];
}

static void start(model_result *result)
{
    for (uint32_t t = 0; t < MODEL_PROMPT; t++) {
        result->tokens[t] = (7 * t + 3) % MODEL_WORDS;
    }
}

/* Copies the input of a layer to where its output goes. The layer's result is
 * added to it there. */
static float *layer_input(model_result *result, uint32_t layer, uint32_t first, uint32_t tokens)
{
    for (uint32_t t = first; t < first + tokens; t++) {
        const float *from = layer == 0 ? word_vectors[result->tokens[t]] : result->x[layer - 1][t];
        for (size_t i = 0; i < MODEL_WIDTH; i++) {
            result->x[layer][t][i] = from[i];
        }
    }
    return result->x[layer][first];
}

static void add(float *x, const float *y, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        x[i] += y[i];
    }
}

/* Scores every word after token t, and makes the best one token t + 1. */
static void choose_next(model_result *result, uint32_t t)
{
    float *scores = result->scores[t + 1 - MODEL_PROMPT];
    uint32_t best = 0;
    for (uint32_t w = 0; w < MODEL_WORDS; w++) {
        scores[w] = 0.0f;
        for (size_t i = 0; i < MODEL_WIDTH; i++) {
            scores[w] += word_scores[w][i] * result->x[MODEL_LAYERS - 1][t][i];
        }
        best = scores[w] > scores[best] ? w : best;
    }
    result->tokens[t + 1] = best;
}

/* How many tokens to compute at once, starting at `first`. */
static uint32_t step_size(uint32_t first, uint32_t prompt_step)
{
    if (first >= MODEL_PROMPT) {
        return 1;
    }
    uint32_t left = MODEL_PROMPT - first;
    return left < prompt_step ? left : prompt_step;
}

moev_status model_generate(model_run *run, uint32_t hart)
{
    uint32_t tokens;
    if (hart == 0) {
        start(run->result);
    }
    for (uint32_t first = 0; first < MODEL_TOKENS - 1; first += tokens) {
        tokens = step_size(first, run->prompt_step);
        for (uint32_t l = 0; l < MODEL_LAYERS; l++) {
            if (hart == 0) {
                run->pass = (moev_moe_pass){
                    .layer = &layers[l],
                    .x = layer_input(run->result, l, first, tokens),
                    .y = run->y,
                    .tokens = tokens,
                    .schedule = run->schedule,
                    .workers = run->workers,
                    .num_workers = run->num_workers,
                    .barrier = run->barrier,
                    .barrier_context = run->barrier_context,
                    .workspace = run->workspace,
                };
            }
            run->barrier(run->barrier_context);
            moev_status status = moev_moe_forward(&run->pass, hart);
            run->barrier(run->barrier_context);
            if (status != MOEV_OK) {
                return status;
            }
            if (hart == 0) {
                add(run->result->x[l][first], run->y, tokens * MODEL_WIDTH);
            }
        }
        if (hart == 0 && first + tokens >= MODEL_PROMPT) {
            choose_next(run->result, first + tokens - 1);
        }
    }
    run->barrier(run->barrier_context); /* so that every hart may read the result */
    return MOEV_OK;
}

void model_generate_plain(model_result *result)
{
    float y[MODEL_WIDTH];
    start(result);
    for (uint32_t t = 0; t < MODEL_TOKENS - 1; t++) {
        for (uint32_t l = 0; l < MODEL_LAYERS; l++) {
            float *x = layer_input(result, l, t, 1);
            plain_moe(&layers[l], x, 1, y);
            add(x, y, MODEL_WIDTH);
        }
        if (t + 1 >= MODEL_PROMPT) {
            choose_next(result, t);
        }
    }
}
