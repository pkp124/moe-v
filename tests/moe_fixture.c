#include "moe_fixture.h"

#include "plain_moe.h"

#include <stdbool.h>

const fixture_case fixture_cases[FIXTURE_CASES] = {
    {.name = "two experts per token", .experts_per_token = 2, .tokens = 11, .checksum = 0x2e6eae8a},
    {.name = "one token", .experts_per_token = 2, .tokens = 1, .checksum = 0x2c122716},
    {.name = "all experts for every token",
     .experts_per_token = FIXTURE_EXPERTS,
     .tokens = 3,
     .checksum = 0x3503dcff},
    /* More than two batches for a kernel. Last, because gem5 leaves it out. */
    {.name = "many tokens", .experts_per_token = 2, .tokens = 20, .checksum = 0x3c7e1372},
};

enum { WIDTH_PANELS = 2, HIDDEN_PANELS = 3 };

typedef struct {
    int8_t weights[FIXTURE_HIDDEN * FIXTURE_WIDTH]; /* as in fixture_weights */
    float scales[FIXTURE_HIDDEN];
} matrix;

fixture_weights fixture_float_weights[FIXTURE_EXPERTS];
float fixture_x[FIXTURE_MAX_TOKENS * FIXTURE_WIDTH];

static float router[FIXTURE_EXPERTS * FIXTURE_WIDTH];
static matrix gate[FIXTURE_EXPERTS];
static matrix up[FIXTURE_EXPERTS];
static matrix down[FIXTURE_EXPERTS];
static int8_t packed_gate[FIXTURE_EXPERTS][HIDDEN_PANELS * MOEV_PANEL_COLS * FIXTURE_WIDTH];
static int8_t packed_up[FIXTURE_EXPERTS][HIDDEN_PANELS * MOEV_PANEL_COLS * FIXTURE_WIDTH];
static int8_t packed_down[FIXTURE_EXPERTS][WIDTH_PANELS * MOEV_PANEL_COLS * FIXTURE_HIDDEN];
static moev_expert experts[FIXTURE_EXPERTS];
static moev_moe layer;

/* Between -1 and 1. */
static float random_float(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return (float) (int32_t) (*state >> 8) / 8388608.0f - 1.0f;
}

static moev_linear_i8 make_matrix(float *weights, matrix *m, int8_t *packed, size_t cols,
                                  size_t depth, uint32_t *seed)
{
    moev_linear_i8 result = {.scales = m->scales};
    for (size_t i = 0; i < cols * depth; i++) {
        weights[i] = random_float(seed);
    }
    for (size_t c = 0; c < cols; c++) {
        m->scales[c] = plain_quantize(weights + c * depth, depth, m->weights + c * depth);
    }
    moev_panels_i8_pack(m->weights, cols, depth, packed, &result.weights);
    return result;
}

static void make_weights(void)
{
    uint32_t seed = 1;
    for (uint32_t e = 0; e < FIXTURE_EXPERTS; e++) {
        fixture_weights *f = &fixture_float_weights[e];
        experts[e] = (moev_expert){
            .gate = make_matrix(f->gate, &gate[e], packed_gate[e], FIXTURE_HIDDEN, FIXTURE_WIDTH,
                                &seed),
            .up = make_matrix(f->up, &up[e], packed_up[e], FIXTURE_HIDDEN, FIXTURE_WIDTH, &seed),
            .down = make_matrix(f->down, &down[e], packed_down[e], FIXTURE_WIDTH, FIXTURE_HIDDEN,
                                &seed),
        };
    }
    for (size_t i = 0; i < FIXTURE_EXPERTS * FIXTURE_WIDTH; i++) {
        size_t expert = i / FIXTURE_WIDTH;
        router[i % FIXTURE_WIDTH * FIXTURE_EXPERTS + expert] = 0.3f * random_float(&seed);
    }
    for (size_t i = 0; i < FIXTURE_MAX_TOKENS * FIXTURE_WIDTH; i++) {
        fixture_x[i] = random_float(&seed);
    }

    /* The last input is always the largest, so its router weight favours an expert. */
    for (size_t t = 0; t < FIXTURE_MAX_TOKENS; t++) {
        fixture_x[(t + 1) * FIXTURE_WIDTH - 1] = 1.0f;
    }
    /* Each token gets a size of its own, and so a scale of its own. */
    for (size_t i = 0; i < FIXTURE_MAX_TOKENS * FIXTURE_WIDTH; i++) {
        fixture_x[i] *= 0.5f + 0.125f * (float) (i / FIXTURE_WIDTH);
    }
    router[(FIXTURE_WIDTH - 1) * FIXTURE_EXPERTS + 0] = 5.0f;
    router[(FIXTURE_WIDTH - 1) * FIXTURE_EXPERTS + 1] = -5.0f;
}

const moev_moe *fixture_layer(const fixture_case *c)
{
    static bool made;
    if (!made) {
        make_weights();
        made = true;
    }
    layer = (moev_moe){
        .width = FIXTURE_WIDTH,
        .hidden = FIXTURE_HIDDEN,
        .num_experts = FIXTURE_EXPERTS,
        .experts_per_token = c->experts_per_token,
        .router = router,
        .experts = experts,
    };
    return &layer;
}
