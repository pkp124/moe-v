#include "moe_fixture.h"

#include "float_math.h"

#include <stdbool.h>

const fixture_case fixture_cases[FIXTURE_CASES] = {
    {.name = "two experts per token", .experts_per_token = 2, .tokens = 11, .checksum = 0x2e6eae8a},
    {.name = "one token", .experts_per_token = 2, .tokens = 1, .checksum = 0x2c122716},
    {.name = "all experts for every token",
     .experts_per_token = FIXTURE_EXPERTS,
     .tokens = 3,
     .checksum = 0x3503dcff},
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

static float size_of(float x)
{
    return x < 0.0f ? -x : x;
}

static float quantize_row(const float *x, size_t count, int8_t *out)
{
    float largest = 0.0f;
    for (size_t i = 0; i < count; i++) {
        largest = size_of(x[i]) > largest ? size_of(x[i]) : largest;
    }
    for (size_t i = 0; i < count; i++) {
        out[i] = largest > 0.0f ? (int8_t) moev_round(x[i] * (127.0f / largest)) : 0;
    }
    return largest / 127.0f;
}

static moev_linear_i8 make_matrix(float *weights, matrix *m, int8_t *packed, size_t cols,
                                  size_t depth, uint32_t *seed)
{
    moev_linear_i8 result = {.scales = m->scales};
    for (size_t i = 0; i < cols * depth; i++) {
        weights[i] = random_float(seed);
    }
    for (size_t c = 0; c < cols; c++) {
        m->scales[c] = quantize_row(weights + c * depth, depth, m->weights + c * depth);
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
        router[i] = 0.3f * random_float(&seed);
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
    router[1 * FIXTURE_WIDTH - 1] = 5.0f;
    router[2 * FIXTURE_WIDTH - 1] = -5.0f;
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

/* out[c] = weights[c] * x, in the number format of the layer. */
static void multiply(const matrix *m, size_t cols, size_t depth, const int8_t *x, float x_scale,
                     float *out)
{
    for (size_t c = 0; c < cols; c++) {
        int32_t sum = 0;
        for (size_t k = 0; k < depth; k++) {
            sum += m->weights[c * depth + k] * x[k];
        }
        out[c] = (float) sum * (x_scale * m->scales[c]);
    }
}

void fixture_reference(const fixture_case *c, float *y)
{
    for (size_t t = 0; t < c->tokens; t++) {
        const float *x = fixture_x + t * FIXTURE_WIDTH;
        float *out = y + t * FIXTURE_WIDTH;

        float scores[FIXTURE_EXPERTS];
        float largest = 0.0f;
        float total = 0.0f;
        for (size_t e = 0; e < FIXTURE_EXPERTS; e++) {
            scores[e] = 0.0f;
            for (size_t i = 0; i < FIXTURE_WIDTH; i++) {
                scores[e] += router[e * FIXTURE_WIDTH + i] * x[i];
            }
            largest = e == 0 || scores[e] > largest ? scores[e] : largest;
        }
        for (size_t e = 0; e < FIXTURE_EXPERTS; e++) {
            scores[e] = moev_expf(scores[e] - largest);
            total += scores[e];
        }

        int8_t input[FIXTURE_WIDTH];
        float input_scale = quantize_row(x, FIXTURE_WIDTH, input);
        for (size_t i = 0; i < FIXTURE_WIDTH; i++) {
            out[i] = 0.0f;
        }
        for (size_t e = 0; e < FIXTURE_EXPERTS; e++) {
            /* An expert is chosen if fewer than experts_per_token beat it. */
            uint32_t better = 0;
            for (size_t other = 0; other < FIXTURE_EXPERTS; other++) {
                better += scores[other] > scores[e] || (scores[other] == scores[e] && other < e);
            }
            if (better >= c->experts_per_token) {
                continue;
            }

            float g[FIXTURE_HIDDEN];
            float u[FIXTURE_HIDDEN];
            float d[FIXTURE_WIDTH];
            int8_t middle[FIXTURE_HIDDEN];
            multiply(&gate[e], FIXTURE_HIDDEN, FIXTURE_WIDTH, input, input_scale, g);
            multiply(&up[e], FIXTURE_HIDDEN, FIXTURE_WIDTH, input, input_scale, u);
            for (size_t i = 0; i < FIXTURE_HIDDEN; i++) {
                g[i] = moev_silu(g[i]) * u[i];
            }
            float middle_scale = quantize_row(g, FIXTURE_HIDDEN, middle);
            multiply(&down[e], FIXTURE_WIDTH, FIXTURE_HIDDEN, middle, middle_scale, d);
            for (size_t i = 0; i < FIXTURE_WIDTH; i++) {
                out[i] += scores[e] / total * d[i];
            }
        }
    }
}

uint32_t fixture_checksum(const float *y, size_t count)
{
    uint32_t hash = 2166136261u; /* FNV-1a */
    for (size_t i = 0; i < count; i++) {
        union {
            float value;
            uint32_t bits;
        } u = {.value = y[i]};
        for (int shift = 0; shift < 32; shift += 8) {
            hash = (hash ^ (u.bits >> shift & 0xff)) * 16777619u;
        }
    }
    return hash;
}
