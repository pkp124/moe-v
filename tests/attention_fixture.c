#include "attention_fixture.h"

#include "float_math.h"
#include "plain_moe.h"

#include <stdbool.h>

const uint32_t attention_checksum = 0x215d9d42;

enum { WIDTH = ATTENTION_WIDTH, INPUTS = ATTENTION_INPUTS, HALF = INPUTS / 2, PANELS = 2 };

float attention_float_weights[4][WIDTH * WIDTH];
float attention_x[ATTENTION_VALUES];

static float scales[4][WIDTH];
static int8_t packed[4][PANELS * MOEV_PANEL_COLS * WIDTH];
static float norms[2][WIDTH];
static float cosines[ATTENTION_TOKENS * HALF];
static float sines[ATTENTION_TOKENS * HALF];

/* Between -1 and 1. */
static float random_float(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return (float) (int32_t) (*state >> 8) / 8388608.0f - 1.0f;
}

static moev_linear_i8 make_matrix(int number, uint32_t *seed)
{
    static int8_t rounded[WIDTH * WIDTH];
    float *weights = attention_float_weights[number];
    moev_linear_i8 result = {.scales = scales[number]};
    for (size_t i = 0; i < WIDTH * WIDTH; i++) {
        weights[i] = random_float(seed);
    }
    for (size_t o = 0; o < WIDTH; o++) {
        scales[number][o] = plain_quantize(weights + o * WIDTH, WIDTH, rounded + o * WIDTH);
    }
    moev_panels_i8_pack(rounded, WIDTH, WIDTH, packed[number], &result.weights);
    return result;
}

const moev_attention *attention_layer(void)
{
    static moev_attention layer;
    if (layer.width != 0) {
        return &layer;
    }
    uint32_t seed = 1;
    layer = (moev_attention){
        .width = WIDTH,
        .heads = ATTENTION_HEADS,
        .q = make_matrix(0, &seed),
        .k = make_matrix(1, &seed),
        .v = make_matrix(2, &seed),
        .o = make_matrix(3, &seed),
        .q_norm = norms[0],
        .k_norm = norms[1],
        .eps = 1e-5f,
        .cosines = cosines,
        .sines = sines,
        .positions = ATTENTION_TOKENS,
    };
    for (size_t i = 0; i < 2 * WIDTH; i++) {
        norms[i / WIDTH][i % WIDTH] = 1.0f + 0.5f * random_float(&seed);
    }
    for (size_t i = 0; i < ATTENTION_TOKENS * HALF; i++) {
        /* The cosine and sine of twice the angle whose tangent is t. */
        float t = 0.05f * (float) (i / HALF) * (float) (HALF - i % HALF);
        cosines[i] = (1.0f - t * t) / (1.0f + t * t);
        sines[i] = 2.0f * t / (1.0f + t * t);
    }
    /* Each token gets a size of its own, and so a scale of its own. */
    for (size_t i = 0; i < ATTENTION_VALUES; i++) {
        attention_x[i] = random_float(&seed) * (0.5f + 0.125f * (float) (i / WIDTH));
    }
    return &layer;
}

static void normalize(float *x, const float *weights, float eps)
{
    float sum = 0.0f;
    for (size_t i = 0; i < WIDTH; i++) {
        sum += x[i] * x[i];
    }
    float factor = 1.0f / moev_sqrtf(sum / (float) WIDTH + eps);
    for (size_t i = 0; i < WIDTH; i++) {
        x[i] = x[i] * factor * weights[i];
    }
}

/* Rotates every head of a token. */
static void rotate(const moev_attention *layer, float *x, size_t position)
{
    for (size_t i = 0; i < WIDTH; i++) {
        if (i % INPUTS < HALF) {
            float c = layer->cosines[position * HALF + i % INPUTS];
            float s = layer->sines[position * HALF + i % INPUTS];
            float a = x[i];
            float b = x[i + HALF];
            x[i] = a * c - b * s;
            x[i + HALF] = b * c + a * s;
        }
    }
}

void plain_attention(const moev_attention *layer, const float *x, float *y)
{
    static float keys[ATTENTION_TOKENS][WIDTH];
    static float values[ATTENTION_TOKENS][WIDTH];
    for (size_t t = 0; t < ATTENTION_TOKENS; t++) {
        int8_t row[WIDTH];
        float q[WIDTH];
        float result[WIDTH];
        float scale = plain_quantize(x + t * WIDTH, WIDTH, row);
        plain_multiply(&layer->q, row, scale, q);
        plain_multiply(&layer->k, row, scale, keys[t]);
        plain_multiply(&layer->v, row, scale, values[t]);
        normalize(q, layer->q_norm, layer->eps);
        normalize(keys[t], layer->k_norm, layer->eps);
        rotate(layer, q, t);
        rotate(layer, keys[t], t);

        for (size_t first = 0; first < WIDTH; first += INPUTS) {
            float scores[ATTENTION_TOKENS];
            float largest = 0.0f;
            float total = 0.0f;
            for (size_t j = 0; j <= t; j++) {
                float sum = 0.0f;
                for (size_t i = first; i < first + INPUTS; i++) {
                    sum += keys[j][i] * q[i];
                }
                scores[j] = sum * (1.0f / moev_sqrtf((float) INPUTS));
                largest = j == 0 || scores[j] > largest ? scores[j] : largest;
            }
            for (size_t j = 0; j <= t; j++) {
                scores[j] = moev_expf(scores[j] - largest);
                total += scores[j];
            }
            for (size_t i = first; i < first + INPUTS; i++) {
                float sum = 0.0f;
                for (size_t j = 0; j <= t; j++) {
                    sum += values[j][i] * scores[j];
                }
                result[i] = sum * (1.0f / total);
            }
        }
        scale = plain_quantize(result, WIDTH, row);
        plain_multiply(&layer->o, row, scale, y + t * WIDTH);
    }
}
