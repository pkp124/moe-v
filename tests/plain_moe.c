#include "plain_moe.h"

#include "float_math.h"

static float size_of(float x)
{
    return x < 0.0f ? -x : x;
}

float plain_quantize(const float *x, size_t count, int8_t *out)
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

/* out[c] = weights[c] * x, in the number format of the layer. */
static void multiply(const moev_linear_i8 *m, const int8_t *x, float x_scale, float *out)
{
    size_t depth = m->weights.depth;
    for (size_t c = 0; c < m->weights.cols; c++) {
        /* data[panel][input][column], as panels.h says. */
        const int8_t *weights =
            m->weights.data + c / MOEV_PANEL_COLS * MOEV_PANEL_COLS * depth + c % MOEV_PANEL_COLS;
        int32_t sum = 0;
        for (size_t k = 0; k < depth; k++) {
            sum += weights[k * MOEV_PANEL_COLS] * x[k];
        }
        out[c] = (float) sum * (x_scale * m->scales[c]);
    }
}

void plain_moe(const moev_moe *layer, const float *x, uint32_t tokens, float *y)
{
    size_t width = layer->width;
    size_t hidden = layer->hidden;
    size_t experts = layer->num_experts;
    for (size_t t = 0; t < tokens; t++, x += width, y += width) {
        float scores[PLAIN_MAX_EXPERTS];
        float largest = 0.0f;
        float total = 0.0f;
        for (size_t e = 0; e < experts; e++) {
            scores[e] = 0.0f;
            for (size_t i = 0; i < width; i++) {
                scores[e] += layer->router[i * experts + e] * x[i];
            }
            largest = e == 0 || scores[e] > largest ? scores[e] : largest;
        }
        for (size_t e = 0; e < experts; e++) {
            scores[e] = moev_expf(scores[e] - largest);
            total += scores[e];
        }

        int8_t input[PLAIN_MAX_WIDTH];
        float input_scale = plain_quantize(x, width, input);
        for (size_t i = 0; i < width; i++) {
            y[i] = 0.0f;
        }
        for (size_t e = 0; e < experts; e++) {
            /* An expert is chosen if fewer than experts_per_token beat it. */
            uint32_t better = 0;
            for (size_t other = 0; other < experts; other++) {
                better += scores[other] > scores[e] || (scores[other] == scores[e] && other < e);
            }
            if (better >= layer->experts_per_token) {
                continue;
            }

            float g[PLAIN_MAX_HIDDEN];
            float u[PLAIN_MAX_HIDDEN];
            float d[PLAIN_MAX_WIDTH];
            int8_t middle[PLAIN_MAX_HIDDEN];
            multiply(&layer->experts[e].gate, input, input_scale, g);
            multiply(&layer->experts[e].up, input, input_scale, u);
            for (size_t i = 0; i < hidden; i++) {
                g[i] = moev_silu(g[i]) * u[i];
            }
            float middle_scale = plain_quantize(g, hidden, middle);
            multiply(&layer->experts[e].down, middle, middle_scale, d);
            for (size_t i = 0; i < width; i++) {
                y[i] += scores[e] / total * d[i];
            }
        }
    }
}

uint32_t plain_checksum(const void *data, size_t bytes)
{
    const uint8_t *byte = data;
    uint32_t hash = 2166136261u; /* FNV-1a */
    for (size_t i = 0; i < bytes; i++) {
        hash = (hash ^ byte[i]) * 16777619u;
    }
    return hash;
}
