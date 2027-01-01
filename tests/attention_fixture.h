/* A small random attention layer, and a plain version of attention to compare
 * with. Uses no C library, so that the firmware can run it too. */
#ifndef MOEV_ATTENTION_FIXTURE_H
#define MOEV_ATTENTION_FIXTURE_H

#include "moev/attention.h"

/* The width is not a multiple of the panel width. */
enum {
    ATTENTION_HEADS = 5,
    ATTENTION_INPUTS = 18, /* in a head */
    ATTENTION_WIDTH = ATTENTION_HEADS * ATTENTION_INPUTS,
    ATTENTION_TOKENS = 20,
    ATTENTION_VALUES = ATTENTION_TOKENS * ATTENTION_WIDTH,
};

/* Of the results for all tokens, the same on every target. */
extern const uint32_t attention_checksum;

/* Weights before they are quantized: [q, k, v, o][output * width + input]. */
extern float attention_float_weights[4][ATTENTION_WIDTH * ATTENTION_WIDTH];
extern float attention_x[ATTENTION_VALUES];

/* Has rows for exactly ATTENTION_TOKENS positions. */
const moev_attention *attention_layer(void);

/* Computes what moev_attention_forward() must compute for all tokens, bit for bit. */
void plain_attention(const moev_attention *layer, const float *x, float *y);

#endif
