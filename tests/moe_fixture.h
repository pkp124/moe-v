/* Small random layers, and a plain version of the layer to compare with. Uses
 * no C library, so that the firmware can run the same cases. */
#ifndef MOEV_MOE_FIXTURE_H
#define MOEV_MOE_FIXTURE_H

#include "moev/moe.h"

/* The sizes are not multiples of the panel width. */
enum { FIXTURE_WIDTH = 70, FIXTURE_HIDDEN = 130, FIXTURE_EXPERTS = 6, FIXTURE_MAX_TOKENS = 11 };

typedef struct {
    const char *name;
    uint32_t experts_per_token;
    uint32_t tokens;
    uint32_t checksum; /* of the result, the same on every target */
} fixture_case;

/* In all cases every token picks expert 0. Expert 1 gets no tokens, unless
 * every token picks every expert. */
enum { FIXTURE_CASES = 3 };
extern const fixture_case fixture_cases[FIXTURE_CASES];

/* Weights before they are quantized: [output * inputs + input]. */
typedef struct {
    float gate[FIXTURE_HIDDEN * FIXTURE_WIDTH];
    float up[FIXTURE_HIDDEN * FIXTURE_WIDTH];
    float down[FIXTURE_WIDTH * FIXTURE_HIDDEN];
} fixture_weights;

extern fixture_weights fixture_float_weights[FIXTURE_EXPERTS];
extern float fixture_x[FIXTURE_MAX_TOKENS * FIXTURE_WIDTH];

/* Builds the layer for a case. It stays valid until the next call. */
const moev_moe *fixture_layer(const fixture_case *c);

/* Computes the layer with plain loops: no panels, no kernels and no tasks. */
void fixture_reference(const fixture_case *c, float *y);

/* Of the bits of the values. */
uint32_t fixture_checksum(const float *y, size_t count);

#endif
