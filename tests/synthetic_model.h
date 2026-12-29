/* The synthetic model of ADR 0006: two MoE layers with random weights, between
 * a table with a vector for each word and a matrix that scores the next word.
 * It has no attention or normalization. Uses no C library, so that the firmware
 * can run it too. */
#ifndef MOEV_SYNTHETIC_MODEL_H
#define MOEV_SYNTHETIC_MODEL_H

#include "moev/moe.h"

#include <stdint.h>

/* The sizes are not multiples of the panel width. */
enum {
    MODEL_WORDS = 40,
    MODEL_WIDTH = 70,
    MODEL_HIDDEN = 96,
    MODEL_LAYERS = 2,
    MODEL_EXPERTS = 8,
    MODEL_EXPERTS_PER_TOKEN = 2,
    MODEL_PROMPT = 12,   /* tokens in the prompt */
    MODEL_GENERATED = 5, /* tokens chosen by the model */
    MODEL_TOKENS = MODEL_PROMPT + MODEL_GENERATED,
};

/* Everything the model computes. Has no padding, so it can be compared as bytes. */
typedef struct {
    float x[MODEL_LAYERS][MODEL_TOKENS - 1][MODEL_WIDTH]; /* after each layer */
    float scores[MODEL_GENERATED][MODEL_WORDS];
    uint32_t tokens[MODEL_TOKENS]; /* the prompt, then the chosen ones */
} model_result;

/* Of the result, the same on every target. */
extern const uint32_t model_checksum;

/* One run of the model. The caller fills in everything above `pass`. */
typedef struct {
    uint32_t prompt_step; /* prompt tokens computed at once, at least 1 */

    /* As in moev_moe_pass. The workspace is for MODEL_PROMPT tokens. */
    const moev_schedule *schedule;
    const moev_worker *workers;
    uint32_t num_workers;
    void (*barrier)(void *context);
    void *barrier_context;
    void *workspace;

    model_result *result;

    moev_moe_pass pass;
    float y[MODEL_PROMPT * MODEL_WIDTH];
} model_run;

/* Makes the weights. Call it once, before anything else. */
void model_init(void);

const moev_moe *model_layer(uint32_t layer);

/* Processes the prompt and generates tokens. Every hart calls it with the same
 * run and its own number. All harts return the same status. */
moev_status model_generate(model_run *run, uint32_t hart);

/* The same on one hart, with the plain version of the layer. */
void model_generate_plain(model_result *result);

#endif
