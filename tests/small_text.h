/* Runs a short text through the small random model that tools/olmoe/convert.py
 * makes. Uses no C library, so that the firmware can run it too. */
#ifndef MOEV_SMALL_TEXT_H
#define MOEV_SMALL_TEXT_H

#include "moev/model.h"

enum {
    SMALL_WORDS = 200,
    SMALL_PROMPT = 9, /* tokens in the prompt */
    SMALL_PASSES = 7, /* the prompt, and then one token at a time */
    SMALL_TOKENS = SMALL_PROMPT + SMALL_PASSES - 1,
};

/* The weights file, from small_model.S. */
extern const uint8_t small_model_file[];
extern const uint8_t small_model_end[];

extern const uint32_t small_text[SMALL_TOKENS];

/* Of small_result, the same on every target. */
extern const uint32_t small_checksum;

/* The scores after the prompt and after each token that follows. */
typedef struct {
    float scores[SMALL_PASSES][SMALL_WORDS];
    uint32_t next[SMALL_PASSES];
} small_result;

/* Every hart calls it with the same pass, number and result. The caller fills in
 * all of the pass but `tokens`, `num_tokens` and `scores`. Computes `prompt_step`
 * tokens of the prompt at once. All harts return the same status. */
moev_status small_text_run(moev_model_pass *pass, uint32_t prompt_step, uint32_t hart,
                           small_result *result);

#endif
