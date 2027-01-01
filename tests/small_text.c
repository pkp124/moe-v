#include "small_text.h"

const uint32_t small_checksum = 0x3dc1e992;

/* The third text of olmoe_small_reference.json. */
const uint32_t small_text[SMALL_TOKENS] = {30, 126, 194, 115, 120, 166, 97, 53,
                                           24, 146, 10,  165, 172, 88,  142};

moev_status small_text_run(moev_model_pass *pass, uint32_t prompt_step, uint32_t hart,
                           small_result *result)
{
    uint32_t done = 0;
    while (done < SMALL_TOKENS) {
        uint32_t left = done < SMALL_PROMPT ? SMALL_PROMPT - done : 1;
        uint32_t count = left < prompt_step ? left : prompt_step;
        /* Parts of the prompt write to the first row, until its last part does. */
        uint32_t row = done + count > SMALL_PROMPT ? done + count - SMALL_PROMPT : 0;
        pass->barrier(pass->barrier_context);
        if (hart == 0) {
            pass->tokens = small_text + done;
            pass->num_tokens = count;
            pass->scores = result->scores[row];
        }
        pass->barrier(pass->barrier_context);
        moev_status status = moev_model_forward(pass, hart);
        if (status != MOEV_OK) {
            return status;
        }
        if (hart == 0) {
            result->next[row] = pass->next;
        }
        done += count;
    }
    return MOEV_OK;
}
