/* A whole model, in a weights file as described in docs/weights-file.md. */
#ifndef MOEV_MODEL_H
#define MOEV_MODEL_H

#include "moev/attention.h"
#include "moev/linear.h"
#include "moev/moe.h"
#include "moev/status.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float *attention_norm; /* [width] */
    moev_attention attention;
    const float *moe_norm; /* [width] */
    moev_moe moe;
} moev_model_layer;

typedef struct {
    size_t width;  /* values in a token */
    size_t hidden; /* values inside an expert */
    uint32_t num_layers;
    uint32_t heads;
    uint32_t num_experts;
    uint32_t experts_per_token;
    uint32_t words;     /* in the vocabulary */
    uint32_t positions; /* most tokens in a text */
    uint32_t end_token; /* ends a text */
    float eps;          /* for all normalizations */

    const float *embeddings; /* embeddings[word * width + value] */
    const moev_model_layer *layers;
    const float *norm;     /* [width], after the last layer */
    moev_linear_i8 output; /* width inputs, words outputs */
} moev_model;

/* Memory that moev_model_load() needs to describe the layers. 0 if it would
 * refuse the file. */
size_t moev_model_memory_bytes(const void *file, size_t file_bytes);

/* Describes the model in a file that is in memory, for example mapped. Nothing is
 * copied, so `file` and `memory` must outlive `model`. `file` is aligned to 64
 * bytes, and `memory` as malloc() does it.
 *
 * Returns MOEV_ERR_FILE if this is not a complete weights file of the version that
 * MoeV knows, and MOEV_ERR_SHAPE if its sizes don't make a model. Only the header
 * is read, so damaged weights are not noticed. */
moev_status moev_model_load(const void *file, size_t file_bytes, void *memory, moev_model *model);

/* One run: tokens in, and the next token out. The caller fills in everything above
 * `next`. All of it is shared by the harts, and must not change until every hart has
 * returned. */
typedef struct {
    const moev_model *model;
    const uint32_t *tokens; /* each below model->words */
    uint32_t num_tokens;    /* at least 1 */

    /* The keys and values of all layers, in moev_model_cache_bytes(). Used like the
     * one of a single layer: the first token gets the position `length`, which grows
     * only if the run succeeds. */
    moev_attention_cache *cache;

    float *scores; /* [words]: for each token to be the next. Overwritten */

    /* The experts of the first are those of the model. For the second they are the
     * matrices q, k, v, o and the output matrix, so 0 to 4. It goes through several
     * lists of tasks in a run, and a next_task of your own has to start again for
     * each. That also holds for the first, with one list for each layer.
     *
     * A limit in the rules of one schedule doesn't count for the other. The second also
     * covers the work between the parts of the model. To keep a hart to one kind of
     * work, limit it in both. */
    const moev_schedule *moe_schedule;
    const moev_schedule *matrix_schedule;
    const moev_worker *workers; /* indexed by hart */
    uint32_t num_workers;

    /* As in moev_moe_pass. */
    void (*barrier)(void *context);
    void *barrier_context;

    void *workspace; /* aligned to MOEV_WORKSPACE_ALIGN */

    /* Set by moev_model_forward. */
    uint32_t next; /* the token with the highest score, the lowest of several */
    moev_status status;
    struct moev_model_state *state;
} moev_model_pass;

/* Memory for the keys and values of `capacity` tokens. */
size_t moev_model_cache_bytes(const moev_model *model, uint32_t capacity);

/* Memory for the workspace, for runs of at most `num_tokens` with a cache of
 * `capacity` tokens. */
size_t moev_model_workspace_bytes(const moev_model *model, uint32_t num_tokens, uint32_t capacity,
                                  uint32_t num_workers);

/* Every hart calls this with the same pass and its own number, from 0 to
 * num_workers - 1. All harts return the same status. If it is not MOEV_OK, `next`
 * and `scores` can't be used. */
moev_status moev_model_forward(moev_model_pass *pass, uint32_t hart);

#ifdef __cplusplus
}
#endif

#endif
