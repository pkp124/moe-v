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

#ifdef __cplusplus
}
#endif

#endif
