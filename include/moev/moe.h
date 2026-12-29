/* One mixture-of-experts layer, computed by all harts together.
 *
 * For each token x, with the scores s = softmax(router * x):
 *
 *   y = sum over the experts e with the highest scores of
 *       s[e] * down_e(silu(gate_e(x)) * up_e(x))
 *
 * The matrices of the experts are int8 and the rest is float. The result has
 * the same bits for every schedule, number of harts, vector length and target.
 * If a value overflows, the layer returns MOEV_ERR_RANGE instead. */
#ifndef MOEV_MOE_H
#define MOEV_MOE_H

#include "moev/panels.h"
#include "moev/schedule.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A weight is its int8 value times the scale of its output. */
typedef struct {
    moev_panels_i8 weights;
    const float *scales; /* one per output */
} moev_linear_i8;

typedef struct {
    moev_linear_i8 gate; /* width inputs, hidden outputs */
    moev_linear_i8 up;   /* width inputs, hidden outputs */
    moev_linear_i8 down; /* hidden inputs, width outputs */
} moev_expert;

typedef struct {
    size_t width;  /* at least 1 */
    size_t hidden; /* at least 1 */
    uint32_t num_experts;
    uint32_t experts_per_token; /* 1 to num_experts */
    const float *router;        /* router[input * num_experts + expert] */
    const moev_expert *experts;
} moev_moe;

/* One run of the layer. The caller fills in everything above `status`. All of it
 * is shared by the harts, and must not change until every hart has returned. */
typedef struct {
    const moev_moe *layer;
    const float *x; /* x[token * width + input] */
    float *y;       /* y[token * width + output], overwritten */
    uint32_t tokens;

    const moev_schedule *schedule;
    const moev_worker *workers; /* indexed by hart */
    uint32_t num_workers;

    /* Returns once all num_workers harts have called it, and makes everything
     * they wrote before it visible to all. */
    void (*barrier)(void *context);
    void *barrier_context;

    void *workspace; /* aligned to MOEV_WORKSPACE_ALIGN */

    moev_status status; /* set by moev_moe_forward */
    struct moev_moe_state *state;
} moev_moe_pass;

/* Memory for the workspace. Depends only on the shape of the layer, `tokens`
 * and `num_workers`, not on which experts the tokens choose. */
size_t moev_moe_workspace_bytes(const moev_moe *layer, uint32_t tokens, uint32_t num_workers);

/* Every hart calls this with the same pass and its own number, from 0 to
 * num_workers - 1. All harts return the same status. If it is not MOEV_OK, `y`
 * can't be used. */
moev_status moev_moe_forward(moev_moe_pass *pass, uint32_t hart);

#ifdef __cplusplus
}
#endif

#endif
