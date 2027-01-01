/* Attention of one layer, computed by all harts together.
 *
 * Each token becomes a row q = q_norm(Q * x), k = k_norm(K * x) and v = V * x.
 * A row is cut into heads. In each head, q and k are rotated by the position of
 * the token, and the result is
 *
 *   softmax(q * k of all tokens up to this one / sqrt(values in a head)) * their v
 *
 * The heads next to each other, times O, are the result for the token. The
 * matrices are int8 and the rest is float. The result has the same bits for every
 * schedule, number of harts, vector length and target, and for any number of
 * tokens at once. If a value overflows, MOEV_ERR_RANGE is returned instead. */
#ifndef MOEV_ATTENTION_H
#define MOEV_ATTENTION_H

#include "moev/linear.h"
#include "moev/schedule.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t width;   /* values in a token, a multiple of 2 * heads */
    uint32_t heads; /* at least 1 */

    /* Each has `width` inputs and outputs. For a schedule they are the experts
     * 0, 1, 2 and 3. */
    moev_linear_i8 q;
    moev_linear_i8 k;
    moev_linear_i8 v;
    moev_linear_i8 o;

    /* A row is divided by the root of its mean square, and multiplied by these.
     * eps is above 0 and is added to the mean square. */
    const float *q_norm; /* [width] */
    const float *k_norm; /* [width] */
    float eps;

    /* The rotation of values i and i + half of a head: [position][half]. */
    const float *cosines;
    const float *sines;
    uint32_t positions; /* rows in both tables */
} moev_attention;

/* The keys and values of the tokens so far, for one layer. */
typedef struct {
    float *memory;     /* moev_attention_cache_bytes(), aligned to MOEV_WORKSPACE_ALIGN */
    uint32_t capacity; /* tokens there is room for, as in moev_attention_cache_bytes() */
    uint32_t length;   /* tokens stored. Set it to 0 to start a new text */
} moev_attention_cache;

/* One run. The caller fills in everything above `status`. All of it is shared by
 * the harts, and must not change until every hart has returned. */
typedef struct {
    const moev_attention *layer;
    const float *x; /* x[token * width + input] */
    float *y;       /* y[token * width + output], overwritten */
    uint32_t tokens;
    uint32_t layer_number; /* only for the rules of a schedule */

    /* The first token gets the position `length`. The tokens are added to the
     * cache if the run succeeds. If it doesn't, the cache can still be used. */
    moev_attention_cache *cache;

    /* One run goes through two lists of tasks: q, k and v, then o. A next_task of
     * your own has to start again for the second. */
    const moev_schedule *schedule;
    const moev_worker *workers; /* indexed by hart */
    uint32_t num_workers;

    /* As in moev_moe_pass. */
    void (*barrier)(void *context);
    void *barrier_context;

    void *workspace; /* aligned to MOEV_WORKSPACE_ALIGN */

    moev_status status; /* set by moev_attention_forward */
    struct moev_attention_state *state;
} moev_attention_pass;

/* Memory for a cache of `capacity` tokens. A multiple of MOEV_WORKSPACE_ALIGN, so
 * that the caches of several layers can follow each other. */
size_t moev_attention_cache_bytes(const moev_attention *layer, uint32_t capacity);

/* Memory for the workspace, with a cache of `capacity` tokens. */
size_t moev_attention_workspace_bytes(const moev_attention *layer, uint32_t tokens,
                                      uint32_t capacity, uint32_t num_workers);

/* Every hart calls this with the same pass and its own number, from 0 to
 * num_workers - 1. All harts return the same status. If it is not MOEV_OK, `y`
 * can't be used. MOEV_ERR_FULL means that the cache or the tables have no room
 * for all the tokens. */
moev_status moev_attention_forward(moev_attention_pass *pass, uint32_t hart);

#ifdef __cplusplus
}
#endif

#endif
