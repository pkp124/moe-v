/* A plain version of the MoE layer to compare with. It reads the weights from
 * their panels one at a time, and uses no kernels, tasks or C library. */
#ifndef MOEV_PLAIN_MOE_H
#define MOEV_PLAIN_MOE_H

#include "moev/moe.h"

/* The largest layer that plain_moe() can compute. */
enum { PLAIN_MAX_WIDTH = 70, PLAIN_MAX_HIDDEN = 130, PLAIN_MAX_EXPERTS = 8 };

/* Computes what moev_moe_forward() must compute, bit for bit. */
void plain_moe(const moev_moe *layer, const float *x, uint32_t tokens, float *y);

/* Quantizes a row as the layer does, and returns its scale. */
float plain_quantize(const float *x, size_t count, int8_t *out);

/* out[c] = weights[c] * x, in the number format of the layers. */
void plain_multiply(const moev_linear_i8 *m, const int8_t *x, float x_scale, float *out);

/* Of the bytes of a result. All targets are little-endian. */
uint32_t plain_checksum(const void *data, size_t bytes);

#endif
