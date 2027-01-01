/* An int8 matrix with float results. */
#ifndef MOEV_LINEAR_H
#define MOEV_LINEAR_H

#include "moev/panels.h"

/* A weight is its int8 value times the scale of its output. */
typedef struct {
    moev_panels_i8 weights;
    const float *scales; /* one per output */
} moev_linear_i8;

#endif
