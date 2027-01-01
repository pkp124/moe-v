/* Multiplies rows of int8 by one or more matrices, whose panels are tasks in the
 * shared list. */
#ifndef MOEV_PRODUCTS_H
#define MOEV_PRODUCTS_H

#include "moev/linear.h"
#include "moev/schedule.h"

enum { MOEV_MAX_PRODUCTS = 3 };

/* The caller fills in everything above `run`, before moev_products_init(). */
typedef struct {
    const int8_t *x;       /* x[row * depth + input] */
    const float *x_scales; /* one per row */
    uint32_t rows;

    uint32_t count; /* of the matrices, which all have the same depth */
    struct {
        const moev_linear_i8 *matrix;
        float *out; /* out[row * cols + output] */
    } products[MOEV_MAX_PRODUCTS];
    uint32_t first_expert;     /* matrix i is expert first_expert + i for the schedule, */
    enum moev_kind first_kind; /* and of kind first_kind + i */
    uint32_t layer_number;

    const moev_schedule *schedule;
    const moev_worker *workers;
    uint32_t num_workers;

    moev_run run;
    int32_t *sums; /* [hart][row][MOEV_PANEL_COLS], for the task that a hart works on */
} moev_products;

/* `panels` in all matrices together, and `experts` as the schedule numbers them. */
size_t moev_products_workspace_bytes(size_t panels, uint32_t experts, uint32_t rows,
                                     uint32_t num_workers);

/* One hart calls this. Then every hart calls moev_run_worker(&products->run), and
 * after a barrier one calls moev_run_finish(&products->run). */
moev_status moev_products_init(moev_products *products, void *workspace);

#endif
