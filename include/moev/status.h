#ifndef MOEV_STATUS_H
#define MOEV_STATUS_H

typedef enum {
    MOEV_OK = 0,
    MOEV_ERR_DEPTH,        /* depth is above MOEV_MAX_DEPTH */
    MOEV_ERR_WEIGHT_RANGE, /* a weight is -128 */
    MOEV_ERR_SHAPE,        /* the matrices of a layer do not fit together, or it is too large */
    MOEV_ERR_RANGE,        /* a float value is infinite, not a number, or became so on the way */
    MOEV_ERR_SCHEDULE,     /* a value in the run or its schedule is out of range */
    MOEV_ERR_NO_WORKER,    /* a task, or heads or shares, that no worker may do */
    MOEV_ERR_FAST_MEMORY,  /* blocks_ahead + 1 blocks do not fit in a worker's fast memory */
    MOEV_ERR_BLOCK_SIZE,   /* a task can't be cut into blocks this small */
    MOEV_ERR_TASKS, /* next_task skipped or repeated a task or slice, or gave it to the wrong hart
                     */
    MOEV_ERR_FULL,  /* no room for the keys and values of all tokens */
    MOEV_ERR_FILE,  /* not a complete weights file that MoeV can read */
    MOEV_ERR_TOKEN, /* no token, or one that is not in the vocabulary */
} moev_status;

#endif
