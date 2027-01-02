/* Adds the int32 sums of slices that have only some of the weights. */
#ifndef MOEV_SUMS_H
#define MOEV_SUMS_H

#include "kernels/float_ops.h"
#include "moev/panels.h"
#include "moev/schedule.h"
#include "moev/trace.h"

/* Call it after the last block of a slice. `sums` are those of the slice, as
 * sums[token * MOEV_PANEL_COLS + column]. Returns true if the caller has to turn `sums`
 * into results. They are then complete for all tokens of the block.
 *
 * Until the last slice has come, the sums so far are kept where the results go: at
 * results[token * stride + column]. Both take 4 bytes, and int32 sums are exact, so the
 * order in which the slices come makes no difference. */
static inline bool moev_add_sums(const moev_run *run, const moev_block *block, uint32_t hart,
                                 const moev_float_ops *ops, int32_t *sums, size_t cols,
                                 float *results, size_t stride)
{
    _Static_assert(sizeof(float) == sizeof(int32_t), "sums are kept in place of results");
    if (!moev_block_needs_sums(block)) {
        return true;
    }
    MOEV_TRACE_BEGIN(hart, ADD_SUMS, block->tokens);
    const uint32_t before = moev_sums_lock(run, block);
    const bool is_last = before + 1 == block->slice.count;
    for (size_t i = 0; i < block->tokens; i++) {
        int32_t *mine = sums + i * MOEV_PANEL_COLS;
        float *shared = results + i * stride;
        if (is_last) {
            ops->add_int32(mine, shared, cols);
        } else if (before == 0) {
            ops->copy((int8_t *) shared, (const int8_t *) mine, cols * sizeof *mine);
        } else {
            ops->add_int32(shared, mine, cols);
        }
    }
    if (!is_last) {
        moev_sums_unlock(run, block);
    }
    MOEV_TRACE_END(hart, ADD_SUMS);
    return is_last;
}

#endif
