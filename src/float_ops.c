#include "kernels/float_ops.h"

const moev_float_ops *moev_float_ops_for_vlen(unsigned vlen)
{
#if MOEV_HAVE_RVV
    if (vlen >= 128) {
        return &moev_float_ops_rvv;
    }
#endif
    (void) vlen;
    return &moev_float_ops_scalar;
}
