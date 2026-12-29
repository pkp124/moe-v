#include "moev/kernel.h"

#include "kernels/panel_i8.h"

static const moev_kernel_i8 kernels[] = {
    {.name = "panel_i8_scalar", .min_vlen = 0, .fn = moev_panel_i8_scalar},
#if MOEV_HAVE_RVV
    {.name = "panel_i8_v256", .min_vlen = 256, .fn = moev_panel_i8_v256},
    {.name = "panel_i8_v1024", .min_vlen = 1024, .fn = moev_panel_i8_v1024},
#endif
};

static const size_t kernel_count = sizeof kernels / sizeof kernels[0];

const moev_kernel_i8 *moev_kernels_i8(size_t *count)
{
    *count = kernel_count;
    return kernels;
}

const moev_kernel_i8 *moev_kernel_i8_for_vlen(unsigned vlen)
{
    const moev_kernel_i8 *best = &kernels[0];
    for (size_t i = 1; i < kernel_count && kernels[i].min_vlen <= vlen; i++) {
        best = &kernels[i];
    }
    return best;
}

unsigned moev_hart_vlen(void)
{
#if MOEV_HAVE_RVV
    /* vlenb by number, because this file is built without the vector extension. */
    unsigned long vlenb;
    __asm__ volatile("csrr %0, 0xc22" : "=r"(vlenb));
    return (unsigned) (vlenb * 8);
#else
    return 0;
#endif
}
