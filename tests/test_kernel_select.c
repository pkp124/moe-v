#include "test_support.h"

#include <string.h>

static void check_choice(unsigned vlen, const char *name)
{
    const char *got = moev_kernel_i8_for_vlen(vlen)->name;
    CHECK(strcmp(got, name) == 0, "VLEN %u gets %s, want %s", vlen, got, name);
}

int main(int argc, char **argv)
{
    check_choice(0, "panel_i8_scalar");
    check_choice(128, "panel_i8_scalar");
#ifdef __riscv
    check_choice(256, "panel_i8_v256");
    check_choice(512, "panel_i8_v256");
    check_choice(1024, "panel_i8_v1024");
    check_choice(2048, "panel_i8_v1024");
#else
    check_choice(1024, "panel_i8_scalar");
#endif
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    return EXIT_SUCCESS;
}
