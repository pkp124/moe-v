/* Packs weights into a file, or multiplies by the weights in one.
 *
 *   shared_weights pack <weights>
 *   shared_weights run <weights> <results> <vlen>
 *
 * CTest packs once and runs at each vector length, which shows that harts with
 * different vector lengths can use one copy of the weights. */
#include "moev/matmul.h"
#include "test_support.h"

#include <string.h>

enum { COLS = 1000, DEPTH = 257, TOKENS = 11 };

static int8_t storage[(COLS + MOEV_PANEL_COLS - 1) / MOEV_PANEL_COLS * MOEV_PANEL_COLS * DEPTH];

static void pack(const char *path)
{
    static int8_t weights[COLS * DEPTH];
    uint32_t seed = 1;
    moev_panels_i8 w;

    for (size_t i = 0; i < sizeof weights; i++) {
        weights[i] = random_weight(&seed);
    }
    CHECK(moev_panels_i8_bytes(COLS, DEPTH) == sizeof storage, "storage size");
    CHECK(moev_panels_i8_pack(weights, COLS, DEPTH, storage, &w) == MOEV_OK, "pack");

    FILE *f = fopen(path, "wb");
    CHECK(f && fwrite(storage, sizeof storage, 1, f) == 1 && fclose(f) == 0, "write %s", path);
}

static void run(const char *weights_path, const char *results_path)
{
    static int8_t x[TOKENS * DEPTH];
    static int32_t out[TOKENS * COLS];
    uint32_t seed = 2;

    FILE *f = fopen(weights_path, "rb");
    CHECK(f && fread(storage, sizeof storage, 1, f) == 1 && fclose(f) == 0, "read %s",
          weights_path);
    for (size_t i = 0; i < sizeof x; i++) {
        x[i] = random_input(&seed);
    }

    const moev_kernel_i8 *kernel = moev_kernel_i8_for_vlen(moev_hart_vlen());
    moev_panels_i8 w = {.data = storage, .cols = COLS, .depth = DEPTH};
    moev_matmul_i8(kernel, &w, 0, moev_panel_count(COLS), x, DEPTH, TOKENS, out, COLS);
    printf("VLEN %u used %s\n", moev_hart_vlen(), kernel->name);

    f = fopen(results_path, "wb");
    CHECK(f && fwrite(out, sizeof out, 1, f) == 1 && fclose(f) == 0, "write %s", results_path);
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[1], "pack") == 0) {
        pack(argv[2]);
    } else if (argc == 5 && strcmp(argv[1], "run") == 0) {
        check_vlen(argv[4]);
        run(argv[2], argv[3]);
    } else {
        fprintf(stderr, "usage: shared_weights pack <weights> | run <weights> <results> <vlen>\n");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
