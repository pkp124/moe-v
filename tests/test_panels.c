#include "moev/panels.h"
#include "test_support.h"

#include <string.h>

static void test_sizes(void)
{
    CHECK(moev_panel_count(0) == 0, "no columns");
    CHECK(moev_panel_count(1) == 1, "one column");
    CHECK(moev_panel_count(64) == 1, "one full panel");
    CHECK(moev_panel_count(65) == 2, "one column over");
    CHECK(moev_panels_i8_bytes(65, 3) == 2 * 64 * 3, "padding is counted");
}

static void test_layout(void)
{
    enum { COLS = 70, DEPTH = 3, BYTES = 2 * MOEV_PANEL_COLS * DEPTH };
    int8_t weights[COLS * DEPTH];
    int8_t storage[BYTES + 1];
    moev_panels_i8 w;

    for (int i = 0; i < COLS * DEPTH; i++) {
        weights[i] = (int8_t) (i % 127 + 1); /* never 0, so padding stands out */
    }
    memset(storage, 0x55, sizeof storage);
    CHECK(moev_panels_i8_pack(weights, COLS, DEPTH, storage, &w) == MOEV_OK, "pack");
    CHECK(w.data == storage && w.cols == COLS && w.depth == DEPTH, "descriptor");

    for (int p = 0; p < 2; p++) {
        for (int k = 0; k < DEPTH; k++) {
            for (int c = 0; c < MOEV_PANEL_COLS; c++) {
                int col = p * MOEV_PANEL_COLS + c;
                int want = col < COLS ? weights[col * DEPTH + k] : 0;
                int got = storage[(p * DEPTH + k) * MOEV_PANEL_COLS + c];
                CHECK(got == want, "panel %d input %d column %d: %d, want %d", p, k, c, got, want);
            }
        }
    }
    CHECK(storage[BYTES] == 0x55, "wrote past the end");
}

static void test_errors(void)
{
    int8_t weights[2] = {5, -128};
    int8_t storage[2 * MOEV_PANEL_COLS];
    moev_panels_i8 w;

    CHECK(moev_panels_i8_pack(weights, 1, 2, storage, &w) == MOEV_ERR_WEIGHT_RANGE,
          "-128 accepted");
    weights[1] = -127;
    CHECK(moev_panels_i8_pack(weights, 1, 2, storage, &w) == MOEV_OK, "-127 refused");
    CHECK(moev_panels_i8_pack(weights, 1, MOEV_MAX_DEPTH + 1, storage, &w) == MOEV_ERR_DEPTH,
          "depth accepted");
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    test_sizes();
    test_layout();
    test_errors();
    return EXIT_SUCCESS;
}
