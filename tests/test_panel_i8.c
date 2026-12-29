/* Compares every kernel this hart can run with a plain matrix multiply on the
 * unpacked weights, for whole panels and for panels cut in depth. Each buffer ends at an unmapped
 * page, so reading or writing past the end crashes the test. */
#define _DEFAULT_SOURCE
#include "moev/matmul.h"
#include "test_support.h"

#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CANARY INT32_C(0x5a5a5a5a)

typedef struct {
    void *map;
    size_t map_bytes;
    void *data;
} guarded;

static guarded guarded_alloc(size_t bytes)
{
    size_t page = (size_t) sysconf(_SC_PAGESIZE);
    size_t used = (bytes + page - 1) / page * page;
    guarded g = {.map_bytes = used + page};

    g.map = mmap(NULL, g.map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(g.map != MAP_FAILED, "mmap of %zu bytes", g.map_bytes);
    CHECK(mprotect((char *) g.map + used, page, PROT_NONE) == 0, "mprotect");
    g.data = (char *) g.map + used - bytes;
    return g;
}

static void guarded_free(guarded g)
{
    munmap(g.map, g.map_bytes);
}

typedef enum { RANDOM, EXTREME } fill;

/* Computes one panel in blocks of `rows` inputs, and leaves the result in `out`. */
static void multiply_in_blocks(const moev_kernel_i8 *kernel, const moev_panels_i8 *w, size_t panel,
                               size_t rows, enum moev_fetch fetch, const int8_t *x, size_t x_stride,
                               size_t tokens, int32_t *out, size_t out_stride)
{
    size_t first = panel * MOEV_PANEL_COLS;
    size_t cols = w->cols - first < MOEV_PANEL_COLS ? w->cols - first : MOEV_PANEL_COLS;
    for (size_t t = 0; t < tokens; t++) {
        memset(out + t * out_stride + first, 0, cols * sizeof *out);
    }
    for (size_t k = 0; k < w->depth; k += rows) {
        size_t depth = w->depth - k < rows ? w->depth - k : rows;
        kernel->fn(w->data + first * w->depth + k * MOEV_PANEL_COLS, cols, depth, x + k, x_stride,
                   tokens, out + first, out_stride, fetch);
    }
}

static void check_result(const char *name, const int8_t *weights, size_t cols, size_t depth,
                         const int8_t *x, size_t x_stride, size_t tokens, const int32_t *out,
                         size_t out_stride)
{
    for (size_t j = 0; j < (tokens - 1) * out_stride + cols; j++) {
        size_t t = j / out_stride, c = j % out_stride;
        int64_t want = CANARY; /* the gap between rows must stay untouched */
        if (c < cols) {
            want = 0;
            for (size_t k = 0; k < depth; k++) {
                want += (int64_t) x[t * x_stride + k] * weights[c * depth + k];
            }
        }
        CHECK(out[j] == want, "%s: %zu columns, depth %zu, %zu tokens: [%zu][%zu] is %d", name,
              cols, depth, tokens, t, c, (int) out[j]);
    }
}

static void run_case(size_t cols, size_t depth, size_t tokens, fill mode)
{
    const size_t x_stride = depth + 3;
    const size_t out_stride = cols + 5;
    const size_t x_len = (tokens - 1) * x_stride + depth;
    const size_t out_len = (tokens - 1) * out_stride + cols;
    uint32_t seed = (uint32_t) (cols * 1000003 + depth * 1009 + tokens);

    guarded weights_mem = guarded_alloc(cols * depth);
    guarded panels_mem = guarded_alloc(moev_panels_i8_bytes(cols, depth));
    guarded x_mem = guarded_alloc(x_len);
    guarded out_mem = guarded_alloc(out_len * sizeof(int32_t));
    int8_t *weights = weights_mem.data;
    int8_t *x = x_mem.data;
    int32_t *out = out_mem.data;

    for (size_t i = 0; i < cols * depth; i++) {
        /* Extreme: alternate columns reach the largest and smallest sums. */
        weights[i] = mode == RANDOM ? random_weight(&seed) : i / depth % 2 ? 127 : -127;
    }
    for (size_t i = 0; i < x_len; i++) {
        x[i] = mode == RANDOM ? random_input(&seed) : INT8_MIN;
    }

    moev_panels_i8 w;
    CHECK(moev_panels_i8_pack(weights, cols, depth, panels_mem.data, &w) == MOEV_OK, "pack");

    size_t count;
    const moev_kernel_i8 *kernels = moev_kernels_i8(&count);
    for (size_t i = 0; i < count && kernels[i].min_vlen <= moev_hart_vlen(); i++) {
        /* Compute the panels in two parts, as two tasks would. */
        size_t panels = moev_panel_count(cols);
        for (size_t j = 0; j < out_len; j++) {
            out[j] = CANARY;
        }
        moev_matmul_i8(&kernels[i], &w, panels / 2, panels, x, x_stride, tokens, out, out_stride);
        moev_matmul_i8(&kernels[i], &w, 0, panels / 2, x, x_stride, tokens, out, out_stride);

        check_result(kernels[i].name, weights, cols, depth, x, x_stride, tokens, out, out_stride);

        /* Every even cut, up to a few, and one odd cut, which is slower but right. */
        static const size_t rows[] = {2, 3, 4, 16, 64, 128};
        for (size_t r = 0; r < sizeof rows / sizeof rows[0] && rows[r] < depth && depth < 1000;
             r++) {
            for (size_t p = 0; p < panels; p++) {
                multiply_in_blocks(&kernels[i], &w, p, rows[r], (enum moev_fetch)((r + p) % 3), x,
                                   x_stride, tokens, out, out_stride);
            }
            check_result(kernels[i].name, weights, cols, depth, x, x_stride, tokens, out,
                         out_stride);
        }
    }

    guarded_free(weights_mem);
    guarded_free(panels_mem);
    guarded_free(x_mem);
    guarded_free(out_mem);
}

int main(int argc, char **argv)
{
    static const size_t cols[] = {1, 31, 63, 64, 65, 127, 200};
    static const size_t depths[] = {0, 1, 2, 3, 64, 129};

    if (argc > 1) {
        check_vlen(argv[1]);
    }
    for (size_t c = 0; c < sizeof cols / sizeof cols[0]; c++) {
        for (size_t d = 0; d < sizeof depths / sizeof depths[0]; d++) {
            /* 1 to 17 tokens reach every block size and every remainder. */
            for (size_t tokens = 1; tokens <= 17; tokens++) {
                run_case(cols[c], depths[d], tokens, RANDOM);
            }
        }
    }
    run_case(65, 129, 9, EXTREME);
    run_case(2, MOEV_MAX_DEPTH, 1, EXTREME); /* the largest sum that fits int32 */
    return EXIT_SUCCESS;
}
