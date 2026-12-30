/* One block of a vector panel kernel: MOEV_TOKENS tokens times one panel.
 *
 * Include once per token count, after defining:
 *   MOEV_TOKENS             number of tokens in the block: 1, 2, 4 or 8
 *   MOEV_W, MOEV_A, MOEV_S      LMUL suffixes for int8, int16 and int32
 *   MOEV_VW, MOEV_VA, MOEV_VS   the matching vector types
 *
 * RVV types cannot go in arrays, so the per-token code is repeated by macro.
 *
 * Products of two inputs are added in int16 and then widened into the int32
 * sums. Weights are never -128, so two products always fit. Each column is
 * summed in its own lane, which keeps the result independent of VLEN.
 *
 * With `fetch`, each step also asks the caches for the rows MOEV_ROWS_AHEAD further on, so
 * that they are in L1 when the loop gets there (ADR 0016). The first rows are
 * asked for before the loop (ADR 0019). Near the end of the
 * panel this reads a little past it, which is harmless: a prefetch never
 * faults. */

#define MOEV_CAT_(a, b) a##b
#define MOEV_CAT(a, b) MOEV_CAT_(a, b)
#define MOEV_OP(op, lmul) MOEV_CAT(op, lmul)

#define MOEV_EACH_1(M) M(0)
#define MOEV_EACH_2(M) MOEV_EACH_1(M) M(1)
#define MOEV_EACH_4(M) MOEV_EACH_2(M) M(2) M(3)
#define MOEV_EACH_8(M) MOEV_EACH_4(M) M(4) M(5) M(6) M(7)
#define MOEV_EACH_TOKEN(M) MOEV_CAT(MOEV_EACH_, MOEV_TOKENS)(M)

static inline __attribute__((always_inline)) void
MOEV_CAT(steps_, MOEV_TOKENS)(const int8_t *panel, size_t cols, size_t depth, const int8_t *x,
                              size_t x_stride, int32_t *out, size_t out_stride, bool fetch)
{
    const size_t vl = cols;
    size_t k = 0;

#define MOEV_INIT(t)                                                                               \
    MOEV_VS sum##t = MOEV_OP(__riscv_vle32_v_i32, MOEV_S)(out + (t) * out_stride, vl);
    MOEV_EACH_TOKEN(MOEV_INIT)

    for (; k + 2 <= depth; k += 2) {
        MOEV_VW row0 = MOEV_OP(__riscv_vle8_v_i8, MOEV_W)(panel + k * MOEV_PANEL_COLS, vl);
        MOEV_VW row1 = MOEV_OP(__riscv_vle8_v_i8, MOEV_W)(panel + (k + 1) * MOEV_PANEL_COLS, vl);

        if (fetch && MOEV_ROWS_AHEAD > 0) {
            uintptr_t ahead = (uintptr_t) panel + (k + MOEV_ROWS_AHEAD) * MOEV_PANEL_COLS;
            moev_prefetch(ahead);
            moev_prefetch(ahead + MOEV_PANEL_COLS);
        }

#define MOEV_MUL_FIRST(t)                                                                          \
    MOEV_VA pair##t = MOEV_OP(__riscv_vwmul_vx_i16, MOEV_A)(row0, x[(t) * x_stride + k], vl);
#define MOEV_MUL_SECOND(t)                                                                         \
    pair##t = MOEV_OP(__riscv_vwmacc_vx_i16, MOEV_A)(pair##t, x[(t) * x_stride + k + 1], row1, vl);
#define MOEV_ADD_PAIR(t) sum##t = MOEV_OP(__riscv_vwadd_wv_i32, MOEV_S)(sum##t, pair##t, vl);
#if MOEV_TOKENS >= 4
        /* One step for all tokens at a time, so that an in-order core does not
         * wait for each result, and the element width changes only twice. */
        MOEV_EACH_TOKEN(MOEV_MUL_FIRST)
        MOEV_EACH_TOKEN(MOEV_MUL_SECOND)
        MOEV_EACH_TOKEN(MOEV_ADD_PAIR)
#else
        /* Token by token. Small blocks go with large LMULs, where one operation
         * already keeps the core busy and registers for more pairs are short. */
#define MOEV_WHOLE_TOKEN(t) MOEV_MUL_FIRST(t) MOEV_MUL_SECOND(t) MOEV_ADD_PAIR(t)
        MOEV_EACH_TOKEN(MOEV_WHOLE_TOKEN)
#undef MOEV_WHOLE_TOKEN
#endif
    }

    if (k < depth) {
        MOEV_VW row = MOEV_OP(__riscv_vle8_v_i8, MOEV_W)(panel + k * MOEV_PANEL_COLS, vl);

#define MOEV_ADD_LAST(t)                                                                           \
    {                                                                                              \
        MOEV_VA one = MOEV_OP(__riscv_vwmul_vx_i16, MOEV_A)(row, x[(t) * x_stride + k], vl);       \
        sum##t = MOEV_OP(__riscv_vwadd_wv_i32, MOEV_S)(sum##t, one, vl);                           \
    }
        MOEV_EACH_TOKEN(MOEV_ADD_LAST)
    }

#define MOEV_STORE(t) MOEV_OP(__riscv_vse32_v_i32, MOEV_S)(out + (t) * out_stride, sum##t, vl);
    MOEV_EACH_TOKEN(MOEV_STORE)
}

/* Two copies of the loop, because a branch in every step costs up to 10%. */
static void MOEV_CAT(block_, MOEV_TOKENS)(const int8_t *panel, size_t cols, size_t depth,
                                          const int8_t *x, size_t x_stride, int32_t *out,
                                          size_t out_stride, bool fetch)
{
    if (fetch) {
        /* The loop only asks for rows further on, so ask for the first ones here. */
        const size_t first_rows = MOEV_ROWS_AHEAD; /* GCC warns if this is a literal 0 */
        for (size_t row = 0; row < first_rows && row < depth; row++) {
            moev_prefetch((uintptr_t) panel + row * MOEV_PANEL_COLS);
        }
        MOEV_CAT(steps_, MOEV_TOKENS)(panel, cols, depth, x, x_stride, out, out_stride, true);
    } else {
        MOEV_CAT(steps_, MOEV_TOKENS)(panel, cols, depth, x, x_stride, out, out_stride, false);
    }
}

#undef MOEV_CAT_
#undef MOEV_CAT
#undef MOEV_OP
#undef MOEV_EACH_1
#undef MOEV_EACH_2
#undef MOEV_EACH_4
#undef MOEV_EACH_8
#undef MOEV_EACH_TOKEN
#undef MOEV_INIT
#undef MOEV_MUL_FIRST
#undef MOEV_MUL_SECOND
#undef MOEV_ADD_PAIR
#undef MOEV_ADD_LAST
#undef MOEV_STORE
#undef MOEV_TOKENS
