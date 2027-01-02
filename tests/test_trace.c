/* Checks the trace buffer without any other part of MoeV. Linked with a buffer of 1000
 * bytes, and as test_trace_off without one. tools/read_trace.py reads real recordings in
 * check_trace.py. */
#include "moev/trace.h"
#include "test_support.h"

#include <string.h>

enum { HARTS = 3, PART = 320 }; /* 1000 / 3, down to a multiple of 64 */

static uint64_t time;

static uint64_t next_time(void)
{
    return time += 1ull << 32 | 1;
}

static const moev_trace_clock clock = {.now = next_time, .ticks_per_second = 7};

static uint64_t word64(const uint32_t *words, size_t at)
{
    return words[at] | (uint64_t) words[at + 1] << 32;
}

static void test_without_buffer(void)
{
    moev_trace_start(&clock, 0, 1, 0);
    CHECK(!moev_trace_is_on(0), "recording without a buffer");
    CHECK(time == 0, "the clock was read");
    MOEV_TRACE_BEGIN(0, USER, 1);
    MOEV_TRACE_END(0, USER);
}

static void test_refused(void)
{
    moev_trace_start(&clock, HARTS, HARTS, 0);
    moev_trace_start(&clock, 0, MOEV_TRACE_MAX_HARTS + 1, 0);
    moev_trace_start(&clock, 0, 16, 0); /* parts of 0 bytes */
    for (uint32_t h = 0; h <= HARTS; h++) {
        CHECK(!moev_trace_is_on(h), "hart %u", h);
    }
    MOEV_TRACE_BEGIN(MOEV_TRACE_MAX_HARTS, USER, 1); /* outside all arrays */
    MOEV_TRACE_END(MOEV_TRACE_MAX_HARTS, USER);
}

/* Fills the part of the middle hart. The others must not change. */
static void test_full(void)
{
    memset(moev_trace_begin, 0xa5, 1000);
    time = 0;
    moev_trace_start(&clock, 1, HARTS, 256);
    const uint32_t *words = (const uint32_t *) (const void *) (moev_trace_begin + PART);
    CHECK(words[0] == 0xc1fc1fc1 && words[1] == HARTS, "magic");
    CHECK(word64(words, 2) == PART * 8, "size");
    CHECK(word64(words, 4) == 64 * 8, "a new part is not empty");
    CHECK(word64(words, 12) == 7 && words[14] == 1 && words[15] == 256, "header");

    /* 256 bytes: 6 tasks with 6 values are 36 bytes each, and 3 ends 12 each. That leaves
     * 4, where no event fits. */
    for (uint32_t i = 0; i < 6; i++) {
        MOEV_TRACE_BEGIN(1, TASK, i, (1ull << 32) + 5, MOEV_DOWN, 9, 0, 1);
    }
    for (uint32_t i = 0; i < 3; i++) {
        MOEV_TRACE_END(1, TASK);
    }
    CHECK(word64(words, 4) == (64 + 252) * 8, "content %llu",
          (unsigned long long) word64(words, 4));
    CHECK(word64(words, 10) == 0, "events were lost too early");
    for (uint32_t i = 0; i < 6; i++) {
        const uint32_t *event = words + 16 + 9 * i;
        CHECK(word64(event, 0) == (i + 2) * (1ull << 32 | 1), "time of event %u", i);
        CHECK(event[2] == 2 * MOEV_TRACE_TASK, "number");
        CHECK(event[3] == i && event[4] == 5 && event[5] == 1 && event[6] == 9 && event[8] == 1,
              "values");
    }
    CHECK(words[16 + 9 * 6 + 2] == 2 * MOEV_TRACE_TASK + 1, "end");

    MOEV_TRACE_END(1, TASK);
    MOEV_TRACE_BEGIN(1, USER, 1);
    CHECK(word64(words, 10) == 2, "%llu lost", (unsigned long long) word64(words, 10));
    CHECK(word64(words, 4) == (64 + 252) * 8, "content after the end");
    CHECK(word64(words, 8) == 10 * (1ull << 32 | 1), "last time");
    for (size_t i = 0; i < 1000; i++) {
        bool is_used = i >= PART && i < PART + 64 + 252;
        CHECK(is_used || (unsigned char) moev_trace_begin[i] == 0xa5, "byte %zu changed", i);
    }

    /* The values of a span are not computed for a hart that is not recorded. */
    uint32_t computed = 0;
    MOEV_TRACE_BEGIN(0, USER, ++computed);
    CHECK(computed == 0, "computed");

    moev_trace_start(&clock, 1, HARTS, 256);
    CHECK(word64(words, 4) == 64 * 8 && word64(words, 10) == 0, "a new start keeps old events");
}

/* A later event must not fill a gap that was too small for an earlier one. */
static void test_no_gaps(void)
{
    moev_trace_start(&clock, 0, HARTS, 0);
    const uint32_t *words = (const uint32_t *) (const void *) moev_trace_begin;
    for (uint32_t i = 0; i < 20; i++) {
        MOEV_TRACE_END(0, USER);
    }
    CHECK(word64(words, 4) == (64 + 240) * 8 && word64(words, 10) == 0, "20 ends");
    MOEV_TRACE_BEGIN(0, TASK, 1, 2, 0, 4, 0, 1); /* 36 bytes, where 16 are left */
    MOEV_TRACE_END(0, TASK);                     /* 12 bytes */
    CHECK(word64(words, 4) == (64 + 240) * 8 && word64(words, 10) == 2, "the end was kept");
}

int main(int argc, char **argv)
{
    if (argc > 1) {
        check_vlen(argv[1]);
    }
    size_t bytes = (uintptr_t) moev_trace_end - (uintptr_t) moev_trace_begin;
    if (bytes == 0) {
        CHECK(argc == 1, "test_trace has no buffer");
        test_without_buffer();
        return EXIT_SUCCESS;
    }
    CHECK(bytes == 1000, "a buffer of %zu bytes", bytes);
    test_refused();
    test_full();
    test_no_gaps();
    return EXIT_SUCCESS;
}
