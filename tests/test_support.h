/* Small helpers for the test programs. A failed check ends the test. */
#ifndef MOEV_TEST_SUPPORT_H
#define MOEV_TEST_SUPPORT_H

#include "moev/kernel.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond, ...)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "%s:%d: failed: %s: ", __FILE__, __LINE__, #cond);                     \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fputc('\n', stderr);                                                                   \
            exit(EXIT_FAILURE);                                                                    \
        }                                                                                          \
    } while (0)

/* Fails if this hart does not have the vector length that CTest asked for. */
static inline void check_vlen(const char *expected)
{
    unsigned vlen = moev_hart_vlen();
    CHECK(vlen == strtoul(expected, NULL, 10), "VLEN is %u, expected %s", vlen, expected);
}

/* xorshift32, so that every platform sees the same data. */
static inline uint32_t next_random(uint32_t *state)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

static inline int8_t random_weight(uint32_t *state)
{
    return (int8_t) ((int) (next_random(state) % 255) - 127); /* never -128 */
}

static inline int8_t random_input(uint32_t *state)
{
    return (int8_t) ((int) (next_random(state) % 256) - 128);
}

#endif
