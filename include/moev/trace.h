/* Records what each hart does, in the Common Trace Format. tools/read_trace.py turns a
 * recording into a folder that CTF tools read, and into JSON for Perfetto.
 *
 *   1. The program is linked with a buffer, from src/trace.ld.
 *   2. Every hart calls moev_trace_start() for itself.
 *   3. The trace points in MoeV, and those of the program, fill the buffer.
 *   4. The program saves the memory from moev_trace_begin to moev_trace_end, as it is.
 *
 * Without a buffer or moev_trace_start(), a trace point does nothing. */
#ifndef MOEV_TRACE_H
#define MOEV_TRACE_H

#include "moev/schedule.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The kinds of work: name, number of values, names of the values. This is the only
 * list of them, and tools/read_trace.py reads it too. Keep each on one line. */
#define MOEV_TRACE_SPANS(SPAN)                                                                     \
    SPAN(PASS, 2, position, tokens)        /* a whole model */                                     \
    SPAN(LAYER, 1, number)                 /* attention and MoE */                                 \
    SPAN(OUTPUT, 1, words)                 /* chooses the next token */                            \
    SPAN(ADD_NORMALIZE, 2, first, tokens)  /* between the parts of a model */                      \
    SPAN(ATTENTION, 2, position, tokens)   /* of one layer */                                      \
    SPAN(MOE, 1, tokens)                   /* of one layer */                                      \
    SPAN(QUANTIZE, 2, first, tokens)       /* attention: inputs of its matrices */                 \
    SPAN(NORMALIZE, 2, first, tokens)      /* attention: q and k */                                \
    SPAN(STORE, 2, first, heads)           /* attention: keys and values */                        \
    SPAN(HEAD, 2, token, number)           /* attention: one head of one token */                  \
    SPAN(ROUTE, 2, first, tokens)          /* MoE: chooses the experts */                          \
    SPAN(MERGE, 2, first, tokens)          /* MoE: adds the results of the experts */              \
    SPAN(MULTIPLY_GATE, 2, expert, tokens) /* MoE: gate times up */                                \
    SPAN(PREPARE, 1, tokens)               /* makes a list of tasks */                             \
    SPAN(RUN, 1, tasks)                    /* works on a list, which has this many tasks */        \
    SPAN(TASK, 6, index, expert, stage, tokens, slice, slices) /* stage: enum moev_stage */        \
    SPAN(BLOCK, 2, offset, bytes)                              /* a part of its weights */         \
    SPAN(ADD_SUMS, 1, tokens)                                  /* to those of other slices */      \
    SPAN(FETCH, 1, bytes)                                      /* starts to move a later block */  \
    SPAN(WAIT_EXPERT, 1, expert) /* a down task waits for gate and up tasks */                     \
    SPAN(BARRIER, 1, harts)      /* waits for all harts */                                         \
    SPAN(USER, 1, number)        /* for programs, to time what they like */

/* With more harts than this, moev_trace_start() records none of them. */
#define MOEV_TRACE_MAX_HARTS 512

#define MOEV_TRACE_NUMBER(name, count, ...) MOEV_TRACE_##name,
#define MOEV_TRACE_COUNT(name, count, ...) MOEV_TRACE_VALUES_##name = (count),
enum { MOEV_TRACE_SPANS(MOEV_TRACE_NUMBER) };
enum { MOEV_TRACE_SPANS(MOEV_TRACE_COUNT) };

typedef struct {
    uint64_t (*now)(void); /* the same clock on all harts. It never goes back */
    uint64_t ticks_per_second;
} moev_trace_clock;

/* The buffer, from the linker. Both are NULL in a program without one. */
extern char moev_trace_begin[] __attribute__((weak));
extern char moev_trace_end[] __attribute__((weak));

/* Starts the recording of the calling hart, and clears an earlier one. The harts get
 * equal parts of the buffer. Once a part is full, later events are only counted.
 * `vlen` is only for the reader. */
void moev_trace_start(const moev_trace_clock *clock, uint32_t hart, uint32_t num_harts,
                      uint32_t vlen);

/* The start and the end of some work on the calling hart, such as
 *
 *   MOEV_TRACE_BEGIN(hart, USER, 1);
 *   MOEV_TRACE_END(hart, USER);
 *
 * Spans must be nested. The low 32 bits of each value are kept. If the hart is not
 * recorded, the values are not computed. These two are for C only, not for C++. */
#define MOEV_TRACE_BEGIN(hart, span, ...)                                                          \
    do {                                                                                           \
        _Static_assert(sizeof((const uint64_t[]){__VA_ARGS__}) ==                                  \
                           MOEV_TRACE_VALUES_##span * sizeof(uint64_t),                            \
                       "MOEV_TRACE_SPANS has another number of values for this span");             \
        if (moev_trace_is_on(hart)) {                                                              \
            moev_trace_event(hart, 2 * MOEV_TRACE_##span, (const uint64_t[]){__VA_ARGS__},         \
                             MOEV_TRACE_VALUES_##span);                                            \
        }                                                                                          \
    } while (0)
#define MOEV_TRACE_END(hart, span)                                                                 \
    do {                                                                                           \
        if (moev_trace_is_on(hart)) {                                                              \
            moev_trace_event(hart, 2 * MOEV_TRACE_##span + 1, NULL, 0);                            \
        }                                                                                          \
    } while (0)

/* Only for the macros above. */
struct moev_trace_packet;
typedef struct {
    struct moev_trace_packet *packet; /* NULL: not recorded */
    uint64_t (*now)(void);
} moev_trace_hart;
extern moev_trace_hart moev_trace_harts[MOEV_TRACE_MAX_HARTS];
void moev_trace_event(uint32_t hart, uint32_t event, const uint64_t *values, uint32_t count);

static inline bool moev_trace_is_on(uint32_t hart)
{
    return hart < MOEV_TRACE_MAX_HARTS && moev_trace_harts[hart].packet != NULL;
}

#ifdef __cplusplus
}
#endif

#endif
