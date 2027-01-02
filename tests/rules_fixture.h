/* Rules for schedules, for tests. Uses no C library, so that firmware can use it. */
#ifndef MOEV_RULES_FIXTURE_H
#define MOEV_RULES_FIXTURE_H

#include "moev/schedule.h"

enum { RULES_LISTS = 8, RULES_HARTS = 16, RULES_ONLY = 4 };

/* Everything that the rules point to. */
typedef struct {
    moev_rules rules;
    moev_schedule schedule; /* with these rules */
    moev_condition conditions[RULES_LISTS][2];
    moev_list lists[RULES_LISTS];
    moev_take takes[RULES_HARTS][2 * RULES_LISTS];
    moev_hart_rules harts[RULES_HARTS];
    moev_only only[RULES_ONLY];
    moev_condition only_when[RULES_ONLY];
} rules_fixture;

/* One list that every hart takes from. Change it from there. */
void rules_simple(rules_fixture *f, uint32_t harts);

/* Limits each expert to the harts in its mask. With `matrices`, number i is the
 * matrix of kind MOEV_KIND_Q + i instead. */
void rules_masks(rules_fixture *f, const uint64_t *masks, uint32_t count, bool matrices,
                 uint32_t harts);

/* Different rules for each seed. Every task has a hart. */
void rules_random(rules_fixture *f, uint32_t seed, uint32_t harts);

#endif
