/* How the runtime applies the rules of a schedule. */
#ifndef MOEV_RULES_H
#define MOEV_RULES_H

#include "moev/schedule.h"

struct moev_rules_state;

moev_status moev_rules_check(const moev_rules *rules, uint32_t num_workers);

size_t moev_rules_workspace_bytes(uint32_t num_tasks, uint32_t num_experts, uint32_t num_workers);

/* Sorts the tasks of the run into lists. The schedule and the tasks were checked,
 * except whether every task has a hart, and whether it fits there. */
moev_status moev_rules_init(const moev_run *run, struct moev_rules_state *state);

const moev_task *moev_rules_next(const moev_run *run, struct moev_rules_state *state,
                                 uint32_t hart);

/* Whether a hart may run a task that the rules did not hand out. */
bool moev_rules_allow(const moev_run *run, const struct moev_rules_state *state,
                      const moev_task *task, uint32_t hart);

/* In schedule.c: whether the hart can cut the task into blocks that it can hold. */
bool moev_task_fits(const moev_run *run, const moev_task *task, uint32_t hart);

#endif
