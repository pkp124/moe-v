/* Runs the small random model with schedules that tools/policy.py made. */
#define MOEV_DECLARE_POLICIES                                                                      \
    extern const moev_schedule cluster_per_expert, busy_to_fast, two_ends, work_stealing;
#define MOEV_POLICIES &cluster_per_expert, &busy_to_fast, &two_ends, &work_stealing
#include "forward_check.c"
