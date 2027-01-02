/* Runs the small random model with one exact core limited to down tasks. Its recording shows
 * whether the core did anything else. */
#define MOEV_DECLARE_POLICIES extern const moev_schedule down_only_core;
#define MOEV_POLICIES &down_only_core
#include "forward_check.c"
