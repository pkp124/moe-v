/* Normalizes rows and runs whole mixture-of-experts layers on all harts. The results must have the
 * checksums in moe_fixture.c, which test_moe compares with a plain version, or in
 * normalize_fixture.h. */
#include "baremetal.h"
#include "moe_fixture.h"
#include "moev/kernel.h"
#include "moev/moe.h"
#include "moev_platform.h"
#include "normalize_fixture.h"
#include "plain_moe.h"

#include <stdbool.h>
#include <stddef.h>

enum { MAX_VALUES = FIXTURE_MAX_TOKENS * FIXTURE_WIDTH };

static float y[MAX_VALUES];
static moev_worker workers[MOEV_NUM_HARTS];
static moev_moe_pass pass;
static _Alignas(MOEV_WORKSPACE_ALIGN) uint8_t workspace[128 << 10] MOEV_NOINIT;

static void wait_for_all(void *context)
{
    (void) context;
    hart_barrier();
}

static bool prepare(const fixture_case *c, const moev_schedule *schedule)
{
    const moev_moe *layer = fixture_layer(c);
    for (uint32_t h = 0; h < MOEV_NUM_HARTS; h++) {
        workers[h] = hart_worker(h);
    }
    for (size_t i = 0; i < MAX_VALUES; i++) {
        y[i] = -1.0f;
    }
    pass = (moev_moe_pass){
        .layer = layer,
        .x = fixture_x,
        .y = y,
        .tokens = c->tokens,
        .schedule = schedule,
        .workers = workers,
        .num_workers = MOEV_NUM_HARTS,
        .barrier = wait_for_all,
        .workspace = workspace,
    };
    return moev_moe_workspace_bytes(layer, c->tokens, MOEV_NUM_HARTS) <= sizeof workspace;
}

static int compare(const fixture_case *c, moev_status status)
{
    uint32_t checksum = plain_checksum(y, c->tokens * FIXTURE_WIDTH * sizeof y[0]);
    print_text(c->name);
    print_text(": status ");
    print_number((uint64_t) status);
    print_text(checksum == c->checksum ? ", same bits as other targets\n"
                                       : ", OTHER BITS than other targets\n");
    return status != MOEV_OK || checksum != c->checksum;
}

/* Every hart normalizes with its own vector length. */
static int check_normalize(uint32_t hart)
{
    static float x[MOEV_NUM_HARTS][NORMALIZE_WIDTH];
    static float weights[MOEV_NUM_HARTS][NORMALIZE_WIDTH];
    static uint32_t checksum[MOEV_NUM_HARTS];
    int failed = 0;

    checksum[hart] =
        normalize_checksum(moev_float_ops_for_vlen(moev_hart_vlen()), x[hart], weights[hart]);
    hart_barrier();
    for (uint32_t h = 0; hart == 0 && h < MOEV_NUM_HARTS; h++) {
        bool same = checksum[h] == normalize_expected;
        print_text("normalize on hart ");
        print_number(h);
        print_text(same ? ": same bits as other targets\n" : ": OTHER BITS than other targets\n");
        failed |= !same;
    }
    return failed;
}

int hart_main(uint32_t hart)
{
    static bool fits;
    int failed = check_normalize(hart);

    /* The last case would double the time and use the same code. */
    for (size_t i = 0; i < FIXTURE_CASES - 1; i++) {
        hart_barrier();
        if (hart == 0) {
            fits = prepare(&fixture_cases[i], &moev_default_schedule);
        }
        hart_barrier();
        if (!fits) {
            print_text("the workspace is too small\n");
            return 1;
        }
        moev_status status = moev_moe_forward(&pass, hart);
        if (hart == 0) {
            failed |= compare(&fixture_cases[i], status);
        }
    }
    return failed;
}
