#include "rules_fixture.h"

static void connect(rules_fixture *f, uint32_t lists, uint32_t harts)
{
    f->rules = (moev_rules){.lists = f->lists,
                            .num_lists = lists,
                            .only = f->only,
                            .num_only = RULES_ONLY,
                            .harts = f->harts,
                            .num_harts = harts};
    f->schedule = (moev_schedule){.rules = &f->rules};
    for (uint32_t i = 0; i < RULES_LISTS; i++) {
        f->lists[i] = (moev_list){.when = f->conditions[i]};
    }
    for (uint32_t i = 0; i < RULES_ONLY; i++) {
        f->only[i] = (moev_only){0};
    }
    for (uint32_t h = 0; h < harts; h++) {
        f->harts[h] = (moev_hart_rules){.takes = f->takes[h]};
    }
}

void rules_simple(rules_fixture *f, uint32_t harts)
{
    connect(f, 1, harts);
    for (uint32_t h = 0; h < harts; h++) {
        f->takes[h][0] = (moev_take){0};
        f->harts[h].num_takes = 1;
    }
}

void rules_masks(rules_fixture *f, const uint64_t *masks, uint32_t count, bool matrices,
                 uint32_t harts)
{
    connect(f, count, harts);
    for (uint32_t i = 0; i < count; i++) {
        f->conditions[i][0] = (moev_condition){
            .fact = matrices ? MOEV_FACT_KIND : MOEV_FACT_EXPERT,
            .compare = MOEV_EQUAL,
            .value = matrices ? MOEV_KIND_Q + i : i,
        };
        f->lists[i].num_conditions = i + 1 < count;
        for (uint32_t h = 0; h < harts; h++) {
            if (masks[i] >> h & 1) {
                f->takes[h][f->harts[h].num_takes++] = (moev_take){.list = i};
            }
        }
    }
}

static uint32_t draw(uint32_t *state, uint32_t below)
{
    *state = *state * 1664525 + 1013904223;
    return (*state >> 16) % below;
}

static moev_condition random_condition(uint32_t *state)
{
    static const uint32_t most[MOEV_NUM_FACTS] = {
        [MOEV_FACT_TOKENS] = 8, [MOEV_FACT_LOAD] = 300, [MOEV_FACT_BATCH_TOKENS] = 16,
        [MOEV_FACT_EXPERT] = 8, [MOEV_FACT_LAYER] = 3,  [MOEV_FACT_KIND] = MOEV_NUM_KINDS,
    };
    enum moev_fact fact = (enum moev_fact) draw(state, MOEV_NUM_FACTS);
    /* The last compare, MOEV_ONE_OF, is not for a load. */
    uint32_t compares = MOEV_NUM_COMPARES - (fact == MOEV_FACT_LOAD);
    return (moev_condition){.fact = fact,
                            .compare = (enum moev_compare) draw(state, compares),
                            .value = draw(state, most[fact])};
}

void rules_random(rules_fixture *f, uint32_t seed, uint32_t harts)
{
    static const size_t block_bytes[] = {0, 128, 1536};
    uint32_t state = seed * 2654435761u + 1;
    uint32_t lists = 1 + draw(&state, 4);
    connect(f, lists, harts);
    for (uint32_t i = 0; i < lists; i++) {
        f->lists[i].num_conditions = i + 1 < lists ? 1 + draw(&state, 2) : 0;
        f->lists[i].order = (enum moev_order) draw(&state, 3);
        f->lists[i].divide = (enum moev_divide) draw(&state, MOEV_NUM_DIVIDES);
        for (uint32_t c = 0; c < 2; c++) {
            f->conditions[i][c] = random_condition(&state);
        }
        uint32_t cut = draw(&state, 3);
        f->lists[i].slices = cut == 1 ? 1 + draw(&state, MOEV_MAX_SLICES) : 0;
        f->lists[i].share_left = cut == 2 ? 1 + draw(&state, 200) : 0;
        f->lists[i].by_tokens = draw(&state, 2);
    }
    for (uint32_t i = 0; i < RULES_ONLY; i++) {
        f->only[i] = (moev_only){.kinds = draw(&state, 1u << MOEV_NUM_KINDS),
                                 .first_expert = draw(&state, 4),
                                 .num_experts = draw(&state, 4),
                                 .when = &f->only_when[i],
                                 .num_conditions = draw(&state, 2)};
        f->only_when[i] = random_condition(&state);
    }
    uint32_t does_all = draw(&state, harts);
    for (uint32_t h = 0; h < harts; h++) {
        moev_hart_rules *hart = &f->harts[h];
        hart->speed = draw(&state, 5);
        hart->block_bytes = block_bytes[draw(&state, 3)];
        hart->blocks_ahead = draw(&state, 4);
        hart->start_apart = draw(&state, 2) * 640;
        hart->only = h == does_all ? 0 : draw(&state, 1u << RULES_ONLY);
        uint32_t first = draw(&state, lists);
        for (uint32_t i = 0; i < lists; i++) {
            if (h == does_all || draw(&state, 2)) {
                f->takes[h][hart->num_takes++] = (moev_take){.list = (first + i) % lists,
                                                             .part = draw(&state, harts),
                                                             .help = draw(&state, 2),
                                                             .from_back = draw(&state, 2)};
            }
        }
        /* Some harts come back to their lists, to help. */
        for (uint32_t i = 0, count = hart->num_takes; i < count && draw(&state, 2); i++) {
            f->takes[h][hart->num_takes] = f->takes[h][i];
            f->takes[h][hart->num_takes++].help = true;
        }
    }
}
