# What can a schedule policy express?

The first phase of [schedule policies](https://github.com/pkp124/moe-v/issues/16) is about what users can say, not about speed. This study writes 19 varied policies in the five parts (cut, classes, filter, prefer, take) and turns each into a plan for 12 models and 12 systems. A small simulation then hands out the tasks, and a check for each policy looks at whether the cores did what the policy means.

```mermaid
flowchart LR
    p["19 policies"] --> t["Plan"]
    m["12 models<br/>8 to 512 experts, or none"] --> t
    s["12 systems<br/>1 to 512 cores"] --> t
    t --> r["Hand out<br/>the tasks"] --> c{"Did the cores do<br/>what the policy means?"}
```

## Result

**All 19 policies can be written, and no case contradicts what its policy means.** Of 10,944 cases, 8,140 do what the policy says. In the other 2,804 the policy has nothing to act on, for example "fast cores" on a system with equal cores, and the tool can say so. [All results](results.txt).

**Eight of the 19 need words that the design didn't have yet:**

| Needed for | New word | Policies |
| --- | --- | --- |
| Shared, dense and expert parts treated differently | `part` in a class | 4 |
| A different cut or order for some of the work, such as single tokens | `cut` and `take` inside a class | 3 |
| Cutting into a fixed number of pieces | `cut: { parts: 4 }` | 3 |
| One whole cluster, or half of each | `pick: 1 cluster`, `pick: 1/2` | 2 |
| Busy experts only on fast cores, as a must | `only_on` in a filter | 1 |
| Cores that rest when memory is the limit | `when` in a filter | 1 |
| Layers without attention, such as Mamba | `mixer` as a kind of work | 1 |

**Three rules of the tool turned out to be needed:**

- A speed group that holds every core means nothing and is ignored. Otherwise "slow cores take the smallest tasks" makes all equal cores do it.
- A picked core must be able to do its work. Otherwise a matrix unit could be picked for attention scores.
- A system with one core never cuts.

## What the five parts can't say

| Policy | Why not | Proposal |
| --- | --- | --- |
| Extra copies of busy experts, popular experts in fast memory, one expert spread over several memories | This decides where weights live. It happens at loading, before the tokens are known | A separate part, `place`, in a later phase |
| Two parts of a layer at once, such as the dense part of Arctic next to its experts, or the next layer early | Policies share out the work of one stage at a time | Later, together with pipelines |
| An expert goes to the cores that had it last time | Nothing is remembered between runs | One more wish, `same_as_last_time`, when someone needs it |
| At most N cores read from a memory at the same time | `filter` can only rest the same cores for a whole layer | Leave out until a measurement asks for it |
| "The busiest quarter of the experts" | `load >= 2` compares with the average. With 64 tokens that is 1 expert of 8 in Mixtral and 26 of 278 in Qwen3-Next | Add `busiest: 1/4` if `load` proves awkward |
| Help a random core | Results stay the same, but a run can't be repeated exactly | Leave to a C function |

## Limits

- This is about the language. MoeV itself runs only the layout of OLMoE today, and can't run most of these models or systems yet.
- The simulation waits for each stage of a layer to end, has 8 tasks for each matrix, and time is only work divided by speed. Don't read speeds from it.
- Model sizes come from the published `config.json` files. Batches of tokens are drawn at random, with some experts more popular than others. Only the first and last layer are tried, with 1 and 64 tokens.
- `one_list` and `work_stealing` are only checked for running every task exactly once, which is checked for all policies.
- `balanced` counts as having no effect on systems with one memory, because its check is about working near the weights.
- Bandwidths and some core speeds are made up.
- Systems whose cores don't share addresses, and several requests at once, are left out.

## Run it

```sh
pip install numpy pyyaml
python3 coverage.py > results.txt   # about 2 minutes on 4 cores
python3 coverage.py --self-test     # the other 17 checks notice a plan without their rules
```

To try a policy, add it to [policies.yaml](policies.yaml). [models.yaml](models.yaml) and [systems.yaml](systems.yaml) hold the rest.
