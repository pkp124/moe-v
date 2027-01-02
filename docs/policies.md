# Schedule policies

A schedule policy says how the cores of a system share the work of a model. It changes speed, never results. Without one, all cores take tasks from one shared list ([ADR 0013](adr/0013-scheduling.md)).

```mermaid
flowchart LR
    p["Policy<br/>policies/*.yaml"] --> t["tools/policy.py"]
    s["System file<br/>systems/*.yaml"] --> t
    w["Weights file<br/>optional"] -.-> t
    t --> c["C tables"] --> r["Runtime applies them<br/>after routing"]
    t --> e["Report: what each<br/>rule became"]
```

A policy has no system details, such as core ids, numbers of cores or bytes. So one file works on one core and on hundreds. The tool reads those details from the system file. See [ADR 0022](adr/0022-schedule-rules.md) for the reasons.

## Use one

[policies/](../policies) has 20 files to start from. To see what one means on a system:

```sh
python3 tools/policy.py policies/busy_to_fast.yaml --system systems/2n2w.yaml
```

```
busy_to_fast on 4 cores
  group fast: p1.c0, p1.c1
  tasks are cut until share_left <= 0.5
  p0.c0, p0.c1: rest, then busy
  p1.c0, p1.c1: busy, then rest
```

`p1.c0` is core 0 of processor 1 in the system file. To put a policy in a program, with CMake:

```cmake
include(MoevPolicy)
moev_add_policy(my_program policies/busy_to_fast.yaml SYSTEM ${PROJECT_SOURCE_DIR}/systems/2n2w.yaml)
```

```c
extern const moev_schedule busy_to_fast; /* the `name` in the file, which is also the file's name */
pass.moe_schedule = &busy_to_fast;
pass.matrix_schedule = &busy_to_fast;    /* attention and the output matrix */
```

The number of cores in the program must be that of the system file. The tool needs PyYAML.

## Write one

```yaml
schema: 1
name: busy_first
parameters: { busy: 2 }

groups:
  fast:   { speed: ">= 1.5" }                       # compared with the slowest core
  helper: { pick: 1, of: cluster, at_most: 1/4 }    # one core of each cluster of 4 or more
classes:
  busy: { when: part == expert and load >= busy }   # twice the average number of tokens
  rest: {}                                          # the last class takes everything else
filter: [{ cores: helper, only: [scores, shares] }] # they run no matrices
prefer: [{ work: busy, cores: fast }]
take: { order: largest_first }
```

Every part can be left out.

| Part | Question | Values |
| --- | --- | --- |
| `cut` | How large is a task? | `{ until: share_left <= 1/2 }` (the default), `{ parts: 4 }` or `none`. See below |
| `classes` | What kinds of tasks are there? | Each has `when`, and can have its own `cut` and `take`. The first one that fits counts |
| `filter` | Which cores may run them? | A must. `{ cores: group, only: [kinds] }` or `{ work: class, only_on: group }` |
| `prefer` | Who starts with what? | A wish, and idle cores ignore it. `near_weights` or `{ work: class, cores: group }`. The first wish counts most |
| `take` | In which order, and whom to help? | See below |

**Cutting tasks**

A task multiplies one panel of weights. Cut into slices, it can keep several cores busy. This helps at the end of a step, when few tasks are left, and on systems with many cores.

| Form | Slices of a task |
| --- | --- |
| `until: share_left <= 1/2` | As few as possible, so that each is at most half of what a core still has to do on average. Tasks are whole at first, and small at the end. Takes hundredths up to 100, so 0.33 and not 1/3 |
| `parts: 4` | 4, or fewer if the task is too small. At most 16 |
| `none` | 1 |

What a core still has to do is the work in its list from this task on, divided by the cores that own the list. Gate and up tasks come first and are counted without the down tasks. Tasks that a filter leaves to other cores are counted apart. `until` never cuts a list that only one core takes from, and makes at most 16 slices.

`by` says where the cuts are, as in `{ parts: 4, by: tokens }`:

| `by` | A slice has | Cost | Smallest slice |
| --- | --- | --- | --- |
| `depth` (default) | Some of the weights, all tokens | The cores add their sums | 2 inputs, and 8 kB with `until` |
| `tokens` | All weights, some of the tokens | Each slice reads the weights again | 8 tokens |

So one token can't be cut by tokens, and the report says that such a class is not cut. [ADR 0023](adr/0023-slices.md) has the reasons and measurements.

**Groups of cores**

| Form | Cores |
| --- | --- |
| `speed: ">= 1.5"` | At least 1.5 times as fast as the slowest. Empty if that is every core |
| `pick: 1` | One core of each `cluster`, `memory` or `system`, as `of` says. The slowest that can do the work |
| `pick: 1/2`, `pick: 1 cluster` | Half of them, or a whole cluster |
| `at_most: 1/4` | No cores where the pick would be more than a quarter |

A cluster is the cores that share the closest shared cache or scratchpad.

**Conditions in `when`** are joined with `and`:

| Word | Meaning |
| --- | --- |
| `part` | `expert`, `attention` or `output`, with `==` or `!=` |
| `kind` | `gate`, `up`, `gate_up`, `down`, `experts`, `attention` or `output`, with `==` or `!=` |
| `load` | Tokens of an expert, compared with the average of the experts in use |
| `tokens`, `batch_tokens` | Tokens of the task, and of the whole run. For the output matrix the run has 1 |
| `layer`, `expert` | Numbers in the model. `layer` is that of experts and attention. The output matrix comes after the last layer, so its `layer` is the number of layers. Use `part == output` to find it |
| `limited_by` | `memory` or `compute`: whether reading weights or computing takes longer. An estimate from measured core speeds and the peak bandwidth of the memory. Needs `--model` |

**Kinds of work in `only`** are the kinds above, and two that are not tasks: `scores` (the heads of attention) and `shares` (routing, normalizing and adding results). A filter can have a `when` too. It then covers matrices, but not scores and shares.

**Fields of `take`**

| Field | Values, default first |
| --- | --- |
| `order` | `mixed` (large and small in turn), `largest_first`, `as_listed` |
| `lists` | One list for the `system`, or one for each `memory`, `cluster` or `core` |
| `divide` | How tasks are dealt out to these lists: `work` (by the speed of the cores), `equal` (the same for every core) or `experts` (each expert to one list) |
| `help` | `nearest_first` or `none`: what a core does when its own list is empty. Today it helps the lists with the next numbers, which starts near it only if neighbours are numbered next to each other |
| `from_back` | A group that takes the last tasks first |

To change parameters of a policy without copying it. The file must be in the same folder:

```yaml
schema: 1
name: busier_first
use: busy_first
with: { busy: 3 }
```

## One exact core

A policy can't name a core, but the command can. This replaces the cores that `pick` would choose:

```sh
python3 tools/policy.py policies/down_only_core.yaml --system systems/2n2w.yaml --group one=p1.c1
```

With CMake, add `GROUPS one=p1.c1`. A whole processor is `p1`, and several are separated by commas.

## What the tool refuses, and what it only reports

- **Refused:** unknown words, system details, work that no core may do, a last class with a condition, and layers or experts that the model doesn't have (with `--model`).
- **Reported:** rules that make no difference on this system, such as "fast cores" where all are equal, classes that get no work, and rules that the runtime can't follow yet. All reported rules can be left out together. A wish between two classes that never occur in the same batch is not noticed.

Speeds of cores were measured for VLEN 256 and 1024 only. A policy that needs the speed of another core is refused.

## Not possible yet

- Weights in several memories ([#53](https://github.com/pkp124/moe-v/issues/53)). With `lists: memory`, cores already finish the list of their own memory first, but all weights are still in one of them.
- Shared experts, dense parts and layers without attention. The words exist, and the tool reports that the runtime has no such work.
- Copies of experts, and pipelines between cores. For anything else there is `next_task`, a C function ([schedule.h](../include/moev/schedule.h)).

[The coverage study](studies/policy-coverage/README.md) lists what the five parts can and can't express.
