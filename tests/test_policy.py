"""Tests tools/policy.py: python3 test_policy.py <C compiler> <include folder> <sources...>

Makes the tables of every policy for systems from 1 to 512 cores, hands out the tasks of some
model layers with the real runtime (policy_run.c), and checks that the cores did what each policy
means. The checks know the systems from SYSTEMS below, and not from the tool.
"""

import copy
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import policy as tool  # noqa: E402

POLICIES = sorted((ROOT / "policies").glob("*.yaml"))
# Clusters: cores, VLEN and memory. Each has an L2, or a scratchpad.
N, W = 256, 1024
SYSTEMS = {
    "one core": [(1, N, 0)],
    "1 narrow + 1 wide": [(1, N, 0), (1, W, 0)],
    "4 equal": [(4, N, 0)],
    "8 narrow + 8 wide": [(8, N, 0), (8, W, 0)],
    "8 narrow + 1 wide": [(4, N, 0), (4, N, 0), (1, W, 0)],
    "16 clusters of 8": [(8, N, 0), (8, W, 0)] * 8,
    "scratchpads": [(4, W, 0), (4, W, 0)],
    "two memories": [(8, W, 0), (8, W, 0), (8, W, 1), (8, W, 1)],
    "four memories": [(8, W, m) for m in range(4)],
    "mixed memories": [(8, N, 0), (8, W, 1)],
    "512 cores": [(8, N, 0), (8, W, 0)] * 32,
}
MODELS = {  # experts, chosen, width, hidden, layers
    "olmoe": (64, 8, 2048, 1024, 16),
    "mixtral": (8, 2, 4096, 14336, 32),
    "qwen3": (128, 8, 2048, 768, 48),
}
GATE, UP, DOWN, Q, K, V, O, OUTPUT = range(8)
PANELS = 8
SPEED = {N: 479, W: 1128}


def system_file(clusters):
    memories = sorted({m for _, _, m in clusters})
    pads = clusters == SYSTEMS["scratchpads"]
    cores, memory = {}, {}
    for i, (count, vlen, m) in enumerate(clusters):
        cores[f"c{i}"] = {"id": i, "count": count, "isa": "rv64gcv", "vlen": vlen}
        if pads:
            memory[f"pad{i}"] = {"id": 8 + i, "kind": "scratchpad", "per": "class", "size": "1MB",
                                 "latency": 2, "base": i << 20, "cores": [f"c{i}"]}  # fmt: skip
        else:
            memory[f"l1_{i}"] = {"kind": "cache", "per": "core", "size": {f"c{i}": "32kB"},
                                 "latency": 2, "next": f"l2_{i}"}  # fmt: skip
            memory[f"l2_{i}"] = {"kind": "cache", "per": "class", "size": {f"c{i}": "256kB"},
                                 "latency": 10, "next": f"dram{m}"}  # fmt: skip
    for m in memories:
        memory[f"dram{m}"] = {"id": m, "kind": "dram", "type": "LPDDR5_6400", "channels": 2,
                              "base": (m + 2) << 30, "size": "1GB"}  # fmt: skip
    return {"schema": 2, "name": "test", "cores": cores, "memory": memory}


class Cores:
    """What the checks know about a system."""

    def __init__(self, clusters):
        self.vlen, self.cluster, self.memory = [], [], []
        for i, (count, vlen, m) in enumerate(clusters):
            self.vlen += [vlen] * count
            self.cluster += [i] * count
            self.memory += [m] * count
        self.all = range(len(self.vlen))
        self.sizes = [count for count, _, _ in clusters]
        self.mixed = len(set(self.vlen)) > 1
        self.fast = {c for c in self.all if self.mixed and self.vlen[c] == W}
        self.slow = {c for c in self.all if self.mixed and self.vlen[c] == N}
        self.speed = [SPEED[v] for v in self.vlen]


def make_runs(model, tokens, layer):
    """The runs of one layer and of the output matrix: (layer, batch, groups of equal tasks)."""
    experts, chosen, width, hidden, layers = MODELS[model]
    rng = np.random.default_rng(1)
    p = 1 / np.arange(1, experts + 1) ** 0.8
    counts = defaultdict(int)
    for _ in range(tokens):
        for e in rng.choice(experts, chosen, replace=False, p=p / p.sum()):
            counts[int(e)] += 1
    matrix = width * width // PANELS
    moe = [
        (e, kind, n, hidden * width // PANELS, PANELS)
        for e, n in sorted(counts.items()) for kind in (GATE, UP, DOWN)
    ]  # fmt: skip
    return [
        (layer, tokens, [(k - Q, k, tokens, matrix, PANELS) for k in (Q, K, V)]),
        (layer, tokens, [(3, O, tokens, matrix, PANELS)]),
        (layer, tokens, moe),
        (layers, 1, [(4, OUTPUT, 1, 4 * matrix, PANELS)]),
    ]


class Trace:
    """What every core took in one run, in order."""

    def __init__(self, text, run):
        self.layer, self.batch, groups = run
        self.tasks = [(e, k, n, n * b) for e, k, n, b, panels in groups for _ in range(panels)]
        # Every slice of a task is a step. `slices` has (count, by tokens) for each task.
        steps = [tuple(map(int, s.split(","))) for s in text.split()]
        self.steps = [(core, task) for core, task, _, _ in steps]
        self.slices = {}
        for _, task, count, by_tokens in steps:
            assert self.slices.setdefault(task, (count, by_tokens)) == (count, by_tokens)
        # The tasks in the order in which they were started.
        self.order = [[i for i in self.slices if (self.tasks[i][1] == DOWN) == d]
                      for d in (False, True)]  # fmt: skip
        tokens = {e: n for e, _, n, _, _ in groups}
        self.average = sum(tokens.values()) / len(tokens)
        self.moe = groups[0][1] == GATE
        self.stages = [[(c, self.tasks[t]) for c, t in self.steps if (self.tasks[t][1] == DOWN) == d]
                       for d in (False, True)]  # fmt: skip

    def busy(self, task):
        return self.moe and task[2] >= 2 * self.average


# ---- What each policy means -------------------------------------------------------------------


def mixed_order(t, cores):
    for stage in t.order:
        works = sorted((t.tasks[i][3] for i in stage), reverse=True)
        n = len(works)
        wanted = [works[i // 2] if i % 2 == 0 else works[n - 1 - i // 2] for i in range(n)]
        assert [t.tasks[i][3] for i in stage] == wanted


def largest_first(t, cores):
    for stage in t.order:
        works = [t.tasks[i][3] for i in stage]
        assert works == sorted(works, reverse=True)


def two_ends(t, cores):
    if not cores.slow:
        return largest_first(t, cores)
    for stage in t.stages:
        slow = [task[3] for c, task in stage if c in cores.slow]
        fast = [task[3] for c, task in stage if c in cores.fast]
        assert slow == sorted(slow) and fast == sorted(fast, reverse=True)
        assert not slow or not fast or max(slow) <= min(fast)


def check_slices(t, tasks, cut, cores):
    """Whether tasks were cut as a policy says. They follow each other in one list, from which
    so many cores take."""
    left = sum(t.tasks[i][3] for i in tasks)
    for i in tasks:
        _, _, tokens, work = t.tasks[i]
        rows = work // tokens // 64  # of the weights, in all of them 64 columns
        by_tokens = cut != "none" and cut.get("by") == "tokens"
        most = min(16, max(1, -(-tokens // 8) if by_tokens else rows // 2))
        wanted = 1
        if cut != "none" and "parts" in cut:
            wanted = min(cut["parts"], most)
        elif cut != "none" and cores > 1:
            most = most if by_tokens else min(most, max(1, rows // 128))  # 8 kB
            share = Fraction(cut["until"].split("<=")[1].strip())
            wanted = next((n for n in range(1, most) if Fraction(work, n) <= share * left / cores), most)
        assert t.slices[i] == (wanted, by_tokens), (t.slices[i], wanted, tasks.index(i))
        left -= work


def mixed_and_cut(t, cores):
    mixed_order(t, cores)
    for stage in t.order:
        check_slices(t, stage, {"until": "share_left <= 1/2"}, len(cores.all))


def balanced(t, cores):
    if len(set(cores.memory)) == 1:
        mixed_and_cut(t, cores)


def parts(number):
    """`number(t, task)` slices for each task."""

    def check(t, cores):
        for i, (count, _) in t.slices.items():
            assert count == number(t, t.tasks[i])

    return check


def early_cut(t, cores):
    mixed_order(t, cores)
    parts(lambda t, task: 2 if t.layer < 3 else 1)(t, cores)


def rest_cut(t, cores):
    mixed_order(t, cores)
    parts(lambda t, task: 1 if task[1] in PART_WORDS["expert"] else 4)(t, cores)


def planned(speeds):
    def check(t, cores):
        for stage in t.stages:
            speed = [s if speeds else 1 for s in cores.speed]
            load = [0] * len(speed)
            for c, task in stage:
                load[c] += task[3]
            most = max((task[3] for _, task in stage), default=0)
            best = sum(load) / sum(speed)
            # Greedy: nobody ends later than the average and one task of the slowest core.
            assert max(x / s for x, s in zip(load, speed)) <= best + most / min(speed) + 1e-9

    return check


def expert_stays(place):
    def check(t, cores):
        seen = defaultdict(set)
        for c, t_index in t.steps:
            seen[t.tasks[t_index][0]].add(getattr(cores, place)[c] if place else c)
        assert all(len(s) == 1 for s in seen.values())

    return check


def fast_start_busy(t, cores):
    for stage in t.stages if cores.fast else []:
        left = set()  # kinds of tasks from here on: busy or not
        for c, task in reversed(stage):
            left.add(t.busy(task))
            if c in cores.fast:
                assert t.busy(task) or True not in left
            else:
                assert not t.busy(task) or False not in left


def busy_stays_on_fast(t, cores):
    assert all(c in cores.fast for stage in t.stages for c, x in stage if t.busy(x)) or not cores.fast


def runs_only(kinds, harts):
    """In each part of the system, `harts(cores)` cores run nothing but these kinds."""

    def check(t, cores):
        limited = harts(cores)
        assert all(x[1] in kinds for stage in t.stages for c, x in stage if c in limited)

    return check


def first_of_clusters(cores):
    first, found = 0, set()
    for size in cores.sizes:
        found |= {first} if size >= 4 else set()
        first += size
    return found


def one_core(cores):
    return {0} if len(cores.all) > 1 else set()


def one_cluster(cores):
    return set(range(cores.sizes[0])) if 2 * cores.sizes[0] <= len(cores.all) else set()


def half_of_clusters(cores):
    first, found = 0, set()
    for size in cores.sizes:
        found |= set(range(first, first + size // 2))
        first += size
    return found


def rest_for_memory(t, cores):
    used = {c for c, _ in t.steps} & half_of_clusters(cores)
    memories = len(set(cores.memory))
    rate = sum(cores.speed) / 100 / (25.6 * memories)  # tokens that take as long as the weights
    if not t.moe or t.batch == 1:
        assert not used if t.batch < rate else (used or len(cores.all) > len(t.steps)
                                                or not half_of_clusters(cores))  # fmt: skip


def prompt_or_token(t, cores):
    mixed_order(t, cores) if t.batch == 1 else largest_first(t, cores)
    parts(lambda t, task: 4 if t.batch == 1 else 1)(t, cores)


def nothing_more(t, cores):
    pass


def one_runs_down(t, cores):
    runs_only({DOWN}, one_core)(t, cores)
    if one_core(cores) and t.moe and len(t.stages[1]) > 2 * len(cores.all):
        assert 0 in {c for c, _ in t.stages[1]}


CHECKS = {
    "attention_cluster": runs_only({Q, K, V, O, OUTPUT}, one_cluster),
    "balanced": balanced,  # see test_takes too
    "busy_only_on_fast": busy_stays_on_fast,
    "busy_to_fast": fast_start_busy,
    "cluster_per_expert": expert_stays("cluster"),
    "down_only_core": one_runs_down,
    "early_layers_apart": early_cut,
    "few_cores_when_memory_limits": rest_for_memory,
    "fixed_by_expert": expert_stays(None),
    "fixed_by_work": planned(True),
    "fixed_equally": planned(False),
    "guided": mixed_and_cut,
    "helper_core": runs_only(set(), first_of_clusters),
    "largest_first": largest_first,
    "near_then_busy": nothing_more,  # see test_takes
    "one_list": mixed_order,
    "prompt_and_token": prompt_or_token,
    "shared_cut_finer": rest_cut,
    "two_ends": two_ends,
    "work_stealing": nothing_more,
}


# ---- Random policies, read a second time without the tool ---------------------------------------

KIND_WORDS = {
    "gate": {GATE}, "up": {UP}, "gate_up": {GATE, UP}, "down": {DOWN}, "experts": {GATE, UP, DOWN},
    "attention": {Q, K, V, O}, "output": {OUTPUT}, "scores": set(), "shares": set(),
}  # fmt: skip
PART_WORDS = {"expert": {GATE, UP, DOWN}, "attention": {Q, K, V, O}, "output": {OUTPUT},
              "shared": set(), "mixer": set()}  # fmt: skip
COMPARE = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b,
    ">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "!=": lambda a, b: a != b,
}  # fmt: skip


def random_when(rnd):
    def term():
        fact = rnd.choice(["part", "kind", "load", "tokens", "batch_tokens", "layer", "expert"])
        if fact in ("part", "kind"):
            words = PART_WORDS if fact == "part" else list(KIND_WORDS)[:7]
            return f"{fact} {rnd.choice(['==', '!='])} {rnd.choice(list(words))}"
        value = rnd.choice({"load": ["1/2", "1", "2"], "tokens": [1, 4, 8], "batch_tokens": [1, 64],
                            "layer": [1, 7, 8], "expert": [1, 3, 20]}[fact])  # fmt: skip
        return f"{fact} {rnd.choice(list(COMPARE))} {value}"

    return " and ".join(term() for _ in range(rnd.choice([1, 1, 2])))


def random_cut(rnd):
    by = {} if rnd.random() < 0.5 else {"by": rnd.choice(["tokens", "depth"])}
    share = rnd.choice(["1/2", "0.07", "3"])
    return rnd.choice(["none", {"parts": rnd.randint(1, 16)} | by,
                       {"until": f"share_left <= {share}"} | by])  # fmt: skip


def random_policy(rnd, name):
    groups = {"fast": {"speed": ">= 1.5"}, "slow": {"speed": "< 1.5"},
              "half": {"pick": "1/2", "of": "cluster"}}  # fmt: skip
    classes = {f"c{i}": {"when": random_when(rnd)} for i in range(rnd.randrange(3))} | {"rest": {}}
    for c in classes.values():
        c |= {"cut": random_cut(rnd)} if rnd.random() < 0.5 else {}
    filters = []
    for _ in range(rnd.randrange(4)):
        if rnd.random() < 0.3:
            filters.append({"work": rnd.choice(list(classes)), "only_on": rnd.choice(list(groups))})
        else:
            words = ["scores", "shares", *rnd.sample(list(KIND_WORDS)[:7], rnd.randrange(4))]
            when = {"when": random_when(rnd)} if rnd.random() < 0.5 else {}
            filters.append({"cores": rnd.choice(list(groups)), "only": words, **when})
    wishes = [{"work": rnd.choice(list(classes)), "cores": rnd.choice(list(groups))}]
    return {"schema": 1, "name": name, "groups": groups, "classes": classes, "filter": filters,
            "prefer": wishes[: rnd.randrange(2)], "cut": random_cut(rnd),
            "take": {"order": "largest_first"}}  # fmt: skip


def holds(when, task, t):
    expert, kind, tokens, _ = task
    facts = {"load": Fraction(tokens) / Fraction(t.average), "tokens": tokens, "layer": t.layer,
             "batch_tokens": t.batch, "expert": expert}  # fmt: skip
    for term in when.split(" and ") if when else []:
        fact, compare, value = term.split()
        if fact in ("part", "kind"):
            found = kind in (PART_WORDS if fact == "part" else KIND_WORDS)[value]
            ok = found == (compare == "==")
        else:
            ok = COMPARE[compare](facts[fact], Fraction(value))
            ok = ok and (fact != "expert" or kind in PART_WORDS["expert"])
        if not ok:
            return False
    return True


def check_random(policy, t, cores, cut_classes):
    groups = {"fast": cores.fast, "slow": cores.slow, "half": half_of_clusters(cores)}

    def class_of(task):
        return next(c for c, x in policy["classes"].items() if holds(x.get("when"), task, t))

    def may(core, task):
        for f in policy["filter"]:
            if "cores" in f:
                kinds = set().union(*(KIND_WORDS[w] for w in f["only"]))
                if core in groups[f["cores"]] and holds(f.get("when"), task, t):
                    if task[1] not in kinds:
                        return False
            elif groups[f["only_on"]] and class_of(task) == f["work"]:
                if core not in groups[f["only_on"]]:
                    return False
        return True

    names = list(policy["classes"])
    wishes = [w for w in policy["prefer"] if groups[w["cores"]]]
    who_may = {}
    for stage in t.stages:
        who, later, checked = who_may, set(), {}  # equal tasks count as one
        for core, task in reversed(stage):
            if task not in who:
                who[task] = frozenset(c for c in cores.all if may(c, task)), class_of(task)
            later.add(task)
            if checked.get((core, task)) == len(later):
                continue
            checked[core, task] = len(later)
            harts, name = who[task]
            assert core in harts
            wish = {
                n: ([(core in groups[w["cores"]]) != (n == w["work"]) for w in wishes], i)
                for i, n in enumerate(names)
            }
            for other in later:
                other_harts, other_name = who[other]
                # Wishes first, then the order of the classes. Within a class, largest first
                # among tasks that the same cores may run.
                assert core not in other_harts or wish[name] <= wish[other_name]
                assert (harts, name) != (other_harts, other_name) or other[3] <= task[3]
    for stage in t.order:
        lists = defaultdict(list)
        for i in stage:
            lists[who_may[t.tasks[i]]].append(i)
        for (harts, name), tasks in lists.items():
            assert name in cut_classes or all(t.slices[i][0] == 1 for i in tasks), name
            check_slices(t, tasks, policy["classes"][name].get("cut", policy["cut"]), len(harts))


def make_plan(path, system, model="olmoe", given=None):
    experts, chosen, _, _, layers = MODELS[model]
    return tool.Plan(tool.read_policy(path), tool.System(system_file(SYSTEMS[system])),
                     tool.Model(layers, experts, chosen), given)  # fmt: skip


def random_plans(count):
    """Policies that the tool accepts, each for one system."""
    rnd = random.Random(1)
    systems = ["4 equal", "8 narrow + 8 wide", "8 narrow + 1 wide", "mixed memories"]
    while count:
        policy = random_policy(rnd, f"random{count}")
        system = rnd.choice(systems)
        try:
            plan = tool.Plan(policy, tool.System(system_file(SYSTEMS[system])), None, None, False)
        except tool.PolicyError as e:
            assert "no core may run" in str(e), f"{e}: {policy}"
            continue
        count -= 1
        yield policy, system, plan


def test_runtime(compiler, include, sources):
    assert {p.stem for p in POLICIES} == set(CHECKS)
    cases, tables, text, cut_classes = [], [], [], {}
    for path in POLICIES:
        for system in SYSTEMS:
            # Only this policy depends on the model.
            for model in MODELS if path.stem.startswith("few_cores") else ["olmoe"]:
                tables.append(make_plan(path, system, model).write_c(f"policy{len(tables)}"))
                for m in [model] if path.stem.startswith("few_cores") else MODELS:
                    for tokens, layer in ((1, 0), (64, 7)):
                        for run in make_runs(m, tokens, layer):
                            groups = " ".join(" ".join(map(str, g)) for g in run[2])
                            text.append(f"{len(tables) - 1} {run[0]} {run[1]} {groups} -1")
                            cases.append((path.stem, system, m, run))
    for policy, system, plan in random_plans(100):
        real = plan.real_cuts(plan.tasks)
        cut_classes[policy["name"]] = {c for c, cut in real.items() if cut != tool.NO_CUT}
        tables.append(plan.write_c(f"policy{len(tables)}"))
        for tokens, layer in ((1, 0), (64, 7)):
            for run in make_runs("olmoe", tokens, layer):
                groups = " ".join(" ".join(map(str, g)) for g in run[2])
                text.append(f"{len(tables) - 1} {run[0]} {run[1]} {groups} -1")
                cases.append((policy, system, "olmoe", run))
    with tempfile.TemporaryDirectory() as folder:
        names = ", ".join(f"&policy{i}" for i in range(len(tables)))
        (Path(folder) / "policies.h").write_text(
            "\n".join(tables) + f"\nstatic const moev_schedule *const policies[] = {{{names}}};\n"
        )
        program = f"{folder}/run"
        subprocess.run([compiler, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{folder}",
                        f"-I{include}", f"{ROOT}/tests/policy_run.c", *sources, "-o", program],
                       check=True)  # fmt: skip
        out = subprocess.run([program], input="\n".join(text), capture_output=True, text=True,
                             check=True).stdout.splitlines()  # fmt: skip
    assert len(out) == 2 * len(cases)
    systems = {name: Cores(clusters) for name, clusters in SYSTEMS.items()}
    for (name, system, model, run), status, steps in zip(cases, out[::2], out[1::2]):
        where = f"{name} on {system}, {model}, {run[1]} tokens"
        assert status == "0", f"{where}: status {status}"
        trace = Trace(steps, run)
        done = Counter(t for _, t in trace.steps)
        assert done == {i: trace.slices[i][0] for i in range(len(trace.tasks))}, where
        try:
            if isinstance(name, dict):
                check_random(name, trace, systems[system], cut_classes[name["name"]])
            else:
                CHECKS[name](trace, systems[system])
        except AssertionError:
            raise AssertionError(f"{where}: the cores did something else") from None
    print(f"{len(tables)} tables, {len(cases)} runs")


def test_takes():
    """The order in which cores look for work, and the schedules of ADR 0013."""
    everyone = [(0, 0, False, False)] * 4
    cases = {  # order, divide, what each core of 2n2w takes, whether speeds count
        "one_list": ("mixed", "work", everyone, True),
        "largest_first": ("largest_first", "work", everyone, True),
        "fixed_by_expert": ("mixed", "experts", [(0, h, False, False) for h in range(4)], True),
        "fixed_equally": ("mixed", "equal", [(0, h, False, False) for h in range(4)], False),
        "fixed_by_work": ("mixed", "work", [(0, h, False, False) for h in range(4)], True),
        "work_stealing": ("mixed", "work", [(0, h, True, False) for h in range(4)], True),
        "two_ends": ("largest_first", "work", [(0, 0, False, h < 2) for h in range(4)], True),
    }
    system = tool.System(tool.read_yaml(ROOT / "systems/2n2w.yaml"))
    for name, (order, divide, takes, speeds) in cases.items():
        plan = tool.Plan(tool.read_policy(ROOT / f"policies/{name}.yaml"), system)
        assert plan.rules["all"]["order"] == order and plan.rules["all"]["divide"] == divide, name
        assert plan.takes == [(t,) for t in takes], f"{name}: {plan.takes}"
        assert (".speed = 1128" in plan.write_c()) == speeds, name
    # Lists 0: busy, 1: rest. Cores 0 to 7 are slow and have memory 0, the others memory 1.
    plan = make_plan(ROOT / "policies/near_then_busy.yaml", "mixed memories")
    assert [t[:3] for t in plan.takes[0]] == [(1, 0, 0), (0, 0, 0), (1, 0, 1), (0, 0, 1)]
    assert [t[:3] for t in plan.takes[8]] == [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)]
    plan = make_plan(ROOT / "policies/balanced.yaml", "two memories")
    assert [t[0] for t in plan.takes] == [(0, c // 16, True, False) for c in range(32)]


START = "schema: 1\nname: test\n"
BAD = {  # a file, and a part of the message
    "schema: 2\nname: test\n": "schema",
    "schema: 1\nname: 2fast\n": "name",
    START + "takes: {}\n": "Did you mean 'take'",
    START + "take: { order: biggest }\n": "biggest",
    START + "take: { lists: socket }\n": "socket",
    START + "take: { lists: 4 }\n": "4",
    START + "take: { block: 32kB }\n": "block",
    START + "take: { from_back: slow }\n": "slow",
    START + "cut: { until: work <= 1/2 }\n": "until",
    START + "cut: { parts: 1/2 }\n": "parts",
    START + "cut: { parts: 17 }\n": "1 to 16",
    START + "cut: { parts: 0 }\n": "1 to 16",
    START + "cut: { parts: 2, until: share_left <= 1 }\n": "one of",
    START + "cut: { by: tokens }\n": "one of",
    START + "cut: { parts: 2, by: width }\n": "width",
    START + "cut: { until: share_left <= 1/3 }\n": "0.33",
    START + "cut: { until: share_left <= 0 }\n": "above 0",
    START + "classes: { a: { cut: all } }\n": "classes.a.cut",
    START + "groups: { a: { cores: [0, 1] } }\n": "cores",
    START + "groups: { a: { pick: 4, of: cluster } }\n": "number of cores",
    START + "groups: { a: { pick: 3/2 } }\n": "at most 1",
    START + "groups: { a: { pick: p0.c1 } }\n": "p0.c1",
    START + "groups: { a: { speed: 1000 } }\n": "speed",
    START + "classes: { a: { when: load >= 2 } }\n": "last class",
    START + "classes: { a: {}, b: {} }\n": "nothing is left",
    START + "classes: { a: { when: load >= 2 or layer < 3 }, b: {} }\n": "can't read",
    START + "classes: { a: { when: core == 3 }, b: {} }\n": "core",
    START + "classes: { a: { when: part > expert }, b: {} }\n": "== and !=",
    START + "classes: { a: { when: load >= 0.001 }, b: {} }\n": "too fine",
    START + "classes: { a: { when: layer == 16 }, b: {} }\n": "16 layers",
    START + "classes: { a: { when: expert >= 64 }, b: {} }\n": "64 experts",
    START + "prefer: [{ work: busy, cores: fast }]\n": "busy",
    START + "prefer: near_weights\n": "list",
    START + "filter: [{ cores: a, only: [down] }]\n": "a",
    START + "groups: { a: { pick: 1/1 } }\nfilter: [{ cores: a, only: [shares, scores, down] }]\n":
        "no core may run gate",
    START + "groups: { a: { pick: 1/1 } }\nfilter: [{ cores: a, only: [experts] }]\n":
        "no core may run scores",
    START + "groups: { a: { pick: 1/1 } }\n"
    "filter: [{ cores: a, only: [down], when: batch_tokens == 1 }]\n": "no core may run gate",
    START + "parameters: { cut: 1 }\n": "parameter",
    "schema: 1\nuse: balanced\nwith: { sise: 1/2 }\n": "Did you mean 'size'",
    "schema: 1\nname: default\n": "words of C",
    START + "groups: { a: }\n": "mapping",
    START + "groups: { a: { pick: 1 } }\nfilter: [5]\n": "mapping",
    START + "take: { order: [mixed] }\n": "mixed",
    START + "classes: { '*/': { when: load >= 2 }, b: {} }\n": "not a name",
    START + "classes: { a: { when: tokens >= 1.5 }, b: {} }\n": "too fine",
    START + "classes: { a: { when: layer != 99 }, b: {} }\n": "16 layers",
    START + "classes: { a: { when: expert != 99 }, b: {} }\n": "64 experts",
    "schema: 1\nuse: no_such_policy\n": "no_such_policy",
    START + "classes: { a: {}, b: { when: nonsense } }\n": "nothing is left",
    START + "classes: { a: { when: load >= 0 and part != mixer }, b: { when: nonsense }, c: {} }\n":
        "can't read",
}  # fmt: skip


def try_policy(folder, text, *options):
    path = Path(folder) / "test.yaml"
    path.write_text(text)
    (Path(folder) / "balanced.yaml").write_text((ROOT / "policies/balanced.yaml").read_text())
    header = b"MOEVOLMO" + np.array([1, 64, 2048, 1024, 16, 16, 64, 8, 9, 9, 0, 0, 0, 0, 0, 0],
                                    dtype="<u4").tobytes()  # fmt: skip
    (Path(folder) / "model").write_bytes(header)
    return subprocess.run(
        [sys.executable, ROOT / "tools/policy.py", path, "--system", ROOT / "systems/2n2w.yaml",
         "--model", Path(folder) / "model", *options],
        capture_output=True, text=True,
    )  # fmt: skip


def test_refusals():
    with tempfile.TemporaryDirectory() as folder:
        for text, wanted in BAD.items():
            result = try_policy(folder, text, "-o", f"{folder}/out.c")
            assert result.returncode == 1 and wanted in result.stderr, f"{text}{result}"
            assert "Traceback" not in result.stderr and not Path(f"{folder}/out.c").exists(), text
        text = START + "groups: { a: { pick: 1 }, b: { speed: '> 1' } }\n"
        for option, wanted in (("--model", "nothing"), ("-o", "no/out.c"), ("--report", "no/r")):
            result = try_policy(folder, text, option, f"{folder}/{wanted}")
            assert result.returncode == 1 and "Traceback" not in result.stderr, result
        result = try_policy(folder, text, "--system", f"{folder}/model")
        assert result.returncode == 1 and "model" in result.stderr and "Trace" not in result.stderr
        for option in ("a=p0.c2", "a=p9", "a", "b=p0.c0", "c=p0.c0"):
            result = try_policy(folder, text, "--group", option)
            assert result.returncode == 1 and "--group" in result.stderr, f"{option}: {result}"


FAST = "groups: { fast: { speed: '>= 1.5' }, slow: { speed: '< 1.5' } }\n"
ACCEPTED = {  # a file for 2n2w, and its notes
    # Every kind of work has a core, but not always the same one.
    FAST + "filter: [{ cores: slow, only: [experts], when: batch_tokens == 1 },\n"
    "  { cores: fast, only: [attention, output, scores, shares] }]\n": ["still does its share"],
    FAST + "classes: { e: { when: part == expert }, rest: {} }\n"
    "filter: [{ work: e, only_on: fast }, { work: rest, only_on: slow },\n"
    "  { cores: fast, only: [experts, scores, shares] },\n"
    "  { cores: slow, only: [attention, output, scores, shares] }]\n":
        ["filter, rule 3 makes no difference", "filter, rule 4 makes no difference"],
    "take: { divide: experts, help: none }\n":
        ["take.divide makes no difference", "take.help makes no difference"],
    "classes: { a: { when: load >= 2 }, b: { when: load >= 3 }, c: {} }\n": ["class b gets no work"],
    "classes: { a: { when: load >= 2 and load < 1 }, c: {} }\n": ["class a gets no work"],
    "classes: { a: { when: part != mixer }, c: {} }\n":
        ["no work of part mixer yet", "class c gets no work"],
    "classes: { a: { when: part == dense }, c: {} }\n":
        ["no work of part dense yet", "class a gets no work"],
    FAST + "classes: { a: { when: load >= 2 }, c: {} }\n"
    "prefer: [{ work: a, cores: fast }, { work: c, cores: fast }]\n":
        ["prefer, rule 2 makes no difference"],
    "classes: { a: { when: load >= 2, take: { divide: equal, lists: core } }, c: {} }\n": [],
    # Filters that take nothing away.
    FAST + "filter: [{ cores: slow, only: [], when: load >= 2 and load < 1 }]\n":
        ["still does its share", "filter, rule 1 makes no difference"],
    FAST + "filter: [{ cores: slow, only: [experts], when: part == expert }]\n":
        ["still does its share", "filter, rule 1 makes no difference"],
    FAST + "filter: [{ cores: slow, only: [down, scores, shares] },\n"
    "  { cores: slow, only: [experts, scores, shares] }]\n": ["filter, rule 2 makes no difference"],
    FAST + "filter: [{ cores: slow, only: [down, scores] }]\n": [],
    FAST + "filter: [{ cores: slow, only: [experts, attention, output, scores] }]\n": [],
    "classes: { a: { when: load < 1 }, c: {} }\n": [],
    # A load depends on the number of tokens: with one or two, no expert has twice the average.
    FAST + "classes: { a: { when: load >= 2 }, c: {} }\n"
    "filter: [{ work: a, only_on: fast }, { cores: fast, only: [attention], when: batch_tokens <= 2 }]\n":
        ["still does its share"],
    "classes: { a: { when: load > 8 }, c: {} }\n": ["class a gets no work"],  # 8 of 64 experts
    "classes: { a: { when: load == 8 }, c: {} }\n": [],
    "classes: { a: { when: load >= 2 and batch_tokens < 3 }, c: {} }\n": ["class a gets no work"],
    "classes: { a: { when: load >= 2 and batch_tokens == 3 }, c: {} }\n": [],
    "parameters:\nfilter:\nprefer:\ngroups:\ntake:\n": [],
}  # fmt: skip


def test_notes():
    with tempfile.TemporaryDirectory() as folder:
        for text, wanted in ACCEPTED.items():
            result = try_policy(folder, START + "cut: none\n" + text)
            notes = re.findall("  note: (.*)", result.stdout)
            assert result.returncode == 0 and len(notes) == len(wanted), f"{text}{result}"
            assert all(w in n for w, n in zip(wanted, notes)), f"{text}{notes}"
        # Cuts that the runtime can't make are not reported as cuts.
        one = "groups: { one: { pick: 1 } }\nfilter: [{ work: d, only_on: one }]\n"
        classes = "classes: { d: { when: kind == down, cut: %s }, rest: { cut: none } }\n"
        for cut, more, is_cut in (
            ("{ until: share_left <= 0.1 }", "", True),
            ("{ until: share_left <= 0.1 }", one, False),
            ("{ until: share_left <= 0.1 }", "take: { lists: core }\n", True),
            ("{ until: share_left <= 0.1 }", "take: { lists: core, help: none }\n", False),
            ("{ parts: 4 }", one, True),
            ("{ parts: 4, by: tokens }", "", True),
        ):
            result = try_policy(folder, START + classes % cut + more)
            assert result.returncode == 0, result
            assert ("  d: tasks are cut" in result.stdout) == is_cut, f"{cut} {more}{result}"
            assert ("classes.d.cut makes no difference" in result.stdout) != is_cut, result
        for tokens in (1, 8, 9):
            text = f"classes: {{ a: {{ when: batch_tokens == {tokens}, cut: {{ parts: 4, by: tokens }} }}, "
            result = try_policy(folder, START + "cut: none\n" + text + "rest: {} }\n")
            assert ("  a: tasks are cut" in result.stdout) == (tokens > 8), result
        result = try_policy(folder, "schema: 1\nuse: balanced\nwith: { size: 1/4 }\n")
        assert result.returncode == 0, result
    # Without `lists: memory`, the wish has nothing to choose from.
    policy = {"schema": 1, "name": "near", "cut": "none", "prefer": ["near_weights"]}
    plan = tool.Plan(policy, tool.System(system_file(SYSTEMS["two memories"])))
    assert plan.notes == ["prefer, rule 1 makes no difference here"]
    # With one memory, the wish has no effect, as the note says.
    policy |= {
        "groups": {"fast": {"speed": ">= 1.5"}}, "take": {"lists": "core"},
        "classes": {"busy": {"when": "load >= 2"}, "rest": {}},
        "prefer": [{"work": "busy", "cores": "fast"}],
    }  # fmt: skip
    plans = [
        tool.Plan({**policy, "prefer": wishes}, tool.System(system_file([(2, N, 0), (2, W, 0)])))
        for wishes in (policy["prefer"], ["near_weights", *policy["prefer"]])
    ]
    assert plans[0].takes == plans[1].takes and "one memory" in plans[1].notes[0]


def test_systems():
    """Which cores share the closest shared level."""
    both = ["c0", "c1"]
    pad = {"kind": "scratchpad", "size": "1MB", "stride": "1MB"}

    def clusters(**more):
        raw = system_file([(4, N, 0), (4, N, 0)])
        raw["memory"] |= more
        return [c.cluster for c in tool.System(raw).cores]

    halves, one = [0] * 4 + [1] * 4, [0] * 8
    far = {"far": {**pad, "per": "system", "latency": 20, "cores": both}}
    near = {"near": {**pad, "per": "class", "latency": 2, "cores": both}}
    close = {"close": {**pad, "per": "system", "latency": 2, "cores": both}}
    own = {"own": {**pad, "per": "core", "latency": 1, "cores": both}}
    assert clusters() == halves and clusters(**far) == halves and clusters(**own) == halves
    assert clusters(**far, **near) == halves and clusters(**close) == one
    raw = system_file([(4, N, 0), (4, N, 0)])
    for k in ("l2_0", "l2_1"):
        del raw["memory"][k]
    for k in ("l1_0", "l1_1"):
        raw["memory"][k]["next"] = "l3"
    raw["memory"]["l3"] = {"kind": "cache", "per": "system", "size": "1MB", "latency": 30,
                           "next": "dram0"}  # fmt: skip
    assert [c.cluster for c in tool.System(raw).cores] == one
    raw["simulation"] = None
    raw["cores"]["c0"] = {"id": 0, "count": 4, "isa": "rv64gc"}  # no vector unit
    policy = tool.read_policy(ROOT / "policies/one_list.yaml")
    plan = tool.Plan(policy, tool.System(raw))
    assert plan.takes[0] == () and plan.takes[4] and "no matrices" in plan.report()
    loop = copy.deepcopy(raw)
    loop["memory"]["l3"]["next"] = "l3"
    for broken in ({"schema": 1}, {**raw, "memory": None}, loop, {**raw, "cores": {"a": 3}}):
        try:
            tool.System(broken)
        except tool.PolicyError:
            continue
        raise AssertionError(f"accepted: {broken}")
    code = make_plan(ROOT / "policies/early_layers_apart.yaml", "one core").write_c()
    assert "{MOEV_FACT_LAYER, MOEV_LESS, 3}" in code
    # Constants that the built-in schedule and the kernels need.
    code = make_plan(ROOT / "policies/one_list.yaml", "scratchpads").write_c()
    assert code.count(".blocks_ahead = 1") == 8 and code.count(".start_apart = 10368") == 8


def test_shares():
    """Limits on work that is not a task, which the traces can't show."""
    for word, kind in (("scores", "HEADS"), ("shares", "SHARES")):
        policy = {"schema": 1, "name": "x", "groups": {"a": {"pick": 1}},
                  "filter": [{"cores": "a", "only": [word]}]}  # fmt: skip
        plan = tool.Plan(policy, tool.System(system_file(SYSTEMS["4 equal"])))
        assert f"{{.kinds = 1u << MOEV_KIND_{kind}}}" in plan.write_c()
    policy["filter"][0]["only"] = []  # neither of them, by two limits that exclude each other
    code = tool.Plan(policy, tool.System(system_file(SYSTEMS["4 equal"]))).write_c()
    assert "MOEV_KIND_HEADS}" in code and "MOEV_KIND_SHARES}" in code and ".only = 0x3" in code


def test_limited_by():
    """Experts get only some of the tokens, so memory is their limit for longer."""
    plan = make_plan(ROOT / "policies/few_cores_when_memory_limits.yaml", "16 clusters of 8")
    found = {min(x.conditions[0].value): x.conditions[1].value for x in plan.limits}
    assert found[0] > found[3], found
    first = re.search(r"up to (\d+) tokens at once in the experts, and (\d+)", plan.report())
    assert (found[0], found[3]) == (int(first[1]), int(first[2]))


def test_report():
    policy = """
groups:
  fast: { speed: ">= 1.5" }
  helper: { pick: 1, of: cluster, at_most: 1/4 }
  one: { pick: 1, of: system }
classes:
  busy: { when: part == expert and load >= busy }
  rest: {}
parameters: { busy: 2 }
filter: [{ cores: helper, only: [scores] }, { cores: one, only: [down] }]
prefer: [{ work: busy, cores: fast }]
cut: none
"""
    wanted = """test on 4 cores
  group fast: p1.c0, p1.c1
  group helper: none
  group one: p0.c1
  tasks are not cut
  p0.c0: rest, then busy
  p0.c1: rest, then busy. Only down
  p1.c0, p1.c1: busy, then rest
  note: group one was named in the command: p0.c1
  note: group helper has no cores here, so its rules have no effect
"""
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "base.yaml").write_text(START + policy)
        other = "schema: 1\nname: other\nuse: base\nwith: { busy: 3 }\n"
        result = try_policy(folder, other, "-o", f"{folder}/out.c")
        code = Path(f"{folder}/out.c").read_text()
        assert "MOEV_AT_LEAST, 300" in code and "const moev_schedule other =" in code, result
        result = try_policy(folder, START + policy, "--group", "one=p0.c1")
        assert result.stdout == wanted, result.stdout + result.stderr


def main():
    assert all(yaml.safe_load(p.read_text())["name"] == p.stem for p in POLICIES)
    test_takes()
    test_refusals()
    test_notes()
    test_systems()
    test_shares()
    test_limited_by()
    test_report()
    test_runtime(sys.argv[1], sys.argv[2], sys.argv[3:])


if __name__ == "__main__":
    main()
