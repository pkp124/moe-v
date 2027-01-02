#!/usr/bin/env python3
"""Turns a schedule policy into the C tables of moev/schedule.h, for one system.

    python3 tools/policy.py policies/balanced.yaml --system systems/2n2w.yaml -o balanced.c

A policy says what should happen in words that every system has (docs/policies.md). This tool
works out what that means for the cores and memories of a system file, and reports it.
"""

import argparse
import copy
import difflib
import itertools
import math
import re
import struct
import sys
from collections import namedtuple
from fractions import Fraction
from pathlib import Path

import yaml

# Measured on gem5 (docs/studies/scheduling), in multiply-adds per 100 cycles.
SPEED_OF_VLEN = {256: 479, 1024: 1128}
# Bytes per second of one channel, from the data sheet.
BANDWIDTH = {"DDR4_2400": 19.2e9, "DDR5_6400": 25.6e9, "LPDDR5_6400": 12.8e9}
MAX_PARTS = 16  # MOEV_MAX_SLICES
START_APART = 10368  # bytes, as in the built-in schedule (ADR 0019)

MATRICES = ["GATE", "UP", "DOWN", "Q", "K", "V", "O", "OUTPUT"]  # in the order of moev_kind
KINDS = {
    "gate": ["GATE"], "up": ["UP"], "gate_up": ["GATE", "UP"], "down": ["DOWN"],
    "experts": ["GATE", "UP", "DOWN"], "attention": ["Q", "K", "V", "O"], "output": ["OUTPUT"],
    "scores": ["HEADS"], "shares": ["SHARES"], "mixer": [],
}  # fmt: skip
PARTS = {"expert": KINDS["experts"], "attention": KINDS["attention"], "output": KINDS["output"]}
FUTURE_PARTS = ["shared", "dense", "mixer"]  # the runtime has no such work yet
LEVELS = ["system", "memory", "cluster", "core"]
ORDERS = {"mixed": "MIXED", "largest_first": "LARGEST_FIRST", "as_listed": "AS_LISTED"}
COMPARE = {
    "<": "LESS", "<=": "AT_MOST", "==": "EQUAL", ">=": "AT_LEAST", ">": "MORE", "!=": "NOT_EQUAL",
    "in": "ONE_OF",
}  # fmt: skip
TOKENS_AT_ONCE = 8  # in a kernel, so a cut by tokens leaves at least as many to a slice
TEST = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b,
    ">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "!=": lambda a, b: a != b,
    "in": lambda a, b: a in b,
}  # fmt: skip

Core = namedtuple("Core", "id name vlen cluster memory scratchpad speed")
Condition = namedtuple("Condition", "fact compare value")
Model = namedtuple("Model", "layers experts chosen")
Cut = namedtuple("Cut", "parts share by_tokens")  # parts 0: until this share. Both 0: no cuts
NO_CUT = Cut(0, 0, False)
Table = namedtuple("Table", "work conditions barred")  # one moev_list. barred: ids of cores
Limit = namedtuple("Limit", "cores kinds conditions")  # one moev_only
RESERVED = """auto break case char const continue default do double else enum extern float for goto if
    inline int long main register restrict return short signed sizeof static struct switch typedef
    union unsigned void volatile while""".split()


class PolicyError(Exception):
    pass


def join_takes(takes):
    """Joins takes of one list that follow each other: helping starts with the own part."""
    found = []
    for take in takes:
        if found and take[0] == found[-1][0]:
            found.pop()
        found.append(take)
    return tuple(found)


def check_words(mapping, allowed, where):
    if not isinstance(mapping, dict):
        raise PolicyError(f"{where}: must be a mapping")
    for word in mapping:
        choose(word, allowed, where)
    return mapping


def names_of(mapping, where):
    """A mapping whose keys the user chose, such as groups. An empty one may be left blank."""
    mapping = {} if mapping is None else mapping
    for name in check_words(mapping, mapping, where):
        if not re.fullmatch(r"[A-Za-z_]\w*", str(name)):
            raise PolicyError(f"{where}: '{name}' is not a name")
    return mapping


def choose(word, allowed, where):
    allowed = [str(a) for a in allowed]
    if not isinstance(word, str) or word not in allowed:
        close = difflib.get_close_matches(str(word), allowed, 1)
        hint = f". Did you mean '{close[0]}'?" if close else f". Known: {', '.join(allowed)}"
        raise PolicyError(f"{where}: unknown word '{word}'{hint}")
    return word


def number(text, where):
    try:
        return Fraction(str(text).strip())
    except (ValueError, ZeroDivisionError):
        raise PolicyError(f"{where}: '{text}' is not a number") from None


# ---- Inputs -----------------------------------------------------------------------------------


def read_yaml(path):
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise PolicyError(f"{path}: {e}") from None
    if not isinstance(data, dict):
        raise PolicyError(f"{path}: must be a mapping")
    return data


class System:
    """Cores of a system file (ADR 0008 and 0012), with the level that each one belongs to."""

    def __init__(self, raw):
        if raw.get("schema") != 2 or not raw.get("cores") or not raw.get("memory"):
            raise PolicyError("the system file must have schema 2, cores and memory")
        try:
            self.read(raw)
        except (KeyError, TypeError, AttributeError, ValueError, IndexError) as e:
            raise PolicyError(f"the system file can't be read: {type(e).__name__} {e}") from None

    def read(self, raw):
        self.cores, self.memories = [], {}
        memory = raw["memory"]
        classes = sorted(raw["cores"].items(), key=lambda item: item[1]["id"])
        clusters, homes = {}, {}
        for name, entry in classes:
            first = len(self.cores)
            mine = {k: m for k, m in memory.items() if self.has(m, name)}
            caches = {k: m for k, m in mine.items() if m["kind"] == "cache"}
            level = next((k for k in caches if k not in {m["next"] for m in caches.values()}), None)
            shared = []  # levels that cores share
            seen = set()
            while level in caches:
                if level in seen:
                    raise ValueError(f"the caches after {level} form a loop")
                seen.add(level)
                shared += [level] if caches[level]["per"] != "core" else []
                level = caches[level]["next"]
            pads = [k for k, m in mine.items() if m["kind"] == "scratchpad"]
            shared += [k for k in pads if mine[k]["per"] != "core"]
            # The closest one. Of equally close ones, that of the fewest cores.
            shared = min(shared, default=None,
                         key=lambda k: (mine[k]["latency"], mine[k]["per"] == "system"))  # fmt: skip
            drams = [k for k, m in memory.items() if m["kind"] == "dram"]
            home = level if level in drams else drams[0]
            self.memories[home] = memory[home]
            for i in range(int(entry["count"])):
                if shared is None:
                    place = (name, i)
                else:
                    place = (shared, name if memory[shared]["per"] == "class" else None)
                vlen = int(entry.get("vlen", 0))
                self.cores.append(
                    Core(first + i, f"p{entry['id']}.c{i}", vlen,
                         clusters.setdefault(place, len(clusters)),
                         homes.setdefault(home, len(homes)), bool(pads), SPEED_OF_VLEN.get(vlen))
                )  # fmt: skip
        clock = ((raw.get("simulation") or {}).get("gem5") or {}).get("clock", "1GHz")
        value, unit = re.fullmatch(r"([\d.]+)([GM])Hz", clock).groups()
        self.clock = float(value) * {"G": 1e9, "M": 1e6}[unit]

    @staticmethod
    def has(level, name):
        if "cores" in level:
            return name in level["cores"]
        return not isinstance(level.get("size"), dict) or name in level["size"]

    def need_speeds(self, why):
        for core in self.cores:
            if not core.vlen:
                raise PolicyError(f"{why} compares speeds, and {core.name} has no vector unit")
            if core.speed is None:
                raise PolicyError(
                    f"{why} needs the speed of cores with VLEN {core.vlen}, which was not "
                    "measured. Measure it with firmware/kernel_speed.c, and add it to SPEED_OF_VLEN"
                )

    def bytes_per_cycle(self):
        total = 0
        for name, memory in self.memories.items():
            if memory["type"] not in BANDWIDTH:
                raise PolicyError(f"limited_by: the bandwidth of {name} is not known")
            total += BANDWIDTH[memory["type"]] * int(memory.get("channels", 1))
        return total / self.clock


def read_model(path):
    with open(path, "rb") as f:
        header = f.read(72)
    if len(header) < 72 or header[:8] != b"MOEVOLMO":
        raise PolicyError(f"{path}: not a weights file of MoeV")
    layers, _, experts, chosen = struct.unpack_from("<4I", header, 24)
    return Model(layers, experts, chosen)


def put_parameters(value, parameters, key=None):
    """Replaces parameters where a number is expected: after a comparison, and in some fields.
    Elsewhere the same word can be the name of a class or a group."""
    if isinstance(value, dict):
        return {k: put_parameters(v, parameters, k) for k, v in value.items()}
    if isinstance(value, list):
        return [put_parameters(v, parameters) for v in value]
    if isinstance(value, str):
        if key in ("parts", "pick", "at_most"):
            return parameters.get(value, value)
        return re.sub(r"([<>=]\s*)([a-z_]\w*)",
                      lambda m: m[1] + str(parameters.get(m[2], m[2])), value)  # fmt: skip
    return value


def read_policy(path):
    data = read_yaml(path)
    chosen, name = {}, None
    if "use" in data:
        check_words(data, ["schema", "name", "use", "with"], path)
        if data.get("schema") != 1:
            raise PolicyError(f"{path}: schema must be 1")
        chosen = names_of(data.get("with"), f"{path}: with")
        name = data.get("name")
        path = Path(path).parent / f"{data['use']}.yaml"
        data = read_yaml(path)
    check_words(data, ["schema", "name", "parameters", *SECTIONS], path)
    if data.get("schema") != 1:
        raise PolicyError(f"{path}: schema must be 1")
    data["name"] = name or data.get("name")
    parameters = names_of(data.pop("parameters", None), f"{path}: parameters")
    check_words(chosen, list(parameters), f"{path}: with")
    for name in parameters:
        if name in WORDS:
            raise PolicyError(f"{path}: a parameter can't be called '{name}'")
    return put_parameters(data, {**parameters, **chosen})


SECTIONS = ["cut", "groups", "classes", "filter", "prefer", "take"]
FACTS = ["part", "kind", "load", "tokens", "batch_tokens", "expert", "layer", "limited_by"]
WORDS = {*SECTIONS, *FACTS, *KINDS, *PARTS, *FUTURE_PARTS, *LEVELS, *ORDERS, "share_left", "and", "depth"}


# ---- From words to tables ---------------------------------------------------------------------


KIND_NUMBERS = range(10)  # MATRICES, then HEADS and SHARES
DEFAULT_CUT = {"until": "share_left <= 1/2"}
DEFAULT_TAKE = {"order": "mixed", "lists": "system", "divide": "work", "help": "nearest_first"}


class Plan:
    def __init__(self, policy, system, model=None, given=None, explain=True, check=True):
        self.policy, self.system, self.model = policy, system, model
        self.notes = []
        self.name = str(policy.get("name", ""))
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name) or self.name in RESERVED:
            raise PolicyError(
                "name: use small letters, digits and _, start with a letter, and avoid words of C"
            )
        classes = names_of(policy.get("classes"), "classes") or {"all": {}}
        self.classes = {name: c or {} for name, c in classes.items()}
        self.groups = self.find_groups(given or {})
        self.cuts = self.find_cuts()
        self.rules = {name: self.take_rule(name) for name in self.classes}
        divided = [rule for rule in self.rules.values() if self.is_divided(rule)]
        ways = {rule["divide"] for rule in divided}
        if {"work", "equal"} <= ways:
            raise PolicyError("take.divide: one policy can't use both work and equal")
        if "work" in ways:
            self.system.need_speeds("take.divide: work")
        self.ignore_speed = "equal" in ways
        self.limits = self.find_limits()
        self.lists = self.find_lists()
        self.tasks = self.check_work() if check else None
        self.wishes = self.find_wishes()
        self.parts = self.number_parts()
        self.takes = [self.takes_of(core) for core in system.cores]
        if explain:
            self.explain(given)

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def is_divided(self, rule):
        return len({self.place(c, rule["lists"]) for c in self.system.cores}) > 1

    def meaning(self, tasks):
        """What the tables do with these tasks. Policies with the same meaning act alike here."""
        lists = []
        cuts = self.real_cuts(tasks)
        for t in self.lists:
            rule = self.rules[t.work]
            divide = rule["divide"] if self.is_divided(rule) else None
            lists.append((t.conditions, rule["order"], divide, cuts[t.work]))
        barred = [
            {i for i, (_, task) in enumerate(tasks)
             if task["kind"] not in x.kinds and self.holds(x.conditions, task)}
            for x in self.limits
        ]  # fmt: skip
        known, cores = {}, []
        for core, takes in zip(self.system.cores, self.takes):
            limits = tuple(i for i, x in enumerate(self.limits) if core.id in x.cores)
            if (takes, limits) not in known:
                never = set().union(*(barred[i] for i in limits))
                mine = {take[0] for take in takes}
                allowed = {i for i, (t, _) in enumerate(tasks) if t in mine and i not in never}
                useful = {tasks[i][0] for i in allowed}
                steps = join_takes(take for take in takes if take[0] in useful)
                other = [self.may_do(core, kind) for kind in (8, 9)]
                known[takes, limits] = steps, allowed, other
            cores.append(known[takes, limits])
        return lists, cores

    def real_cuts(self, tasks):
        """The cut of each class, or NO_CUT if it can't cut any of these tasks."""
        found, seen = dict.fromkeys(self.classes, NO_CUT), {}
        for index, task in tasks:
            work = self.lists[index].work
            cut, rule = self.cuts[work], self.rules[work]
            if found[work] != NO_CUT or cut.parts == 1 or cut == NO_CUT:
                continue
            if cut.by_tokens and task["tokens"] <= TOKENS_AT_ONCE:
                continue
            against = tuple(
                task["kind"] not in x.kinds and self.holds(x.conditions, task) for x in self.limits
            )
            if not cut.parts and (index, against) not in seen:
                barred = self.lists[index].barred.union(
                    *(x.cores for x, is_against in zip(self.limits, against) if is_against)
                )
                able = [c for c in self.system.cores if c.vlen and c.id not in barred]
                owners = {self.place(c, rule["lists"]) for c in able}
                # A list with one core that nobody helps stays whole.
                seen[index, against] = len(able) > (1 if rule["help"] != "none" else len(owners))
            if cut.parts or seen[index, against]:
                found[work] = cut
        return found

    def may_do(self, core, kind):
        """Whether a core may run scores (8) or shares (9), which conditions never cover."""
        return all(
            core.id not in x.cores or x.conditions or kind in x.kinds for x in self.limits
        )

    def explain(self, given):
        """Notes the rules that can all be left out together without a change."""
        tasks = self.tasks
        meaning = self.meaning(tasks)

        rest = copy.deepcopy(self.policy)  # without the rules found so far

        def is_useless(change):
            nonlocal rest
            policy = copy.deepcopy(rest)
            change(policy)
            try:
                plan = Plan(policy, self.system, self.model, given, False, False)
            except PolicyError:
                return False
            if plan.meaning(tasks) != meaning:
                return False
            rest = policy
            return True

        for part in ("filter", "prefer"):
            found = []
            for i, rule in reversed(list(enumerate(self.policy.get(part) or []))):
                group = rule.get("cores", rule.get("only_on")) if isinstance(rule, dict) else None
                if group and not self.groups[group]:
                    continue  # the group has a note already
                if rule == "near_weights" and any("near_weights" in n for n in self.notes):
                    continue
                if is_useless(lambda policy: policy[part].pop(i)):
                    found.insert(0, f"{part}, rule {i + 1} makes no difference here")
            for text in found:
                self.note(text)
        for name, c in self.classes.items():
            if c.get("cut") and is_useless(lambda policy: policy["classes"][name].pop("cut")):
                self.note(f"classes.{name}.cut makes no difference here")
        cut = self.policy.get("cut")
        if cut and self.read_cut(cut, "cut") != self.read_cut(DEFAULT_CUT, "cut"):
            if is_useless(lambda policy: policy.pop("cut")):
                self.note("cut makes no difference here")
        takes = [("take", lambda policy: policy["take"])] if self.policy.get("take") else []
        takes += [
            (f"classes.{name}.take", lambda policy, name=name: policy["classes"][name]["take"])
            for name, c in self.classes.items() if c.get("take")
        ]  # fmt: skip
        for where, find in takes:
            for field, value in find(self.policy).items():
                if value == DEFAULT_TAKE.get(field) and where == "take":
                    continue
                if field == "from_back" and not self.groups[value]:
                    continue
                if field == "lists" and not any(self.is_divided(r) for r in self.rules.values()):
                    continue
                if is_useless(lambda policy: find(policy).pop(field)):
                    self.note(f"{where}.{field} makes no difference here")

    # Groups

    def find_groups(self, given):
        groups = names_of(self.policy.get("groups"), "groups")
        found = {name: self.find_group(name, g) for name, g in groups.items()}
        for name, text in given.items():
            choose(name, [n for n, g in groups.items() if "speed" not in g], "--group")
            found[name] = self.named_cores(text)
            self.note(f"group {name} was named in the command: {self.names(found[name])}")
        for name, cores in found.items():
            if not cores:
                self.note(f"group {name} has no cores here, so its rules have no effect")
        return found

    def find_group(self, name, g):
        where = f"groups.{name}"
        speed = isinstance(g, dict) and "speed" in g
        check_words(g, ["speed"] if speed else ["pick", "of", "at_most"], where)
        cores = self.system.cores
        if "speed" in g:
            match = re.fullmatch(r"(<|<=|>|>=)\s*([\d./]+)", str(g["speed"]).strip())
            if not match:
                raise PolicyError(f"{where}: speed must be like '>= 1.5'")
            self.system.need_speeds(where)
            slowest = min(c.speed for c in cores)
            value = number(match[2], where)
            found = {c.id for c in cores if TEST[match[1]](Fraction(c.speed, slowest), value)}
            return set() if len(found) == len(cores) else found  # all the same: no difference
        level = choose(g.get("of", "system"), ["system", "cluster", "memory"], f"{where}.of")
        needs = self.needs_of(name)
        at_most = number(g.get("at_most", 1), f"{where}.at_most")
        found = set()
        for place in sorted({self.place(c, level) for c in cores}):
            here = [c for c in cores if self.place(c, level) == place]
            # Slowest first. Cores without a vector unit can't run matrices.
            able = sorted((c for c in here if c.vlen or not needs & set(MATRICES)),
                          key=lambda c: (c.vlen, c.id))  # fmt: skip
            chosen = self.pick(g.get("pick"), able, len(here), where)
            if len(chosen) <= len(here) * at_most:
                found |= {c.id for c in chosen}
        return found

    @staticmethod
    def pick(what, cores, count, where):
        what = str(what)
        if what in ("1", "1 core"):
            return cores[:1]
        if what == "1 cluster":
            return [c for c in cores if c.cluster == cores[0].cluster] if cores else []
        if re.fullmatch(r"\d+", what):
            raise PolicyError(
                f"{where}: pick can't be a number of cores, because systems differ. Use 1, "
                "'1 cluster' or a part such as 1/2"
            )
        part = number(what, f"{where}.pick")
        if not 0 < part <= 1:
            raise PolicyError(f"{where}: pick must be at most 1")
        return cores[: int(count * part)]

    def needs_of(self, group):
        """The kinds of work that a filter leaves to a group."""
        found = set()
        for f in self.filters("cores", check_groups=False):
            if f["cores"] == group:
                found |= self.only_kinds(f)
        return found

    def named_cores(self, text):
        found = set()
        for name in text.split(","):
            cores = [c.id for c in self.system.cores if name in (c.name, c.name.split(".")[0])]
            if not cores:
                raise PolicyError(f"--group: this system has no core or processor '{name}'")
            found |= set(cores)
        return found

    def place(self, core, level):
        return {"system": 0, "memory": core.memory, "cluster": core.cluster, "core": core.id}[level]

    def names(self, ids):
        return ", ".join(c.name for c in self.system.cores if c.id in ids) or "none"

    # Conditions. Each rule becomes a list of alternatives, and all conditions of one must hold.

    def parse(self, text, where):
        alternatives = [[]]
        for term in str(text).split(" and "):
            match = re.fullmatch(r"\s*(\w+)\s*(<=|>=|==|!=|<|>)\s*([\w./]+)\s*", term)
            if not match:
                raise PolicyError(f"{where}: can't read '{term.strip()}'. Use 'load >= 2', and 'and'")
            fact, compare, value = match.groups()
            choose(fact, FACTS, where)
            options = self.term(fact, compare, value, where)
            alternatives = [a + o for a in alternatives for o in options]
        return [a for a in map(self.simplify, alternatives) if a is not None]

    def term(self, fact, compare, value, where):
        everything = frozenset(range(len(MATRICES)))
        if fact in ("part", "kind"):
            if compare not in ("==", "!="):
                raise PolicyError(f"{where}: {fact} can only be compared with == and !=")
            if fact == "part":
                choose(value, [*PARTS, *FUTURE_PARTS], where)
                kinds = PARTS.get(value, [])
            else:
                choose(value, [k for k, v in KINDS.items() if set(v) <= set(MATRICES)], where)
                kinds = KINDS[value]
            if not kinds:
                self.note(f"the runtime has no work of {fact} {value} yet")
            found = frozenset(MATRICES.index(k) for k in kinds)
            return [[Condition("kind", "in", found if compare == "==" else everything - found)]]
        if fact == "limited_by":
            return self.limited_by(compare, value, where)
        amount = number(value, where)
        if (amount * (100 if fact == "load" else 1)).denominator != 1:
            raise PolicyError(f"{where}: '{fact} {compare} {value}' is too fine")
        if not 0 <= amount < 1 << 24:
            raise PolicyError(f"{where}: {value} is too large or negative")
        count = {"layer": "layers", "expert": "experts"}.get(fact)
        if count and self.model:
            count = getattr(self.model, count)
            tested = "==" if compare == "!=" else compare
            if not any(TEST[tested](x, amount) for x in range(count)):
                raise PolicyError(f"{where}: this model has only {count} {fact}s")
        return [[Condition(fact, compare, amount)]]

    def limited_by(self, compare, value, where):
        """Memory is the limit up to a number of tokens, which differs for experts."""
        choose(value, ["memory", "compute"], where)
        if compare not in ("==", "!="):
            raise PolicyError(f"{where}: limited_by can only be compared with == and !=")
        if not self.model:
            raise PolicyError(f"{where}: limited_by needs the model. Add --model")
        self.system.need_speeds(where)
        # A weight is one byte. Each token needs one multiply-add with it.
        most = sum(c.speed for c in self.system.cores) / 100 / self.system.bytes_per_cycle()
        matrices = max(0, math.ceil(most) - 1)
        part, experts = self.model.chosen / self.model.experts, 0
        while experts < 1 << 20 and (experts + 1) * part / (1 - (1 - part) ** (experts + 1)) < most:
            experts += 1
        self.note(
            f"memory is taken as the limit for up to {experts} tokens at once in the experts, "
            f"and {matrices} in other matrices"
        )
        test = "<=" if (value == "memory") == (compare == "==") else ">"
        return [
            [Condition("kind", "in", frozenset(range(3))), Condition("batch_tokens", test, Fraction(experts))],
            [Condition("kind", "in", frozenset(range(3, 8))), Condition("batch_tokens", test, Fraction(matrices))],
        ]

    @staticmethod
    def simplify(conditions):
        """Joins the conditions on the kind. None if they can't all hold."""
        kinds = frozenset(range(len(MATRICES)))
        for c in conditions:
            kinds = kinds & c.value if c.fact == "kind" else kinds
        others = tuple(c for c in conditions if c.fact != "kind")
        if not kinds:
            return None
        return others if len(kinds) == len(MATRICES) else (Condition("kind", "in", kinds), *others)

    # The five parts

    def find_cuts(self):
        """The cut of each class: its own, or that of the policy."""
        default = self.policy.get("cut")
        default = self.read_cut(DEFAULT_CUT if default is None else default, "cut")
        found = {}
        for name, c in self.classes.items():
            check_words(c, ["when", "cut", "take"], f"classes.{name}")
            where = f"classes.{name}.cut"
            found[name] = default if c.get("cut") is None else self.read_cut(c["cut"], where)
        return found

    @staticmethod
    def read_cut(rule, where):
        if rule == "none":
            return NO_CUT
        check_words(rule, ["until", "parts", "by"], where)
        by = choose(rule.get("by", "depth"), ["depth", "tokens"], f"{where}.by")
        if ("until" in rule) == ("parts" in rule):
            raise PolicyError(f"{where}: use one of until and parts")
        if "parts" in rule:
            parts = rule["parts"]
            if not isinstance(parts, int) or not 1 <= parts <= MAX_PARTS:
                raise PolicyError(f"{where}: parts must be a number from 1 to {MAX_PARTS}")
            return Cut(int(parts), 0, by == "tokens")
        match = re.fullmatch(r"\s*share_left\s*<=\s*([\d./]+)\s*", str(rule["until"]))
        if not match:
            raise PolicyError(f"{where}: until must be like 'share_left <= 1/2'")
        share = number(match[1], where)
        if not 0 < share <= 100 or (share * 100).denominator != 1:
            raise PolicyError(f"{where}: until needs hundredths above 0 and up to 100, such as 0.33")
        return Cut(0, share, by == "tokens")

    def take_rule(self, name):
        rule = dict(DEFAULT_TAKE)
        for where, more in (
            ("take", self.policy.get("take") or {}),
            (f"classes.{name}.take", self.classes[name].get("take") or {}),
        ):
            rule.update(check_words(more, [*DEFAULT_TAKE, "from_back"], where))
        choose(rule["order"], ORDERS, "take.order")
        choose(rule["lists"], LEVELS, "take.lists")
        choose(rule["divide"], ["work", "equal", "experts"], "take.divide")
        choose(rule["help"], ["nearest_first", "none"], "take.help")
        if "from_back" in rule:
            choose(rule["from_back"], self.groups, "take.from_back")
        if rule["lists"] != "system" and not self.is_divided(rule):
            self.note(f"one {rule['lists']} here, so lists are not divided")
        return rule

    def find_limits(self):
        """What the filters leave to cores. A limit with conditions is only for some work."""
        limits = []
        for f in self.filters("cores"):
            cores, kinds = self.groups[f["cores"]], self.only_kinds(f)
            allowed = frozenset([*MATRICES, "HEADS", "SHARES"].index(k) for k in kinds)
            if "when" not in f:
                limits.append(Limit(cores, allowed, ()))
                continue
            alternatives = self.parse(f["when"], "filter.when")
            if cores and not {"HEADS", "SHARES"} <= kinds:
                self.note(
                    f"group {f['cores']} still does its share of routing and adding results, "
                    "because a filter with 'when' only covers matrices"
                )
            limits += [Limit(cores, allowed, tuple(a)) for a in alternatives]
        return [x for x in limits if x.cores]

    def filters(self, which, check_groups=True):
        rules = self.policy.get("filter") or []
        if not isinstance(rules, list):
            raise PolicyError("filter: must be a list")
        for f in rules:
            by_cores = isinstance(f, dict) and "cores" in f
            check_words(f, ["cores", "only", "when"] if by_cores else ["work", "only_on"], "filter")
            if by_cores:
                if not isinstance(f.get("only"), list):
                    raise PolicyError("filter: 'only' must be a list of kinds of work")
                if check_groups:
                    choose(f["cores"], self.groups, "filter.cores")
            elif check_groups:
                choose(f.get("work"), self.classes, "filter.work")
                choose(f.get("only_on"), self.groups, "filter.only_on")
            if which in f:
                yield f

    def only_kinds(self, f):
        for word in f["only"]:
            choose(word, KINDS, "filter.only")
            if not KINDS[word]:
                self.note(f"the runtime has no {word} yet")
        return {k for word in f["only"] for k in KINDS[word]}

    def find_lists(self):
        everyone = {c.id for c in self.system.cores}
        lists, names, is_full = [], list(self.classes), False
        for name in names:
            when = self.classes[name].get("when")
            if (when is None) != (name == names[-1]):
                raise PolicyError(
                    "classes: the last class must take all other work, so it has no 'when'"
                    if when is not None
                    else f"classes: nothing is left for the classes after '{name}'"
                )
            barred = set()
            for f in self.filters("work"):
                if f["work"] == name and self.groups[f["only_on"]]:
                    barred |= everyone - self.groups[f["only_on"]]
            for a in [()] if when is None else self.parse(when, f"classes.{name}"):
                if not is_full:
                    lists.append(Table(name, a, barred))
                is_full |= not a  # it takes everything
        return lists

    # Which work is possible

    def samples(self):
        """A task for every combination of facts that the conditions can tell apart. No possible one
        is missing, but a few that no real batch can have may be included."""
        conditions = {c for x in [*self.lists, *self.limits] for c in x.conditions}
        if any(cut.by_tokens for cut in self.cuts.values()):
            conditions.add(Condition("tokens", ">", TOKENS_AT_ONCE))  # others can't be cut

        def around(fact, *more):
            step = Fraction(1, 200) if fact == "load" else 1
            values = {c.value + d for c in conditions if c.fact == fact for d in (-step, 0, step)}
            return sorted({*values, *more})

        def distinct(tasks):
            """The first of the tasks that the conditions can't tell apart."""
            found = {}
            for task in tasks:
                tests = [c for c in conditions if c.fact in task]
                found.setdefault(tuple(self.holds([c], task) for c in tests), task)
            return list(found.values())

        model = self.model
        most = 1 << 24
        batches = [b for b in around("batch_tokens", *around("tokens", 1, most)) if 1 <= b <= most]
        amounts = []  # of an expert
        for batch in batches:
            highest = self.highest_load(batch)
            for tokens in sorted({*(t for t in around("tokens", 1) if 1 <= t < batch), batch}):
                # All experts in use have at least one token. So an expert has the average if it
                # has one of one, and less than `tokens` times the average if it has more.
                low, high = Fraction(tokens, batch), min(Fraction(tokens), highest)
                for load in around("load", low, 1, high, high - Fraction(1, 200)):
                    if low <= load <= high and (load < tokens or tokens == 1):
                        amounts.append({"tokens": tokens, "batch_tokens": batch, "load": load})
        layers = [x for x in around("layer", 0) if x >= 0 and (not model or x < model.layers)]
        layers = distinct({"layer": x} for x in layers)
        experts = [x for x in around("expert", 0) if x >= 0 and (not model or x < model.experts)]
        experts = distinct({"expert": x} for x in experts)
        none = [{"expert": None}]
        whole = distinct({"tokens": b, "batch_tokens": b, "load": 1} for b in batches)
        amounts = distinct(amounts)
        for kind, name in enumerate(MATRICES):
            if name == "OUTPUT":
                last = [model.layers] if model else [x for x in around("layer", 1) if x > 0]
                one = [{"tokens": 1, "batch_tokens": 1, "load": 1}]
                facts = itertools.product(one, distinct({"layer": x} for x in last), none)
            elif name in KINDS["attention"]:
                facts = itertools.product(whole, layers, none)
            else:
                facts = itertools.product(amounts, layers, experts)
            for a, b, c in facts:
                yield {"kind": kind, **a, **b, **c}

    def highest_load(self, batch):
        """No expert can have more times the average than this. The best case is a busy expert,
        with all its other tokens spread over as many experts as possible."""
        if not self.model:
            return Fraction(batch)
        total = batch * self.model.chosen
        tokens = min(batch, (total + 1) // 2)
        return min(Fraction(self.model.experts, self.model.chosen),
                   Fraction(tokens * (total - tokens + 1), total))  # fmt: skip

    @staticmethod
    def holds(conditions, task):
        return all(
            task[c.fact] is not None and TEST[c.compare](task[c.fact], c.value) for c in conditions
        )

    def check_work(self):
        for kind, text in ((8, "scores"), (9, "shares")):
            if not any(self.may_do(c, kind) for c in self.system.cores):
                raise PolicyError(f"no core may run {text}")
        kinds_of_cores = {
            (tuple(c.id in t.barred for t in self.lists), tuple(c.id in x.cores for x in self.limits))
            for c in self.system.cores if c.vlen
        }  # fmt: skip
        used, tasks = set(), []
        for task in self.samples():
            index = next(i for i, t in enumerate(self.lists) if self.holds(t.conditions, task))
            used.add(self.lists[index].work)
            tasks.append((index, task))
            against = [
                task["kind"] not in x.kinds and self.holds(x.conditions, task) for x in self.limits
            ]
            if not any(
                not barred[index] and not any(a and b for a, b in zip(limited, against))
                for barred, limited in kinds_of_cores
            ):
                raise PolicyError(
                    f"no core may run {MATRICES[task['kind']].lower()} tasks of class "
                    f"{self.lists[index].work}, for example with {task['batch_tokens']} tokens at once"
                )
        for name in self.classes:
            if name not in used:
                self.note(f"class {name} gets no work here")
        return tasks

    def find_wishes(self):
        wishes = self.policy.get("prefer") or []
        if not isinstance(wishes, list):
            raise PolicyError("prefer: must be a list, with the most important wish first")
        for w in wishes:
            if isinstance(w, str):
                choose(w, ["near_weights"], "prefer")
                if len(self.system.memories) == 1:
                    self.note("near_weights has no effect, because there is one memory")
                elif any(r["lists"] == "memory" for r in self.rules.values()):
                    self.note(
                        "near_weights: cores start with the lists of their own memory, but all "
                        "weights are in one memory until the loader can divide them"
                    )
            else:
                check_words(w, ["work", "cores"], "prefer")
                choose(w.get("work"), self.classes, "prefer.work")
                choose(w.get("cores"), self.groups, "prefer.cores")
        return wishes

    def number_parts(self):
        """For each level, the part number of each core."""
        found = {}
        for level in LEVELS:
            places = sorted({self.place(c, level) for c in self.system.cores})
            found[level] = [places.index(self.place(c, level)) for c in self.system.cores]
        return found

    def takes_of(self, core):
        """(list, part, help, from_back) in the order of the wishes."""
        entries = []
        for index, t in enumerate(self.lists):
            if core.id in t.barred or not core.vlen:
                continue
            rule = self.rules[t.work]
            part = self.parts[rule["lists"]][core.id]
            back = core.id in self.groups.get(rule.get("from_back"), ())
            divided = len(set(self.parts[rule["lists"]])) > 1
            for far in (False, True) if divided and rule["help"] != "none" else (False,):
                key = []
                for w in self.wishes:
                    if w == "near_weights":
                        key.append(far and len(self.system.memories) > 1)
                    elif self.groups[w["cores"]]:
                        key.append((core.id in self.groups[w["cores"]]) != (t.work == w["work"]))
                entries.append(((*key, far, index), (index, part, far, back)))
        if any(core.id in x.cores and not x.conditions and not x.kinds - {8, 9} for x in self.limits):
            return ()
        return join_takes(take for _, take in sorted(entries))

    # Output

    def write_c(self, name=None):
        name = name or self.name
        out = [
            f"/* Policy {self.name}, for {len(self.system.cores)} cores. Made by tools/policy.py. */",
            '#include "moev/schedule.h"',
            "",
        ]
        lists = []
        for i, t in enumerate(self.lists):
            rule, fields = self.rules[t.work], []
            if t.conditions:
                out += self.write_conditions(f"{name}_when{i}", t.conditions)
                fields += [f".when = {name}_when{i}", f".num_conditions = {len(t.conditions)}"]
            fields += [f".order = MOEV_ORDER_{ORDERS[rule['order']]}",
                       f".divide = MOEV_DIVIDE_{'EXPERTS' if rule['divide'] == 'experts' else 'WORK'}"]  # fmt: skip
            cut = self.cuts[t.work]
            if cut.parts:
                fields.append(f".slices = {cut.parts}")
            elif cut.share:
                fields.append(f".share_left = {cut.share * 100}")
            if cut.by_tokens:
                fields.append(".by_tokens = true")
            lists.append(f"    {{{', '.join(fields)}}}, /* {t.work} */")
        out += [f"static const moev_list {name}_lists[] = {{", *lists, "};"]

        tables = {}
        for takes in self.takes:
            if takes and takes not in tables:
                tables[takes] = f"{name}_takes{len(tables)}"
                out.append(f"static const moev_take {tables[takes]}[] = {{")
                out += [
                    f"    {{.list = {i}, .part = {part}, .help = {str(far).lower()}, "
                    f".from_back = {str(back).lower()}}},"
                    for i, part, far, back in takes
                ]
                out.append("};")

        limits, only = [], []
        for i, x in enumerate(self.limits):
            fields = []
            if x.conditions:
                out += self.write_conditions(f"{name}_limit{i}", x.conditions)
                fields = [f".when = {name}_limit{i}", f".num_conditions = {len(x.conditions)}"]
            # 0 would allow everything. Conditions never cover the heads, so they can stand for
            # nothing there. Elsewhere, two limits that exclude each other do.
            masks = [self.mask(x.kinds)] if x.kinds else ["1u << MOEV_KIND_HEADS"]
            if not x.kinds and not x.conditions:
                masks.append("1u << MOEV_KIND_SHARES")
            for mask in masks:
                only.append(x.cores)
                limits.append(f"    {{{', '.join([f'.kinds = {mask}', *fields])}}},")
        if len(only) > 64:
            raise PolicyError("filter: too many limits")
        if only:
            out += [f"static const moev_only {name}_only[] = {{", *limits, "};"]

        out.append(f"static const moev_hart_rules {name}_cores[] = {{")
        for core, takes in zip(self.system.cores, self.takes):
            fields = [f".takes = {tables[takes]}, .num_takes = {len(takes)}"] if takes else []
            limited = sum(1 << i for i, cores in enumerate(only) if core.id in cores)
            if limited:
                fields.append(f".only = {limited:#x}")
            fields += [f".speed = {1 if self.ignore_speed else core.speed or 1}", f".start_apart = {START_APART}"]
            if core.scratchpad:
                fields.append(".blocks_ahead = 1")
            out.append(f"    {{{', '.join(fields)}}}, /* {core.name} */")
        out += [
            "};",
            f"static const moev_rules {name}_rules = {{",
            f"    .lists = {name}_lists,",
            f"    .num_lists = {len(self.lists)},",
            *([f"    .only = {name}_only,", f"    .num_only = {len(only)},"] if only else []),
            f"    .harts = {name}_cores,",
            f"    .num_harts = {len(self.system.cores)},",
            "};",
            f"extern const moev_schedule {name};",
            f"const moev_schedule {name} = {{.rules = &{name}_rules}};",
            "",
        ]
        return "\n".join(out)

    def write_conditions(self, name, conditions):
        out = [f"static const moev_condition {name}[] = {{"]
        for c in conditions:
            value = self.mask(c.value) if c.fact == "kind" else c.value * (100 if c.fact == "load" else 1)
            out.append(f"    {{MOEV_FACT_{c.fact.upper()}, MOEV_{COMPARE[c.compare]}, {value}}},")
        return [*out, "};"]

    @staticmethod
    def mask(kinds):
        names = [*MATRICES, "HEADS", "SHARES"]
        return " | ".join(f"1u << MOEV_KIND_{names[k]}" for k in sorted(kinds))

    @staticmethod
    def show(conditions):
        names = [k.lower() for k in MATRICES]
        return " and ".join(
            f"kind is {' or '.join(names[k] for k in sorted(c.value))}" if c.fact == "kind"
            else f"{c.fact} {c.compare} {float(c.value):g}"
            for c in conditions
        )  # fmt: skip

    @staticmethod
    def show_cut(cut):
        if cut == NO_CUT:
            return "not cut"
        by = " by tokens" if cut.by_tokens else ""
        if cut.parts:
            return f"cut in {cut.parts}{by}"
        return f"cut{by} until share_left <= {float(cut.share):g}"

    def report(self):
        out = [f"{self.name} on {len(self.system.cores)} cores"]
        out += [f"  group {name}: {self.names(cores)}" for name, cores in self.groups.items()]
        real = self.real_cuts(self.tasks)
        cuts = [(t.work, self.show_cut(real[t.work])) for t in self.lists]
        if len({cut for _, cut in cuts}) == 1:
            out.append(f"  tasks are {cuts[0][1]}")
        else:
            out += [f"  {work}: tasks are {cut}" for work, cut in dict(cuts).items()]
        groups = {}
        words = [*(k.lower() for k in MATRICES), "scores", "shares"]
        for core in self.system.cores:
            steps = []
            for i, _, far, back in self.takes[core.id]:
                rule = self.rules[self.lists[i].work]
                own = f" of its {rule['lists']}" if self.is_divided(rule) else ""
                steps.append(f"{self.lists[i].work}{own}{' and then others' if far else ''}"
                             f"{' from the back' if back else ''}")  # fmt: skip
            text = ", then ".join(steps) or "no matrices"
            limits = [x for x in self.limits if core.id in x.cores]
            always = [x.kinds for x in limits if not x.conditions]
            if always:
                kinds = frozenset.intersection(*always)
                text += f". Only {', '.join(words[k] for k in sorted(kinds)) or 'nothing'}"
            for x in limits:
                if x.conditions:
                    shown = ", ".join(words[k] for k in sorted(x.kinds) if k < 8)
                    shown = f"Only {shown}" if shown else "No matrices"
                    text += f". {shown} when {self.show(x.conditions)}"
            groups.setdefault(text, []).append(core.name)
        for text, cores in groups.items():
            shown = ", ".join(cores if len(cores) <= 8 else [*cores[:3], "...", cores[-1]])
            out.append(f"  {shown}: {text}")
        out += [f"  note: {n}" for n in self.notes]
        return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policy")
    parser.add_argument("--system", required=True, help="a file from systems/")
    parser.add_argument("--model", help="a weights file, to check layers and experts")
    parser.add_argument("--group", action="append", default=[], metavar="NAME=CORES",
                        help="the cores of a group that picks some, such as helper=p0.c3,p1")  # fmt: skip
    parser.add_argument("-o", "--output", help="the C file. Without it, only the report is made")
    parser.add_argument("--report", help="a file for the report. Without it, it is printed")
    args = parser.parse_args(argv)
    try:
        given = dict(g.split("=", 1) if "=" in g else (g, "") for g in args.group)
        plan = Plan(read_policy(args.policy), System(read_yaml(args.system)),
                    read_model(args.model) if args.model else None, given)  # fmt: skip
        if args.output:
            Path(args.output).write_text(plan.write_c())
        if args.report:
            Path(args.report).write_text(plan.report())
        else:
            print(plan.report(), end="")
    except (PolicyError, OSError) as e:
        print(f"{args.policy}: {e}" if str(args.policy) not in str(e) else e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
