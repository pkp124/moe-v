#!/usr/bin/env python3
"""Turns a schedule policy into the C tables of moev/schedule.h, for one system.

    python3 tools/policy.py policies/balanced.yaml --system systems/2n2w.yaml -o balanced.c

A policy says what should happen in words that every system has (docs/policies.md). This tool
works out what that means for the cores and memories of a system file, and reports it.
"""

import argparse
import difflib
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
START_APART = 10368  # bytes, as in the built-in schedule (ADR 0019)

MATRICES = ["GATE", "UP", "DOWN", "Q", "K", "V", "O", "OUTPUT"]  # in the order of moev_kind
KINDS = {
    "gate": ["GATE"], "up": ["UP"], "gate_up": ["GATE", "UP"], "down": ["DOWN"],
    "experts": ["GATE", "UP", "DOWN"], "attention": ["Q", "K", "V", "O"], "output": ["OUTPUT"],
    "scores": ["HEADS"], "shares": ["SHARES"], "mixer": [],
}  # fmt: skip
PARTS = {"expert": (0, 2), "attention": (3, 6), "output": (7, 7)}  # ranges of MATRICES
FUTURE_PARTS = ["shared", "dense", "mixer"]  # the runtime has no such work yet
LEVELS = ["system", "memory", "cluster", "core"]
ORDERS = {"mixed": "MIXED", "largest_first": "LARGEST_FIRST", "as_listed": "AS_LISTED"}
COMPARE = {"<": "LESS", "<=": "AT_MOST", "==": "EQUAL", ">=": "AT_LEAST", ">": "MORE"}
TEST = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b,
    ">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "!=": lambda a, b: a != b,
}  # fmt: skip

Core = namedtuple("Core", "id name vlen cluster memory scratchpad speed")
Condition = namedtuple("Condition", "fact compare value")
Model = namedtuple("Model", "layers experts chosen")
Table = namedtuple("Table", "work conditions barred")  # one moev_list. barred: ids of cores


class PolicyError(Exception):
    pass


def check_words(mapping, allowed, where):
    if not isinstance(mapping, dict):
        raise PolicyError(f"{where}: must be a mapping")
    for word in mapping:
        choose(word, allowed, where)
    return mapping


def choose(word, allowed, where):
    if word not in allowed:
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
    except (OSError, yaml.YAMLError) as e:
        raise PolicyError(f"{path}: {e}") from None
    if not isinstance(data, dict):
        raise PolicyError(f"{path}: must be a mapping")
    return data


class System:
    """Cores of a system file (ADR 0008 and 0012), with the level that each one belongs to."""

    def __init__(self, raw):
        self.cores, self.memories = [], {}
        memory = raw["memory"]
        classes = sorted(raw["cores"].items(), key=lambda item: item[1]["id"])
        clusters, homes = {}, {}
        for name, entry in classes:
            first = len(self.cores)
            mine = {k: m for k, m in memory.items() if self.has(m, name)}
            caches = {k: m for k, m in mine.items() if m["kind"] == "cache"}
            level = next((k for k in caches if k not in {m["next"] for m in caches.values()}), None)
            shared = None  # the closest level that cores share
            while level in caches:
                if shared is None and caches[level]["per"] != "core":
                    shared = level
                level = caches[level]["next"]
            pads = [k for k, m in mine.items() if m["kind"] == "scratchpad"]
            shared_pads = [k for k in pads if mine[k]["per"] != "core"]
            shared = shared_pads[0] if shared_pads else shared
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
        clock = raw.get("simulation", {}).get("gem5", {}).get("clock", "1GHz")
        value, unit = re.fullmatch(r"([\d.]+)([GM])Hz", clock).groups()
        self.clock = float(value) * {"G": 1e9, "M": 1e6}[unit]

    @staticmethod
    def has(level, name):
        if "cores" in level:
            return name in level["cores"]
        return not isinstance(level.get("size"), dict) or name in level["size"]

    def need_speeds(self, why):
        for core in self.cores:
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
        chosen = check_words(data.get("with", {}), data.get("with", {}), path)
        name = data.get("name")
        path = Path(path).parent / f"{data['use']}.yaml"
        data = read_yaml(path)
    check_words(data, ["schema", "name", "parameters", *SECTIONS], path)
    if data.get("schema") != 1:
        raise PolicyError(f"{path}: schema must be 1")
    data["name"] = name or data.get("name")
    parameters = data.pop("parameters", {})
    check_words(chosen, list(parameters), f"{path}: with")
    for name in parameters:
        if name in WORDS:
            raise PolicyError(f"{path}: a parameter can't be called '{name}'")
    return put_parameters(data, {**parameters, **chosen})


SECTIONS = ["cut", "groups", "classes", "filter", "prefer", "take"]
FACTS = ["part", "kind", "load", "tokens", "batch_tokens", "expert", "layer", "limited_by"]
WORDS = {*SECTIONS, *FACTS, *KINDS, *PARTS, *FUTURE_PARTS, *LEVELS, *ORDERS, "share_left", "and"}


# ---- From words to tables ---------------------------------------------------------------------


class Plan:
    def __init__(self, policy, system, model=None, given=None):
        self.policy, self.system, self.model = policy, system, model
        self.notes = []
        self.name = str(policy.get("name", ""))
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise PolicyError("name: use small letters, digits and _, and start with a letter")
        self.classes = check_words(policy.get("classes") or {"all": {}},
                                   policy.get("classes") or {"all": {}}, "classes")  # fmt: skip
        self.classes = {k: v or {} for k, v in self.classes.items()}
        self.groups = self.find_groups(given or {})
        self.check_cuts()
        self.rules = {name: self.take_rule(name) for name in self.classes}
        ways = {rule["divide"] for rule in self.rules.values()}
        if {"work", "equal"} <= ways:
            raise PolicyError("take.divide: one policy can't use both work and equal")
        self.ignore_speed = "equal" in ways
        self.limits = self.find_limits()
        self.lists = self.find_lists()
        self.check_work()
        self.wishes = self.find_wishes()
        self.parts = self.number_parts()
        self.takes = [self.takes_of(core) for core in system.cores]

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    # Groups

    def find_groups(self, given):
        groups = check_words(self.policy.get("groups", {}), self.policy.get("groups", {}), "groups")
        found = {name: self.find_group(name, g) for name, g in groups.items()}
        for name, text in given.items():
            choose(name, [n for n, g in groups.items() if "pick" in g], "--group")
            found[name] = self.named_cores(text)
            self.note(f"group {name} was named in the command: {self.names(found[name])}")
        for name, cores in found.items():
            if not cores:
                self.note(f"group {name} has no cores here, so its rules have no effect")
        return found

    def find_group(self, name, g):
        where = f"groups.{name}"
        check_words(g, ["speed"] if "speed" in g else ["pick", "of", "at_most"], where)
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
        for f in self.policy.get("filter", []):
            if isinstance(f, dict) and f.get("cores") == group:
                found |= {k for word in f.get("only") or [] for k in KINDS.get(word, [])}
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
        return [a for a in alternatives if self.kinds_of(a)]

    def term(self, fact, compare, value, where):
        if fact in ("part", "kind"):
            if compare not in ("==", "!="):
                raise PolicyError(f"{where}: {fact} can only be compared with == and !=")
            if fact == "part":
                choose(value, [*PARTS, *FUTURE_PARTS], where)
                low, high = PARTS.get(value, (1, 0))
            else:
                choose(value, [k for k, v in KINDS.items() if set(v) <= set(MATRICES)], where)
                places = [MATRICES.index(k) for k in KINDS[value]]
                low, high = (min(places), max(places)) if places else (1, 0)
            if low > high:
                self.note(f"the runtime has no work of {fact} {value} yet")
                return [] if compare == "==" else [[]]
            if compare == "==":
                return [self.kind_range(low, high)]
            last = len(MATRICES) - 1
            return [self.kind_range(a, b) for a, b in ((0, low - 1), (high + 1, last)) if a <= b]
        if fact == "limited_by":
            return self.limited_by(compare, value, where)
        amount = number(value, where)
        if compare == "!=":
            return [[Condition(fact, "<", amount)], [Condition(fact, ">", amount)]]
        count = {"layer": "layers", "expert": "experts"}.get(fact)
        if count and self.model:
            count = getattr(self.model, count)
            if not any(TEST[compare](x, amount) for x in range(count)):
                raise PolicyError(f"{where}: this model has only {count} {fact}s")
        return [[Condition(fact, compare, amount)]]

    @staticmethod
    def kind_range(low, high):
        if low == high:
            return [Condition("kind", "==", low)]
        found = [Condition("kind", ">=", low)] if low else []
        return found + ([Condition("kind", "<=", high)] if high < len(MATRICES) - 1 else [])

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
            [*self.kind_range(0, 2), Condition("batch_tokens", test, Fraction(experts))],
            [*self.kind_range(3, 7), Condition("batch_tokens", test, Fraction(matrices))],
        ]

    @staticmethod
    def kinds_of(conditions):
        """The matrices for which the conditions can hold."""
        kinds = [c for c in conditions if c.fact == "kind"]
        return [k for i, k in enumerate(MATRICES) if all(TEST[c.compare](i, c.value) for c in kinds)]

    # The five parts

    def check_cuts(self):
        rules = [("cut", self.policy.get("cut", {"until": "share_left <= 1/2"}))]
        for name, c in self.classes.items():
            check_words(c, ["when", "cut", "take"], f"classes.{name}")
            if "cut" in c:
                rules.append((f"classes.{name}.cut", c["cut"]))
        for where, rule in rules:
            if rule == "none":
                continue
            check_words(rule, ["until", "parts"], where)
            if set(rule) == {"until"}:
                match = re.fullmatch(r"\s*share_left\s*<=\s*([\d./]+)\s*", str(rule["until"]))
                if not match or number(match[1], where) <= 0:
                    raise PolicyError(f"{where}: until must be like 'share_left <= 1/2'")
            elif set(rule) != {"parts"} or not isinstance(rule["parts"], int) or rule["parts"] < 1:
                raise PolicyError(f"{where}: use one of until and parts, and parts is a number")
            self.note(f"{where} is not used yet, because the runtime can't cut tasks")

    def take_rule(self, name):
        rule = {"order": "mixed", "lists": "system", "divide": "work", "help": "nearest_first"}
        for where, more in (
            ("take", self.policy.get("take", {})),
            (f"classes.{name}.take", self.classes[name].get("take", {})),
        ):
            rule.update(check_words(more, [*rule, "from_back"], where))
        choose(rule["order"], ORDERS, "take.order")
        choose(rule["lists"], LEVELS, "take.lists")
        choose(rule["divide"], ["work", "equal", "experts"], "take.divide")
        choose(rule["help"], ["nearest_first", "none"], "take.help")
        if "from_back" in rule:
            choose(rule["from_back"], self.groups, "take.from_back")
        if len({self.place(c, rule["lists"]) for c in self.system.cores}) == 1:
            if rule["lists"] != "system":
                self.note(f"one {rule['lists']} here, so lists are not divided")
        elif rule["divide"] == "work":
            self.system.need_speeds("take.divide: work")
        return rule

    def find_limits(self):
        """What each core may run, from the filters without a condition. None: everything."""
        limits = {}
        for f in self.filters("cores"):
            if "when" not in f:
                kinds = self.only_kinds(f)
                for core in self.groups[f["cores"]]:
                    limits[core] = limits.get(core, kinds) & kinds
        return limits

    def filters(self, which):
        rules = self.policy.get("filter", [])
        if not isinstance(rules, list):
            raise PolicyError("filter: must be a list")
        for f in rules:
            check_words(f, ["cores", "only", "when"] if "cores" in f else ["work", "only_on"], "filter")
            if "cores" in f:
                choose(f["cores"], self.groups, "filter.cores")
                if not isinstance(f.get("only"), list):
                    raise PolicyError("filter: 'only' must be a list of kinds of work")
            else:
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
        lists, names = [], list(self.classes)
        for name in names:
            when = self.classes[name].get("when")
            if (when is None) != (name == names[-1]):
                raise PolicyError(
                    "classes: the last class must take all other work, so it has no 'when'"
                    if when is not None
                    else f"classes: nothing is left for the classes after '{name}'"
                )
            alternatives = [[]] if when is None else self.parse(when, f"classes.{name}")
            if not alternatives:
                self.note(f"class {name} has no work here")
            barred = set()
            for f in self.filters("work"):
                if f["work"] == name and self.groups[f["only_on"]]:
                    barred |= everyone - self.groups[f["only_on"]]
            lists += [Table(name, a, barred) for a in alternatives]
        for f in self.filters("when"):
            lists = self.split(lists, f)
        return lists

    def split(self, lists, f):
        """A filter with a condition: puts the work for which it holds in lists of its own."""
        cores, kinds = self.groups[f["cores"]], self.only_kinds(f)
        alternatives = self.parse(f["when"], "filter.when")
        if not cores:
            return lists
        if not {"HEADS", "SHARES"} <= kinds:
            self.note(
                f"group {f['cores']} still does its share of routing and adding results, because "
                "a filter with 'when' only covers matrices"
            )
        found = []
        for t in lists:
            for a in alternatives:
                conditions = t.conditions + a
                for i, kind in enumerate(MATRICES):
                    if kind in kinds and kind in self.kinds_of(conditions):
                        found.append(t._replace(conditions=[*conditions, Condition("kind", "==", i)]))
                if self.kinds_of(conditions):
                    found.append(t._replace(conditions=conditions, barred=t.barred | cores))
            found.append(t)
        return found

    def check_work(self):
        def may(core, kind):
            return core.id not in self.limits or kind in self.limits[core.id]

        cores = self.system.cores
        for kind, text in (("HEADS", "scores"), ("SHARES", "shares")):
            if not any(may(c, kind) for c in cores):
                raise PolicyError(f"no core may run {text}")
        for t in self.lists:
            for kind in self.kinds_of(t.conditions):
                if not any(c.vlen and c.id not in t.barred and may(c, kind) for c in cores):
                    raise PolicyError(f"no core may run {kind.lower()} tasks of class {t.work}")

    def find_wishes(self):
        wishes = self.policy.get("prefer", [])
        if not isinstance(wishes, list):
            raise PolicyError("prefer: must be a list, with the most important wish first")
        for w in wishes:
            if isinstance(w, str):
                choose(w, ["near_weights"], "prefer")
                if len(self.system.memories) == 1:
                    self.note("near_weights has no effect, because there is one memory")
                else:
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
                        key.append(far)
                    elif self.groups[w["cores"]]:
                        key.append((core.id in self.groups[w["cores"]]) != (t.work == w["work"]))
                entries.append(((*key, far, index), (index, part, far, back)))
        takes = []
        for _, take in sorted(entries):
            if takes and take[0] == takes[-1][0]:
                takes[-1] = take  # helping starts with the own part
            else:
                takes.append(take)
        if self.limits.get(core.id) is not None and not self.limits[core.id] & set(MATRICES):
            return ()
        return tuple(takes)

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
                out.append(f"static const moev_condition {name}_when{i}[] = {{")
                out += [f"    {self.condition(c)}," for c in t.conditions]
                out.append("};")
                fields += [f".when = {name}_when{i}", f".num_conditions = {len(t.conditions)}"]
            fields += [f".order = MOEV_ORDER_{ORDERS[rule['order']]}",
                       f".divide = MOEV_DIVIDE_{'EXPERTS' if rule['divide'] == 'experts' else 'WORK'}"]  # fmt: skip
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

        only = {}
        for core in self.system.cores:
            if core.id in self.limits:
                only.setdefault(self.mask(self.limits[core.id]), len(only) + 1)
        if only:
            out.append(f"static const moev_only {name}_only[] = {{")
            out += [f"    {{.kinds = {mask}}}," for mask in only]
            out.append("};")

        out.append(f"static const moev_hart_rules {name}_cores[] = {{")
        for core, takes in zip(self.system.cores, self.takes):
            fields = [f".takes = {tables[takes]}, .num_takes = {len(takes)}"] if takes else []
            if core.id in self.limits:
                fields.append(f".only = {only[self.mask(self.limits[core.id])]}")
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

    @staticmethod
    def condition(c):
        compare, value = c.compare, c.value
        if c.fact == "kind":
            return f"{{MOEV_FACT_KIND, MOEV_{COMPARE[compare]}, MOEV_KIND_{MATRICES[value]}}}"
        if c.fact == "load":
            value *= 100
        if value.denominator != 1 or not 0 <= value < 1 << 32:
            raise PolicyError(f"{c.fact} {compare} {c.value}: the number is too large or too fine")
        return f"{{MOEV_FACT_{c.fact.upper()}, MOEV_{COMPARE[compare]}, {value}}}"

    @staticmethod
    def mask(kinds):
        # 0 would mean no limit. A core that may run nothing has no lists, so any matrix will do.
        return " | ".join(f"1u << MOEV_KIND_{k}" for k in sorted(kinds)) or "1u << MOEV_KIND_GATE"

    def report(self):
        out = [f"{self.name} on {len(self.system.cores)} cores"]
        out += [f"  group {name}: {self.names(cores)}" for name, cores in self.groups.items()]
        groups = {}
        for core in self.system.cores:
            only = self.limits.get(core.id)
            text = ", then ".join(
                f"{self.lists[i].work}{' (and helps)' if far else ''}"
                f"{' from the back' if back else ''}"
                for i, _, far, back in self.takes[core.id]
            )
            if only is not None:
                words = [{"HEADS": "scores"}.get(k, k.lower()) for k in sorted(only)]
                text = f"only {', '.join(words) or 'nothing'}"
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
    except PolicyError as e:
        print(f"{args.policy}: {e}" if str(args.policy) not in str(e) else e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
