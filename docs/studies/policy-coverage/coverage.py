"""Can the five parts of a schedule policy express varied policies for many models and systems?

Turns every policy into a plan for every model and system, hands out the tasks of two layers in a
small simulation, and checks that the cores did what the policy means. This is about meaning, not
speed: matrices have 8 tasks each, and time is only work divided by the speed of a core.

Each case ends as one of these:
  yes        the cores did what the policy means
  no effect  the system or the batch lacks what the policy is about, and the tool says so
  refused    the tool refuses the policy, because some work would have no core
  WRONG      the plan is valid, but it doesn't do what the policy means
"""
import heapq
import os
import sys
from collections import Counter, defaultdict, deque, namedtuple
from fractions import Fraction
from multiprocessing import Pool
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PANELS, MAX_CUT = 8, 8
MATRIX = {'attention', 'mixer', 'gate_up', 'down', 'output'}
Task = namedtuple('Task', 'stage kind part expert load work home name pieces')
Core = namedtuple('Core', 'id kind cluster memory speed matrix_only')


class Refused(Exception):
    pass


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return yaml.safe_load(f)


class System:
    def __init__(self, spec, kinds):
        self.cores = []
        for cluster, (n, kind, memory) in enumerate(spec['clusters'] * spec.get('repeat', 1)):
            for _ in range(n):
                k = kinds[kind]
                self.cores.append(Core(len(self.cores), kind, cluster, memory, k['speed'],
                                       k.get('only') == 'matrix'))
        self.memories = len({c.memory for c in self.cores})
        self.clusters = len({c.cluster for c in self.cores})
        self.bandwidth = spec['bandwidth'] * self.memories


def layer_tasks(model, layer, tokens, memories, seed=1):
    """Tasks of one layer as (stage, ...), after routing."""
    tasks, d, last = [], model['width'], layer == model['layers'] - 1

    def matrix(stage, kind, part, size, n, expert=None, load=None, name=''):
        for p in range(PANELS):
            home = (expert if expert is not None else p) % memories
            tasks.append(Task(stage, kind, part, expert, load, size * n / PANELS, home,
                              (name or kind, expert, p), 1))

    def small(stage, kind, n, size):
        for i in range(n):
            tasks.append(Task(stage, kind, kind, None, None, size, None, (kind + str(stage), None, i), 1))

    if 'mixer' in model and not last:                  # such models mix both kinds of layers
        matrix(0, 'mixer', 'mixer', 2 * d * d, tokens, name='in')
        small(1, 'scores', 16, d * tokens)
        matrix(2, 'mixer', 'mixer', 2 * d * d, tokens, name='out')
    else:
        names = model.get('attention', ['q', 'k', 'v', 'o'])
        for name in names[:-1]:
            matrix(0, 'attention', 'attention', d * d, tokens, name=name)
        small(1, 'scores', 16, d * tokens)
        matrix(2, 'attention', 'attention', d * d, tokens, name=names[-1])
    small(3, 'shares', 16, d * tokens / 16)

    def block(part, hidden, n, **kw):
        matrix(4, 'gate_up', part, 2 * d * hidden, n, name=part + ' gate_up', **kw)
        matrix(5, 'down', part, d * hidden, n, name=part + ' down', **kw)

    if layer < model.get('dense_layers', 0):
        block('dense', model['dense'], tokens)
    if 'experts' in model and layer >= model.get('dense_layers', 0):
        if 'shared' in model:
            block('shared', model['shared'], tokens)
        rng = np.random.default_rng(seed)
        p = 1 / np.arange(1, model['experts'] + 1) ** .8
        p = rng.permutation(p / p.sum())
        counts = Counter()
        for _ in range(tokens):
            counts.update(rng.choice(model['experts'], model['chosen'], replace=False, p=p).tolist())
        average = sum(counts.values()) / len(counts)
        for e, n in sorted(counts.items()):
            block('expert', model['hidden'], n, expert=e, load=n / average)
    if last:
        matrix(6, 'output', 'output', 8 * d * d, 1)
    return tasks


def limited_by(tasks, system, tokens):
    """Whether reading the weights of the layer or computing takes longer."""
    work = sum(t.work for t in tasks if t.kind in MATRIX)
    size = sum(t.work / (tokens if t.load is None else 1) for t in tasks if t.kind in MATRIX and t.expert is None)
    seen = defaultdict(float)
    for t in tasks:
        if t.expert is not None:
            seen[t.expert] += t.work
    used = [w for w in seen.values()]
    size += len(used) * min(used, default=0)           # the least busy expert has about 1 token
    return 'memory' if size / system.bandwidth > work / 16 / sum(c.speed for c in system.cores) \
        else 'compute'


# ---- The tool: a policy, a system and a model become a plan ----------------------------------

def groups_of(policy, system, notes):
    slowest, groups = min(c.speed for c in system.cores), {}
    for name, g in policy.get('groups', {}).items():
        if 'speed' in g:
            sign, value = g['speed'].split()
            test = {'>=': lambda s: s >= float(value), '<': lambda s: s < float(value)}[sign]
            found = [c for c in system.cores if test(c.speed / slowest)]
            if len(found) == len(system.cores):        # a group of everybody makes no difference
                found = []
        else:
            needs = {k for f in policy.get('filter', []) if f.get('cores') == name for k in f['only']}
            able = [c for c in system.cores if not (c.matrix_only and needs - MATRIX)]
            whole = str(g['pick']).endswith('cluster')
            found = []
            places = {c.cluster for c in able} if g['of'] == 'cluster' else {None}
            for place in places:
                here = sorted((c for c in able if place in (None, c.cluster)), key=lambda c: (c.speed, c.id))
                everyone = [c for c in system.cores if place in (None, c.cluster)]
                if whole:
                    chosen = [c for c in here if c.cluster == here[0].cluster]
                elif '/' in str(g['pick']):
                    chosen = here[:int(len(everyone) * Fraction(g['pick']))]
                else:
                    chosen = here[:g['pick']]
                if len(chosen) <= len(everyone) * Fraction(str(g.get('at_most', 1))):
                    found += chosen
        if not found:
            notes.append(f'group {name} has no cores here')
        groups[name] = {c.id for c in found}
    return groups


class Plan:
    def __init__(self, policy, system, tasks, layer, tokens):
        self.policy, self.system, self.notes = policy, system, []
        self.layer, self.tokens = layer, tokens
        self.limit = limited_by(tasks, system, tokens)
        self.groups = groups_of(policy, system, self.notes)
        self.classes = policy.get('classes') or {'all': {}}
        self.used, self.known = Counter(), {}
        cut = []
        for stage in sorted({t.stage for t in tasks}):
            for name in self.classes:
                mine = [t for t in tasks if t.stage == stage and self.class_of(t) == name]
                cut += self.cut(self.sort(mine, name), name)
        self.tasks = cut
        for name in self.classes:
            if not self.used[name]:
                self.notes.append(f'class {name} has no tasks')
        self.may = {}
        for t in cut:
            key = self.key(t)
            if key not in self.may:
                self.may[key] = [c.id for c in system.cores if self.allowed(c, t)]
                self.may[key] = frozenset(self.may[key])
                if not self.may[key]:
                    raise Refused(f'no core may run {t.kind} of {t.part}')
        self.lists = self.divide()

    def holds(self, when, t=None):
        names = dict(layer=self.layer, batch_tokens=self.tokens, limited_by=self.limit, memory='memory',
                     compute='compute', **{k: k for k in ('expert', 'shared', 'dense', 'attention')})
        if t:
            names.update(part=t.part, kind=t.kind, load=t.load or 0)
        return bool(eval(when, {'__builtins__': {}}, names))

    def class_of(self, t):
        key = t.kind, t.part, t.expert
        if key not in self.known:
            self.known[key] = self.find_class(t)
            self.used[self.known[key]] += 1
        return self.known[key]

    def find_class(self, t):
        for name, c in self.classes.items():
            if 'when' not in c or self.holds(c['when'], t):
                return name
        raise Refused(f'{t.kind} of {t.part} has no class')

    def key(self, t):
        return t.kind, t.part, self.class_of(t)

    def allowed(self, core, t):
        if core.matrix_only and t.kind not in MATRIX:
            return False
        for f in self.policy.get('filter', []):
            if 'when' in f and not self.holds(f['when']):
                continue
            if 'only' in f and core.id in self.groups[f['cores']] and t.kind not in f['only']:
                return False
            if 'only_on' in f and self.groups[f['only_on']] and self.class_of(t) == f['work'] \
                    and core.id not in self.groups[f['only_on']]:
                return False
        return True

    def take(self, name):
        return {'order': 'mixed', 'lists': 'system', 'divide': 'work', 'help': 'nearest_first',
                **self.policy.get('take', {}), **self.classes[name].get('take', {})}

    def sort(self, tasks, name):
        tasks = sorted(tasks, key=lambda t: -t.work)
        if self.take(name)['order'] == 'mixed':        # alternates large and small
            n = len(tasks)
            tasks = [tasks[i // 2 if i % 2 == 0 else n - 1 - i // 2] for i in range(n)]
        return tasks

    def cut(self, tasks, name):
        rule = self.classes[name].get('cut', self.policy.get('cut', {'until': 'share_left <= 1/2'}))
        cores = [sum(self.allowed(c, t) for c in self.system.cores) for t in tasks[:1]]
        left, out = sum(t.work for t in tasks), []
        for t in tasks:
            pieces = 1
            if t.kind in MATRIX and rule != 'none':
                if 'parts' in rule:
                    pieces = rule['parts']
                elif cores[0] > 1:                     # one core gains nothing
                    limit = float(Fraction(rule['until'].split('<=')[1].strip()))
                    while pieces < MAX_CUT and t.work / pieces > limit * left / cores[0]:
                        pieces *= 2
            left -= t.work
            out += [t._replace(work=t.work / pieces, name=t.name + (i,), pieces=pieces)
                    for i in range(pieces)]
        return out

    def place(self, core, level):
        return {'system': 0, 'memory': core.memory, 'cluster': core.cluster, 'core': core.id}[level]

    def divide(self):
        """(stage, class) -> place -> tasks in order."""
        lists = defaultdict(lambda: defaultdict(list))
        near = 'near_weights' in self.policy.get('prefer', [])
        load, dealt, system_core = defaultdict(float), {}, self.system.cores.__getitem__
        for t in self.tasks:
            name = self.class_of(t)
            rule = self.take(name)
            power = defaultdict(float)
            for c in map(system_core, sorted(self.may[self.key(t)])):
                power[self.place(c, rule['lists'])] += c.speed
            if near and rule['lists'] == 'memory' and t.home in power:
                place = t.home
            elif rule['divide'] == 'experts' and t.expert is not None:
                places = sorted(power)
                place = dealt.setdefault(t.expert, places[len(dealt) % len(places)])
            else:
                place = min(power, key=lambda p: ((load[t.stage, p] + t.work) / power[p], p))
            load[t.stage, place] += t.work
            lists[t.stage, name][place].append(t)
        return lists


# ---- The runtime: cores take tasks ------------------------------------------------------------

def ready(lists, place, core):
    return [q for may, q in lists.get(place, {}).items() if q and core.id in may]


def run(plan):
    """Returns (core, task) in the order of taking."""
    trace, cores, wishes = [], plan.system.cores, plan.policy.get('prefer', [])
    for stage in sorted({s for s, _ in plan.lists}):
        # For each class and place, one queue for each set of cores that may run its tasks.
        mine, left = {}, 0
        for name in [n for s, n in plan.lists if s == stage]:
            mine[name] = {}
            for place, tasks in plan.lists[stage, name].items():
                queues = mine[name][place] = defaultdict(deque)
                for i, t in enumerate(tasks):
                    queues[plan.may[plan.key(t)]].append((i, t))
                    left += 1
        free = [(0., -c.speed, c.id) for c in cores]
        heapq.heapify(free)
        while left and free:
            now, _, i = heapq.heappop(free)
            core, best = cores[i], None
            for order, (name, lists) in enumerate(mine.items()):
                rule = plan.take(name)
                own = plan.place(core, rule['lists'])
                back = core.id in plan.groups.get(rule.get('from_back'), ())
                places = [own] if rule['help'] == 'none' or (not wishes and ready(lists, own, core)) else lists
                for place in places:
                    found = ready(lists, place, core)
                    if not found:
                        continue
                    tasks = max(found, key=lambda q: q[-1][0]) if back else min(found, key=lambda q: q[0][0])
                    t, key = tasks[-1 if back else 0][1], []
                    for w in wishes:
                        if w == 'near_weights':
                            key.append(t.home not in (None, core.memory))
                        else:
                            group = plan.groups[w['cores']]
                            key.append(bool(group) and (core.id in group) != (name == w['work']))
                    far = 0 if place == own else 1 + abs(place - own)
                    key = (*key, far, order)
                    if best is None or key < best[0]:
                        best = key, tasks, back, lists, place
            if best:
                _, tasks, back, lists, place = best
                t = (tasks.pop() if back else tasks.popleft())[1]
                if not any(lists[place].values()):
                    del lists[place]
                trace.append((core, t))
                left -= 1
                heapq.heappush(free, (now + t.work / core.speed, -core.speed, core.id))
        if left:
            raise AssertionError(f'{left} tasks of stage {stage} were never taken')
    return trace


# ---- What each policy means, checked on the trace ----------------------------------------------
# Each returns True, False, or a reason why the policy has no effect here.

def later(p, trace, test):
    """For each step: does a later step of the same stage have a task for which test holds?"""
    out, seen, known = [False] * len(trace), defaultdict(list), set()
    for i in range(len(trace) - 1, -1, -1):
        core, t = trace[i]
        out[i] = any(test(core, x) for x in seen[t.stage])
        if (key := (t.stage, p.key(t), t.home)) not in known:
            known.add(key)
            seen[t.stage].append(t)
    return out


def everything_runs(p, trace):
    return True


def starts_near_weights(p, trace):
    if p.system.memories == 1:
        return 'one memory'
    near = later(p, trace, lambda c, x: x.home == c.memory and c.id in p.may[p.key(x)])
    return all(t.home in (None, c.memory) or not n for (c, t), n in zip(trace, near))


def sizes_go_down(p, trace):
    return all(a.stage != b.stage or a.work >= b.work * .999 for (_, a), (_, b) in zip(trace, trace[1:]))


def cuts_get_finer(p, trace):
    if len(p.system.cores) == 1:
        return 'one core'
    for stage in (4, 5):
        x = [t.pieces for _, t in trace if t.stage == stage]
        if x and (max(x) == 1 or np.mean(x[:len(x) // 2]) > np.mean(x[len(x) // 2:]) + .01):
            return False
    return True


def slow_cores_start_small(p, trace):
    if not p.groups['slow']:
        return 'cores are equal'
    for stage in (4, 5):
        steps = [(c, t) for c, t in trace if t.stage == stage]
        small = sorted(t.work for _, t in steps)
        first = {}
        for c, t in steps:
            if c.id in p.groups['slow']:
                first.setdefault(c.id, t.work)
        if first and max(first.values()) > small[len(first) - 1] * 1.001:
            return False                               # they don't have the smallest ones
    return True


def nobody_helps(p, trace):
    return 'one core' if len(p.system.cores) == 1 else all(p.start[t.name] == c.id for c, t in trace)


def expert_stays(p, trace, place, places, what):
    if places == 1:
        return f'one {what}'
    seen = defaultdict(set)
    for c, t in trace:
        if t.expert is not None:
            seen[t.expert].add(place(c))
    return all(len(s) == 1 for s in seen.values()) if seen else 'no experts'


def an_expert_stays_on_one_core(p, trace):
    return expert_stays(p, trace, lambda c: c.id, len(p.system.cores), 'core')


def an_expert_stays_in_one_cluster(p, trace):
    return expert_stays(p, trace, lambda c: c.cluster, p.system.clusters, 'cluster')


def busy_case(p, trace):
    if not p.groups['fast']:
        return 'cores are equal'
    return None if any(p.class_of(t) == 'busy' for _, t in trace) else 'no expert is busy'


def fast_cores_start_busy(p, trace, same=lambda c, x: True):
    """Fast cores take other tasks only if no busy one is left, and the other cores the reverse."""
    busy = later(p, trace, lambda c, x: same(c, x) and p.class_of(x) == 'busy')
    rest = later(p, trace, lambda c, x: same(c, x) and p.class_of(x) != 'busy')
    for (c, t), b, r in zip(trace, busy, rest):
        if same(c, t) and (b if c.id in p.groups['fast'] else r) \
                and (p.class_of(t) == 'busy') != (c.id in p.groups['fast']) and not busy_case(p, trace):
            return False
    return busy_case(p, trace) or True


def near_then_busy(p, trace):
    near = starts_near_weights(p, trace)
    return near if near is not True else fast_cores_start_busy(
        p, trace, lambda c, x: x.home == c.memory) is not False


def busy_stays_on_fast(p, trace):
    return busy_case(p, trace) or all(c.id in p.groups['fast'] for c, t in trace if p.class_of(t) == 'busy')


def group_avoids(group, test):
    def check(p, trace):
        if not p.groups[group]:
            return 'too few cores'
        return not any(c.id in p.groups[group] and test(t) for c, t in trace)
    return check


helpers_run_no_matrix = group_avoids('helper', lambda t: t.kind in MATRIX)
picked_core_runs_only_down = group_avoids('one', lambda t: t.kind != 'down')
cluster_runs_no_expert = group_avoids('a', lambda t: t.part == 'expert')


def pieces_are(trace, test, n):
    return all(t.pieces == n for _, t in trace if t.kind in MATRIX and test(t))


def phases_differ(p, trace):
    return pieces_are(trace, lambda t: True, 4) if p.tokens == 1 else \
        pieces_are(trace, lambda t: True, 1) and sizes_go_down(p, trace)


def shared_is_cut(p, trace):
    return pieces_are(trace, lambda t: t.part != 'expert', 4) and pieces_are(trace, lambda t: t.part == 'expert', 1)


def resting_cores_rest(p, trace):
    if p.limit != 'memory':
        return 'not limited by memory'
    return group_avoids('resting', lambda t: True)(p, trace)


def early_layers_are_cut(p, trace):
    return pieces_are(trace, lambda t: True, 2 if p.layer < 3 else 1)


# ---- Words that the fourth version of the design doesn't have -----------------------------------

def new_words(policy):
    found = set()
    for g in policy.get('groups', {}).values():
        if 'pick' in g and g['pick'] != 1:
            found.add('pick a part or a whole cluster')
    for c in policy.get('classes', {}).values():
        if 'part' in c.get('when', ''):
            found.add('part')
        if 'cut' in c or 'take' in c:
            found.add('cut or take for one class')
    for f in policy.get('filter', []):
        found |= {'only_on for a class'} if 'only_on' in f else set()
        found |= {'when for a filter'} if 'when' in f else set()
        found |= {'mixer'} if 'mixer' in f.get('only', []) else set()
    for c in [policy, *policy.get('classes', {}).values()]:
        if 'parts' in (c.get('cut') or {}):
            found.add('cut: parts')
    return found


# ---- All cases ----------------------------------------------------------------------------------

def case(args):
    """One policy on one model and system: a result for each batch size and layer."""
    policy, system, model, label = args
    out = []
    for tokens in (1, 64):
        for layer in (0, model['layers'] - 1):
            tasks = layer_tasks(model, layer, tokens, system.memories)
            try:
                plan = Plan(policy, system, tasks, layer, tokens)
            except Refused as e:
                out.append(('refused', str(e)))
                continue
            plan.start = {t.name: p for (_, n), l in plan.lists.items() for p, x in l.items() for t in x}
            trace = run(plan)
            # Whatever the policy: every task ran completely, once, on a core that can run it.
            want = {t.name: t.work for t in tasks}
            done, names = defaultdict(float), set()
            for c, t in trace:
                assert t.name not in names and not (c.matrix_only and t.kind not in MATRIX), label
                names.add(t.name)
                done[t.name[:-1]] += t.work
            assert set(done) == set(want) and all(abs(done[k] - w) < 1e-6 * w for k, w in want.items()), label
            result = globals()[policy['intent']](plan, trace)
            out.append(('no effect', result) if isinstance(result, str) else
                       ('yes', '') if result else ('WRONG', f'{tokens} tokens, layer {layer}'))
    return label, out


def summary(results):
    kinds = Counter(k for k, _ in results)
    return next((k for k in ('WRONG', 'refused', 'yes') if kinds[k]), 'no effect')


def self_test(policies, models, systems):
    """The checks must notice a wrong plan: each one is given the trace of a policy that means
    something else. A filter that leaves work without a core must be refused."""
    system, model = systems['mixed sockets'], models['deepseek-v3']
    other = {'sizes_go_down': 'guided', 'everything_runs': None,
             'slow_cores_start_small': 'largest_first'}
    for name, policy in policies.items():
        wrong = other.get(policy['intent'], 'one_list')
        if not wrong:
            continue
        for part in ('cut', 'filter', 'prefer', 'take'):   # keeps groups and classes, as checks use them
            policy = {k: v for k, v in policy.items() if k != part}
            if part in policies[wrong]:
                policy[part] = policies[wrong][part]
        policy['classes'] = {k: {x: y for x, y in c.items() if x == 'when'}
                             for k, c in (policy.get('classes') or {'all': {}}).items()}
        _, out = case((policy, system, model, name))
        print(f'{name:30}without its rules: {"noticed" if summary(out) == "WRONG" else "NOT NOTICED"}')
    bad = {'intent': 'everything_runs', 'groups': {'all': {'pick': '1/1', 'of': 'system'}},
           'filter': [{'cores': 'all', 'only': ['down']}]}
    print('work without a core:', summary(case((bad, system, model, 'bad'))[1]))


def table(title, rows, cols, cell):
    print(f'\n{title}\n')
    width = max(map(len, rows)) + 2
    for i, c in enumerate(cols):
        print(' ' * width + '   ' * i + c)
    for r in rows:
        print(r.ljust(width) + ''.join(cell(r, c).ljust(3) for c in cols))


def main():
    policies, models, raw = load('policies.yaml'), load('models.yaml'), load('systems.yaml')
    kinds = raw.pop('kinds')
    systems = {n: System(s, kinds) for n, s in raw.items()}
    if '--self-test' in sys.argv:
        return self_test(policies, models, systems)
    jobs = [(policies[p], systems[s], models[m], (p, m, s)) for p in policies for m in models for s in systems]
    with Pool() as pool:
        results = dict(pool.imap_unordered(case, jobs, chunksize=8))
    every = [r for x in results.values() for r in x]
    print(f'{len(policies)} policies, {len(models)} models, {len(systems)} systems, 2 batch sizes, 2 layers: '
          f'{len(every)} cases\n{dict(Counter(k for k, _ in every))}')
    mark = {'yes': 'x', 'no effect': '.', 'refused': 'R', 'WRONG': '!'}

    def over(pick):
        return lambda p, c: mark[summary([r for k, x in results.items() if k[0] == p and pick(k, c) for r in x])]
    print('\nx: does what it means in at least one case. .: never has an effect. R: refused. !: wrong')
    table('Policies on systems (all models together)', list(policies), list(systems), over(lambda k, c: k[2] == c))
    table('Policies on models (all systems together)', list(policies), list(models), over(lambda k, c: k[1] == c))
    print('\nWhy a policy has no effect, is refused or is wrong\n')
    for p in policies:
        why = Counter(r for k, x in results.items() if k[0] == p for r in x if r[0] != 'yes')
        for (kind, reason), n in why.most_common(4):
            print(f'{p:30}{n:5} x {kind}: {reason}')
    print('\nWords that the fourth version of the design lacks\n')
    for p in policies:
        if new_words(policies[p]):
            print(f'{p:30}{", ".join(sorted(new_words(policies[p])))}')
    return any(k == 'WRONG' for k, _ in every)


if __name__ == '__main__':
    sys.exit(main())
