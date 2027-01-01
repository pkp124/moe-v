"""Event model of one MoE layer for comparing load balancing policies, up to hundreds of cores.

Same layer, core speeds and way of fetching as layer_model.py with 'blocks', but with clusters,
several memories, and counters that cores queue for. 1 cycle = 1 ns. Assumptions, none of them
measured on a large system: taking a task costs NEAR or FAR ns plus a queue of SERVE ns for each
core ahead, and a memory of another socket is reached over a link.
"""
import heapq
from collections import deque, namedtuple
import numpy as np
import layer_model as lm

for table in (lm.SPEED, lm.SPEED_BLOCKS):
    table['m'] = tuple(8 * v for v in table['w'])      # assumed: a matrix unit
lm.SPEED_LATER['m'] = 8 * lm.SPEED_LATER['w']

NEAR, FAR, SERVE = 40., 120., 5.
CAP = 16.                                              # bytes/ns for one core
MATRIX = ((1, 32, 131072), (2, 32, 65536))             # stage, panels, bytes: gate + up, and down

Task = namedtuple('Task', 'expert stage tokens macs bytes home key')


class System:
    """clusters: (kind, cores, memory). memory: bytes/ns of each. link: bytes/ns into each."""

    def __init__(self, clusters, memory, link=0.):
        self.clusters, self.memory, self.link = clusters, memory, link
        self.cluster = [c for c, (_, n, _) in enumerate(clusters) for _ in range(n)]
        self.kind = [clusters[c][0] for c in self.cluster]
        self.domain = [clusters[c][2] for c in self.cluster]
        self.cores = len(self.cluster)
        self.slow = [1.] * self.cores                  # true speed / speed in the table

    def table(self, w):
        return lm.SPEED[self.kind[w]][0]


class Shared:
    """A memory or link whose streams get equal rates, each at most CAP."""

    def __init__(self, bw):
        self.bw, self.v, self.t, self.heap = bw, 0., 0., []

    def rate(self):
        return min(CAP, self.bw / len(self.heap)) if self.heap else 0.

    def advance(self, now):
        self.v += self.rate() * (now - self.t)
        self.t = now

    def next_end(self):
        return self.t + max(0., self.heap[0][0] - self.v) / self.rate() if self.heap else float('inf')


def make_tasks(counts, system, cut, order, homes=1):
    """Cuts panels by depth and puts them in order. `cut` gets the share of a task of the
    average work of a core, and the share of what is left from there to the end of the layer."""
    counts = [int(c) for c in counts]
    total = sum(counts) * 3 * lm.D * lm.H
    out, left = [], float(total)
    for stage, panels, size in MATRIX:
        whole = [(e, t, p) for e, t in enumerate(counts) if t for p in range(panels)]
        whole.sort(key=lambda x: -x[1])
        if order == 'mixed':
            whole = [whole[i // 2] if i % 2 == 0 else whole[len(whole) - 1 - i // 2] for i in range(len(whole))]
        for e, t, p in whole:
            share, share_left = (size * t * system.cores / x for x in (total, left))
            left -= size * t
            n = min(16, max(1, int(np.ceil(cut(share, share_left)))))
            macs = size / n * t + (4 * 64 * t if n > 1 else 0)
            out += [Task(e, stage, t, macs, size / n, e % homes, (e, stage, p, i, n)) for i in range(n)]
    return out


def run(system, tasks, parts, cached=None, log=None, from_back=()):
    """parts: [deque of task numbers] and for each core the order of parts to try.
    Cores in from_back take the last task of a part.
    cached(w, task) -> True if the weights are in the core's fast memory. Returns the time."""
    queues, tries = parts
    left = {}
    for t in tasks:
        if t.stage == 1:
            left[t.expert] = left.get(t.expert, 0) + 1
    memory = [Shared(b) for b in system.memory]
    links = [Shared(system.link) for _ in system.memory]
    at = [0] * system.cores                            # place in tries[w]
    free_at = [0.] * len(queues)                       # when the counter of a part is free
    part_cluster = tries.get('cluster', {})
    need, compute_end, waiting = [0] * system.cores, [0.] * system.cores, {}
    events = [(0., 0, 'claim', w) for w in range(system.cores)]
    number, now, end = system.cores, 0., 0.
    heapq.heapify(events)
    current = [None] * system.cores

    def push(t, what, w):
        nonlocal number
        number += 1
        heapq.heappush(events, (t, number, what, w))

    def start(w, now):
        t = tasks[current[w]]
        ns = t.macs / lm.macs_per_ns_blocks(system.kind[w], t.tokens, None) / system.slow[w]
        compute_end[w] = now + ns
        need[w] = 1
        push(now + ns, 'part', w)
        if not (cached and cached(w, t)):
            need[w] = 2
            s = memory[t.home] if t.home == system.domain[w] else links[system.domain[w]]
            s.advance(now)
            number_s = (s.v + t.bytes, w)
            heapq.heappush(s.heap, number_s)

    def finish(w, now):
        nonlocal end
        end = max(end, now)
        t = tasks[current[w]]
        if log is not None:
            log[w][0] += t.macs
            log[w][1] += now - begun[w]
        if t.stage == 1:
            left[t.expert] -= 1
            if not left[t.expert]:
                for other in waiting.pop(t.expert, ()):
                    begun[other] = now
                    start(other, now)
        push(now, 'claim', w)

    begun = [0.] * system.cores
    streams = memory + links
    while True:
        t_event = events[0][0] if events else float('inf')
        s = min(streams, key=Shared.next_end)
        t_stream = s.next_end()
        if t_event == t_stream == float('inf'):
            break
        if t_stream <= t_event:
            now = t_stream
            s.advance(now)
            s.v = max(s.v, s.heap[0][0])
            _, w = heapq.heappop(s.heap)
            need[w] -= 1
            if not need[w]:
                finish(w, now)
            continue
        now, _, what, w = heapq.heappop(events)
        if what == 'claim':
            order, t = tries[w], now
            while at[w] < len(order):
                p = order[at[w]]
                cost = NEAR if part_cluster.get(p, system.cluster[w]) == system.cluster[w] else FAR
                if queues[p]:
                    free_at[p] = max(free_at[p], now) + SERVE
                    current[w] = queues[p].pop() if w in from_back else queues[p].popleft()
                    push(max(free_at[p], t + cost), 'begin', w)
                    break
                t += cost                              # looks at an empty part once
                at[w] += 1
        elif what == 'begin':
            task = tasks[current[w]]
            if task.stage == 2 and left.get(task.expert, 0):
                waiting.setdefault(task.expert, []).append(w)
            else:
                begun[w] = now
                start(w, now)
        else:
            need[w] -= 1
            if not need[w]:
                finish(w, now)
    assert not waiting and not any(queues)
    return end


def one_list(system, tasks):
    far = len(system.clusters) > 1
    return [deque(range(len(tasks)))], {**{w: [0] for w in range(system.cores)}, 'cluster': {0: -1} if far else {}}


def divided(system, tasks, per, help_, weight=None, by_home=False, rng=None):
    """Parts for each memory, cluster or core, by work. help_: None, 'nearest' or 'any'."""
    owner = {'cluster': system.cluster, 'core': list(range(system.cores)), 'domain': system.domain}[per]
    n = max(owner) + 1
    cluster_of = {'cluster': list(range(n)), 'core': system.cluster, 'domain': [-1] * n}[per]
    domain_of = list(range(n)) if per == 'domain' else [system.clusters[c][2] for c in cluster_of]
    speed = np.zeros(n)
    for w in range(system.cores):
        speed[owner[w]] += weight[w] if weight is not None else system.table(w)
    queues = [deque() for _ in range(2 * n)]           # like the runtime: gate and up of all parts, then down
    for stage in (1, 2):
        load = np.zeros(n)
        for i, t in enumerate(tasks):
            if t.stage == stage:
                cost = (load + t.macs) / speed
                if by_home:
                    cost[np.array(domain_of) != t.home] = np.inf
                p = int(np.argmin(cost))
                load[p] += t.macs
                queues[p + n * (stage - 1)].append(i)
    tries = {'cluster': {p: cluster_of[p % n] for p in range(2 * n)}}
    for w in range(system.cores):
        mine = owner[w]
        others = []
        if help_ == 'nearest':
            others = sorted((p for p in range(n) if p != mine),
                            key=lambda p: (domain_of[p] != system.domain[w], cluster_of[p] != system.cluster[w], (p - mine) % n))
        elif help_ == 'any':
            others = [int(p) for p in rng.permutation(n) if p != mine]
        tries[w] = [mine] + others + [p + n for p in [mine] + others]
    return queues, tries


def best(system, counts):
    macs = sum(counts) * 3 * lm.D * lm.H
    mean = sum(int(c) ** 2 for c in counts) / sum(counts)
    speed = sum(lm.macs_per_ns_blocks(k, mean, None) * s for k, s in zip(system.kind, system.slow))
    active = sum(c > 0 for c in counts)
    return max(macs / speed, active * 3 * lm.D * lm.H / sum(system.memory))


def route(tokens, seed):
    return lm.route(tokens, .75, np.random.default_rng(seed))


def route_layer(tokens, token, layer):
    """Experts of a layer are equally popular for every token, but differ between layers."""
    p = np.random.default_rng(1000 + layer).permutation(1 / np.arange(1, lm.E + 1) ** .75)
    g = np.log(p / p.sum()) + np.random.default_rng((token, layer)).gumbel(size=(tokens, lm.E))
    return np.bincount(np.argsort(-g, 1)[:, :lm.TOPK].ravel(), minlength=lm.E)
