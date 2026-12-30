"""Event model of one OLMoE MoE layer (64 experts, 8 active, 2048 -> 1024 -> 2048, int8).

Compares scheduling, tiling and transfer choices. 1 cycle = 1 ns. Core speeds are the
gem5 MinorCPU measurements in ../layout-width (64-wide panels). DRAM bandwidth is shared equally
between active transfers. A task runs when its data has arrived and its expert's first
stage (gate and up) is done, for tasks of the second stage (down).
"""
import heapq, sys
import numpy as np

E, TOPK, D, H, P = 64, 8, 2048, 1024, 64
BW = 11.0                       # bytes/ns that 16 gem5 cores reach together (dram_speed.c)
SPEED = {'n': (4.79, 3.74), 'w': (11.28, 5.51)}   # MAC/cycle from L1 with 8 tokens, 1 token
SPEED_DRAM = {'n': (3.86, 2.90), 'w': (9.84, 3.32)}   # from DRAM, with kernels that prefetch (fetch_ahead.c)
SPEED_BLOCKS = {'n': (4.37, 2.81), 'w': (9.32, 3.24)}   # the same in blocks of 16 kB (block_size.c)
SPEED_LATER = {'n': 4.63, 'w': 9.98}                  # there, for the tokens after the first 8
CLAIM, STEAL = 80., 95.         # cycles with 16 harts competing, measured on gem5 (claim_cost.c)


def macs_per_ns(kind, tokens, ratio, speed=None):
    speed = speed or SPEED                 # looked up here, so that ideal_time.py can replace it
    r8, r1 = speed[kind]
    if kind == 'w' and ratio:
        k = ratio * speed['n'][0] / r8
        r8, r1 = r8 * k, r1 * k
    b = (1 / r1 - 1 / r8) * 8 / 7          # 1/r = a + b/tokens
    return 1 / (1 / r8 - b / 8 + b / min(tokens, 8))   # no faster than measured


def macs_per_ns_blocks(kind, tokens, ratio):
    first = macs_per_ns(kind, tokens, ratio, SPEED_BLOCKS)
    if tokens <= 8:
        return first
    later = SPEED_LATER[kind]
    if kind == 'w' and ratio:
        later *= ratio * SPEED['n'][0] / SPEED['w'][0]
    return tokens / (8 / first + (tokens - 8) / later)


def route(n, alpha, rng):
    p = 1 / np.arange(1, E + 1) ** alpha
    g = np.log(p / p.sum()) + rng.gumbel(size=(n, E))
    c = np.bincount(np.argsort(-g, 1)[:, :TOPK].ravel(), minlength=E)
    return rng.permutation(c)


def make_tasks(counts, tiling, cores, tok_block=16):
    """(expert, stage, tokens, macs, bytes). Stage 1 = gate + up, stage 2 = down, 0 = both."""
    out = []
    for e, t in enumerate(counts):
        if not t:
            continue
        if tiling == 'expert':
            out.append((e, 0, t, 3 * D * H * t, 3 * D * H))
        elif tiling == 'tokens':                  # whole expert, a slice of tokens
            k = -(-t // tok_block)
            for i in range(k):
                ti = t // k + (i < t % k)
                out.append((e, 0, ti, 3 * D * H * ti, 3 * D * H))
        elif tiling == 'tokens+blocks':           # a slice of tokens and a block of weights
            k = -(-t // tok_block)
            for i in range(k):
                ti = t // k + (i < t % k)
                out += [(e, 1, ti, P * D * ti, P * D)] * (2 * H // P)
                out += [(e, 2, ti, 2 * P * H * ti, 2 * P * H)] * (D // P // 2)
        elif tiling.startswith('panels'):         # every token, a block of weights of 128 kB x f
            f = float(tiling[6:] or 1)
            for _ in range(int(2 * H // P / f)):
                out.append((e, 1, t, f * P * D * t, f * P * D))
            for _ in range(int(D // P // 2 / f)):
                out.append((e, 2, t, f * 2 * P * H * t, f * 2 * P * H))
    return out


class Sim:
    """Workers with a compute unit and, for `ahead` > 0, copies that run in the background.

    With memory 'kernel', the kernel prefetches what it needs next. A task then starts at
    once, and ends when both its arithmetic and its share of DRAM bandwidth are done. With
    'blocks' it does so in blocks that fit L1, and later tokens find the weights there."""

    def __init__(self, kinds, tasks, policy, memory, ahead, ratio, rng, err=0., channels=99):
        self.channels = channels
        mixed, policy = policy.endswith('_mixed'), policy.removesuffix('_mixed')
        self.kinds, self.tasks, self.policy, self.ahead, self.ratio, self.rng = kinds, tasks, policy, ahead, ratio, rng
        self.cap = {'dma': 16., 'stride': 7.1, 'none': .44, 'kernel': 16., 'blocks': 16.}[memory]
        self.in_kernel = memory in ('kernel', 'blocks')
        self.memory = memory
        n = len(kinds)
        order = sorted(range(len(tasks)), key=lambda i: (max(tasks[i][1], 1), -tasks[i][3]))
        if mixed:                               # alternate many-token and few-token tasks
            out = []
            for stage in (1, 2):
                o = [i for i in order if max(tasks[i][1], 1) == stage]
                half = (len(o) + 1) // 2
                a, b = o[:half], o[:half - 1:-1]
                out += [x for y in range(half) for x in (a[y:y + 1] + b[y:y + 1])]
            order = out
        self.left = {}
        for t in tasks:
            if t[1] == 1:
                self.left[t[0]] = self.left.get(t[0], 0) + 1
        self.q = [[] for _ in range(n)]
        self.central = []
        if policy == 'shared':
            self.central = order[::-1]
        elif policy in ('equal', 'steal', 'steal_weighted', 'plan'):
            speed = np.array([macs_per_ns(k, 16, ratio) for k in kinds])
            if policy in ('equal', 'steal'):
                speed = np.ones(n)
            if policy == 'plan':
                speed = speed * np.where(np.array(kinds) == 'n', 1 + err, 1 - err)
            # Stealing: a second-stage task is pushed by the worker that makes it ready.
            self.spawn = {}
            if policy.startswith('steal'):
                for i in order:
                    if tasks[i][1] == 2:
                        self.spawn.setdefault(tasks[i][0], []).append(i)
            for stage in (1, 2):
                if stage == 2 and self.spawn:
                    break
                load = np.zeros(n)
                for i in order:
                    if max(tasks[i][1], 1) == stage:
                        c = int(np.argmin((load + tasks[i][3]) / speed))
                        load[c] += tasks[i][3]
                        self.q[c].append(i)
            self.q = [q[::-1] for q in self.q]
        elif policy == 'class_queues':          # one queue per processor, steal across when empty
            sp = [sum(macs_per_ns(k, 16, ratio) for k in kinds if k == c) for c in 'nw']
            self.cq = {'n': [], 'w': []}
            for stage in (1, 2):
                load = {'n': 0, 'w': 0}
                for i in order:
                    if max(tasks[i][1], 1) == stage:
                        c = min('nw', key=lambda c: (load[c] + tasks[i][3]) / sp['nw'.index(c)])
                        load[c] += tasks[i][3]
                        self.cq[c].append(i)
            self.cq = {k: v[::-1] for k, v in self.cq.items()}
        self.steals = 0

    def claim(self, w):
        """-> (task index or None, cost in ns)"""
        if self.policy == 'shared':
            return (self.central.pop(), CLAIM) if self.central else (None, 0)
        if self.policy == 'class_queues':
            k = self.kinds[w]
            if self.cq[k]:
                return self.cq[k].pop(), CLAIM
            o = 'w' if k == 'n' else 'n'
            if self.cq[o]:
                self.steals += 1
                return self.cq[o].pop(0), STEAL
            return None, 0
        if self.q[w]:
            return self.q[w].pop(), CLAIM * .5
        if self.policy.startswith('steal'):
            cost, live = 0, [i for i, q in enumerate(self.q) if q]
            while live:                         # random victims until one has work
                cost += STEAL
                v = int(self.rng.integers(len(self.q)))
                if self.q[v]:
                    self.steals += 1
                    return self.q[v].pop(0), cost
        return None, 0

    def run(self):
        n, now = len(self.kinds), 0.
        hold = [[] for _ in range(n)]           # claimed, in order: [task, bytes left, ready time]
        busy = [None] * n                       # (end, task)
        stream = [None] * n                     # bytes that a running task still fetches
        speed = {'kernel': lambda *a: macs_per_ns(*a, SPEED_DRAM), 'blocks': macs_per_ns_blocks}.get(self.memory, macs_per_ns)
        while True:
            for w in range(n):                  # claim ahead, start tasks that can start
                while len(hold[w]) + (busy[w] is not None) < 1 + self.ahead:
                    i, c = self.claim(w)
                    if i is None:
                        break
                    hold[w].append([i, float(self.tasks[i][4]), now + c])
                if busy[w] is None and hold[w]:
                    i, left, t0 = hold[w][0]
                    e, stage, tok, macs, _ = self.tasks[i]
                    if (left <= 1e-6 or self.in_kernel) and t0 <= now + 1e-9 and (stage != 2 or not self.left.get(e, 0)):
                        stream[w] = hold[w].pop(0)
                        busy[w] = (now + macs / speed(self.kinds[w], tok, self.ratio), i)
            if not any(hold) and not any(busy):
                return now
            act = []                            # one transfer at a time per worker
            for h in [[x] for x in stream if x] + (hold if not self.in_kernel else []):
                for x in h:
                    if x[1] > 1e-6:
                        if x[2] <= now + 1e-9:
                            act.append(x)
                        break
            act = sorted(act, key=lambda x: x[2])[:self.channels]   # oldest request first
            rate = min(self.cap, BW / len(act)) if act else 0
            nxt = [b[0] for b in busy if b and b[0] > now + 1e-9] + [x[2] for h in hold for x in h if x[2] > now + 1e-9]
            nxt += [now + x[1] / rate for x in act]
            if not nxt:
                raise RuntimeError('deadlock')
            t = min(nxt)
            for x in act:
                x[1] -= rate * (t - now)
            now = t
            for w in range(n):
                if busy[w] and busy[w][0] <= now + 1e-9 and stream[w][1] <= 1e-6:
                    e, stage = self.tasks[busy[w][1]][:2]
                    if stage == 1:
                        self.left[e] -= 1
                        if not self.left[e] and getattr(self, 'spawn', None):
                            self.q[w] = self.spawn[e][::-1] + self.q[w]
                    busy[w] = None


def bound(tasks, kinds, ratio, unique_bytes):
    """Best possible time: all cores always busy, or DRAM always busy with each weight once."""
    full = sum(t[3] for t in tasks)
    tok = sum(t[2] * t[3] for t in tasks) / full
    return max(full / sum(macs_per_ns(k, max(tok, 1), ratio) for k in kinds), unique_bytes / BW)


def study(n_tok, cfg, kinds, ratio=None, alpha=.75, trials=6, err=0., channels=99):
    r, by = [], []
    for s in range(trials):
        rng = np.random.default_rng(s)
        c = route(n_tok, alpha, rng)
        ref = make_tasks(c, 'panels', len(kinds))
        t = make_tasks(c, cfg[0], len(kinds))
        r.append(Sim(kinds, t, cfg[1], cfg[2], cfg[3], ratio, rng, err, channels).run() / bound(ref, kinds, ratio, sum(x[4] for x in ref)))
        by.append(sum(x[4] for x in t) / sum(x[4] for x in ref))
    return np.mean(r), np.mean(by)


if __name__ == '__main__':
    if len(sys.argv) > 2:
        CLAIM, STEAL = float(sys.argv[1]), float(sys.argv[2])
    K = ['n'] * 8 + ['w'] * 8
    N = (1, 8, 32, 128, 512)
    m = [route(128, .75, np.random.default_rng(s)) for s in range(20)]
    print('busiest expert / mean, 128 tokens:', round(np.mean([x.max() / x.mean() for x in m]), 1))
    print(f'claim {CLAIM} ns, steal attempt {STEAL} ns; time / best possible (weight bytes read / minimum)')
    print('\n1. Tiling, shared list, DMA one ahead'); print('tiling', *N, sep='\t')
    for t in ('expert', 'tokens', 'tokens+blocks', 'panels'):
        print(t, *['%.2f (%.1fx)' % study(n, (t, 'shared_mixed', 'dma', 1), K) for n in N], sep='\t')
    print('\n2. Transfers, panels, shared list'); print('memory', *N, sep='\t')
    for name, mem, a, ch in (('caches only', 'none', 0, 99), ('stride prefetch', 'stride', 0, 99), ('kernel prefetch', 'kernel', 0, 99), ('kernel, L1 blocks', 'blocks', 0, 99),
                             ('dma ahead 0', 'dma', 0, 99), ('dma ahead 1', 'dma', 1, 99), ('dma ahead 2', 'dma', 2, 99),
                             ('dma ahead 1, 4 channels', 'dma', 1, 4), ('dma ahead 1, 2 channels', 'dma', 1, 2)):
        print(name, *['%.2f' % study(n, ('panels', 'shared_mixed', mem, a), K, channels=ch)[0] for n in N], sep='\t')
    print('\n3. Scheduling, panels, DMA one ahead'); print('policy', *N, sep='\t')
    P3 = (('equal', 0), ('plan', 0), ('plan', .1), ('plan', .3), ('shared', 0), ('shared_mixed', 0), ('steal', 0), ('steal_mixed', 0), ('class_queues', 0), ('class_queues_mixed', 0))
    for p, err in P3:
        print(p, err, *['%.2f' % study(n, ('panels', p, 'dma', 1), K, err=err)[0] for n in N], sep='\t')
    print('\n4. Scheduling by wide/narrow speed ratio, 128 tokens'); print('policy', .7, 1.4, 2.36, 3.8, sep='\t')
    for p, err in P3:
        print(p, err, *['%.2f' % study(128, ('panels', p, 'dma', 1), K, r, err=err)[0] for r in (.7, 1.4, None, 3.8)], sep='\t')
    print('\n5. Weight block size, shared list, DMA one ahead'); print('block', *N, sep='\t')
    for f in (.25, .5, 1, 2, 4):
        print(f'{128 * f:.0f} kB', *['%.2f' % study(n, (f'panels{f}', 'shared_mixed', 'dma', 1), K, trials=4)[0] for n in N], sep='\t')
    BW /= 4
    print('\n6. Tiling with a quarter of the DRAM bandwidth'); print('tiling', *N, sep='\t')
    for t in ('tokens+blocks', 'panels'):
        print(t, *['%.2f' % study(n, (t, 'shared_mixed', 'dma', 1), K)[0] for n in N], sep='\t')
