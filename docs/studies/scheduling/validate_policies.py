"""Two checks for policy_model.py. Takes about a minute on 4 cores.

1. Does it rank schedules like gem5 did? The seven of ADR 0013 on 8 + 8 cores, with the same
   random experts as schedules.c. Times are divided by those of the shared list in mixed order.
2. How good is the default? Compares it with SAMPLES random policies on each system.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import ideal_time
import layer_model as lm
import policy_model as pm
from policies import LEFT, SYSTEMS, WHOLE

lm.SPEED = {**lm.SPEED, 'n': (4.79, 3.74), 'w': (11.28, 5.51)}     # ideal_time.py replaces them
SAMPLES, SEEDS, TOKENS = 60, 2, (1, 8, 128)
GEM5 = {                                                # million cycles with 1, 32, 128 tokens
    'shared, mixed': (4.58, 36.7, 70.9), 'shared, largest first': (4.64, 38.3, 74.3),
    'two ends': (4.61, 36.4, 68.9), 'own list, then help': (4.63, 37.6, 73.3),
    'planned split': (5.75, 47.9, 94.7), 'same work': (4.58, 46.1, 134.6),
    'same experts': (7.67, 60.2, None)}


def experts(tokens, seed=1):
    """Like ideal_time.experts(), but in the order of the experts' numbers."""
    state, number = seed, list(range(lm.E))
    for e in range(lm.E - 1, 0, -1):
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        other = (state >> 32) % (e + 1)
        number[e], number[other] = number[other], number[e]
    counts = [0] * lm.E
    for n, c in zip(number, ideal_time.experts(tokens, seed)):
        counts[n] = c
    return counts


def mix(queue):
    q = list(queue)
    return deque(q[i // 2] if i % 2 == 0 else q[len(q) - 1 - i // 2] for i in range(len(q)))


def study(job):
    name, tokens = job
    s = pm.System([('n', 8, 0), ('w', 8, 0)], [11.])
    counts = experts(tokens)
    tasks = pm.make_tasks(counts, s, WHOLE, 'mixed' if name == 'shared, mixed' else 'largest')
    back = ()
    if name.startswith('shared'):
        parts = pm.one_list(s, tasks)
    elif name == 'two ends':
        parts = [deque(i for i, t in enumerate(tasks) if t.stage == k) for k in (1, 2)], {w: [0, 1] for w in range(16)}
        back = set(range(8))
    else:
        weight = np.ones(16) if name == 'same work' else None
        queues, tries = pm.divided(s, tasks, 'core', 'nearest' if 'help' in name else None, weight)
        if name == 'same experts':
            used = [e for e, c in enumerate(counts) if c]
            queues = [deque(i for i, t in enumerate(tasks) if t.stage == k and used.index(t.expert) % 16 == w) for k in (1, 2) for w in range(16)]
        parts = [mix(q) for q in queues], tries
    return pm.run(s, tasks, parts, from_back=back)


def draw(rng):
    """A random policy: cut, classes, prefer and take. Limits are left out, as they only slow down."""
    return dict(cut=rng.choice(['whole', 'share', 'left']), size=float(rng.choice([.125, .25, .5, 1, 2])),
                order=str(rng.choice(['mixed', 'largest'])), per=rng.choice([None, 'domain', 'cluster', 'core']),
                help_='nearest' if rng.random() < .75 else None, near=bool(rng.random() < .5),
                ends=bool(rng.random() < .25))


def apply(policy, s, counts):
    size = policy['size']
    cut = {'whole': WHOLE, 'share': lambda a, b: a / size, 'left': lambda a, b: b / size}[policy['cut']]
    tasks = pm.make_tasks(counts, s, cut, 'largest' if policy['ends'] else policy['order'], len(s.memory))
    back = {w for w in range(s.cores) if s.table(w) < max(map(s.table, range(s.cores)))} if policy['ends'] else ()
    if policy['per'] is None:
        parts = [deque(i for i, t in enumerate(tasks) if t.stage == k) for k in (1, 2)], {w: [0, 1] for w in range(s.cores)}
        parts[1]['cluster'] = {0: -1, 1: -1} if len(s.clusters) > 1 else {}
    else:
        parts = pm.divided(s, tasks, policy['per'], policy['help_'], by_home=policy['near'] and len(s.memory) > 1)
    return pm.run(s, tasks, parts, from_back=back)


DEFAULT = dict(cut='left', size=.5, order='mixed', per='domain', help_='nearest', near=True, ends=False)
TODAY = dict(DEFAULT, cut='whole', per=None)


def search(job):
    system, tokens, number = job
    policy = TODAY if number == -2 else DEFAULT if number == -1 else draw(np.random.default_rng(number))
    s, out = SYSTEMS[system](), []
    for seed in range(SEEDS):
        counts = pm.route(tokens, seed)
        out.append(apply(policy, s, counts) / pm.best(s, counts))
    return float(np.mean(out)), policy


def text(p):
    cut = 'whole' if p['cut'] == 'whole' else f"{p['cut']} <= {p['size']:g}"
    return ', '.join([cut, 'two ends' if p['ends'] else p['order'], f"per {p['per'] or 'system'}",
                      'help' if p['help_'] else 'no help'] + ['near weights'] * p['near'])


if __name__ == '__main__':
    with ProcessPoolExecutor() as pool:
        print('1. Time / shared list in mixed order: gem5, model')
        print('schedule', '1 token', '32 tokens', '128 tokens', sep='\t')
        times = iter(pool.map(study, [(n, t) for n in GEM5 for t in (1, 32, 128)]))
        rows = {n: [next(times) for _ in range(3)] for n in GEM5}
        first = 'shared, mixed'
        for n in GEM5:
            print(n, *['%s, %.2f' % ('%.2f' % (g / GEM5[first][i]) if g else '-', rows[n][i] / rows[first][i]) for i, g in enumerate(GEM5[n])], sep='\t')
        print('\n2. Time / best possible, and the share of random policies that are worse than the default')
        print('system', 'tokens', 'today', 'default', 'best random', 'worst random', 'worse than default', 'best random policy', sep='\t')
        jobs = [(s, t, i) for s in SYSTEMS for t in TOKENS for i in range(-2, SAMPLES)]
        results = pool.map(search, jobs, chunksize=4)
        for s in SYSTEMS:
            for t in TOKENS:
                today, default, *others = [next(results) for _ in range(SAMPLES + 2)]
                values = [v for v, _ in others]
                best = min(others, key=lambda x: x[0])
                print(s, t, *['%.2f' % v for v in (today[0], default[0], best[0], max(values))],
                      '%.0f%%' % (100 * np.mean([v > default[0] + .005 for v in values])), text(best[1]), sep='\t', flush=True)
