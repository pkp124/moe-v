"""Tries four load balancing ideas in policy_model.py. Prints time / best possible, averaged over
SEEDS random layers, or 30 tokens in table 4. Takes about a minute on 4 cores."""
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import layer_model as lm
import policy_model as pm

SEEDS = 4
SYSTEMS = {
    '1 core': lambda: pm.System([('n', 1, 0)], [11.]),
    '1 narrow + 1 wide': lambda: pm.System([('n', 1, 0), ('w', 1, 0)], [11.]),
    '8 equal': lambda: pm.System([('n', 8, 0)], [20.]),
    '8 + 8': lambda: pm.System([('n', 8, 0), ('w', 8, 0)], [11.]),
    '14 narrow + 2 matrix units': lambda: pm.System([('n', 14, 0), ('m', 2, 0)], [50.]),
    '128 mixed, 16 clusters': lambda: pm.System([('n', 8, 0), ('w', 8, 0)] * 8, [250.]),
    '2 sockets of 64, own memory': lambda: pm.System([('w', 8, 0)] * 8 + [('w', 8, 1)] * 8, [125.] * 2, 30.),
    '4 memories, 32 cores each': lambda: pm.System([('w', 8, d) for d in range(4) for _ in range(4)], [60.] * 4, 15.),
    '512 mixed, 64 clusters, HBM': lambda: pm.System([('n', 8, 0), ('w', 8, 0)] * 32, [1000.]),
}
WHOLE = lambda share, left: 1
SHARE = lambda share, left: share * 2                  # until share <= 1/2
LEFT = lambda share, left: left * 2                    # until share of what is left <= 1/2


def lists(cut, order, per=None, help_=None, by_home=False):
    def f(s, counts, seed):
        tasks = pm.make_tasks(counts, s, cut, order, len(s.memory))
        if per is None:
            return tasks, pm.one_list(s, tasks)
        return tasks, pm.divided(s, tasks, per, help_, by_home=by_home and len(s.memory) > 1, rng=np.random.default_rng(seed))
    return f


SIZES = OrderedDict([
    ('today: whole, mixed', lists(WHOLE, 'mixed')),
    ('always cut in 4', lists(lambda a, b: 4, 'mixed')),
    ('share <= 1/2, mixed', lists(SHARE, 'mixed')),
    ('share <= 1/2, largest first', lists(SHARE, 'largest')),
    ('share of rest <= 1/2, largest first', lists(LEFT, 'largest')),
    ('share of rest <= 1/2, mixed', lists(LEFT, 'mixed')),
])
HELP = OrderedDict([
    ('one list', lists(LEFT, 'mixed')),
    ('cluster lists, no help', lists(LEFT, 'mixed', 'cluster')),
    ('cluster lists, help any', lists(LEFT, 'mixed', 'cluster', 'any')),
    ('cluster lists, help nearest', lists(LEFT, 'mixed', 'cluster', 'nearest')),
    ('near weights, cluster lists', lists(LEFT, 'mixed', 'cluster', 'nearest', True)),
    ('near weights, a list for each memory', lists(LEFT, 'mixed', 'domain', 'nearest', True)),
])


def one(job):
    table, system, tokens, name = job
    s, out = SYSTEMS[system](), []
    for seed in range(SEEDS):
        counts = pm.route(tokens, seed)
        tasks, parts = {'1': SIZES, '2': HELP}[table][name](s, counts, seed)
        out.append(pm.run(s, tasks, parts) / pm.best(s, counts))
    return '%.2f' % np.mean(out)


def table(pool, number, title, policies):
    print(f'\n{number}. {title}\nsystem', 'tokens', *policies, sep='\t')
    jobs = [(number, s, t, p) for s in SYSTEMS for t in (1, 8, 128) for p in policies]
    results = pool.map(one, jobs)
    for s in SYSTEMS:
        for t in (1, 8, 128):
            print(s, t, *[next(results) for _ in policies], sep='\t', flush=True)


def speeds(job):
    """Six layers after each other. Weights come from the table, or from the layers before."""
    system, slow, tokens, (per, help_, measured) = job
    out = []
    for seed in range(SEEDS):
        s = SYSTEMS[system]()
        for w in range(0, s.cores, 4):
            s.slow[w] = slow
        weight = np.array([s.table(w) for w in range(s.cores)])
        for layer in range(6):
            counts = pm.route(tokens, 100 * seed + layer)
            tasks = pm.make_tasks(counts, s, LEFT, 'mixed')
            parts = pm.divided(s, tasks, per, help_, weight) if per else pm.one_list(s, tasks)
            log = [[0., 1e-9] for _ in range(s.cores)]
            time = pm.run(s, tasks, parts, log=log)
            if layer:
                out.append(time / pm.best(s, counts))
            if measured:
                now = np.array([m / t for m, t in log])
                now[now == 0] = weight[now == 0]
                weight = now if layer == 0 else (weight + now) / 2
    return '%.2f' % np.mean(out)


SPEEDS = OrderedDict([
    ('one list', (None, None, False)),
    ('core lists, speeds from table', ('core', None, False)),
    ('core lists, measured', ('core', None, True)),
    ('core lists with help, table', ('core', 'nearest', False)),
    ('core lists with help, measured', ('core', 'nearest', True)),
])


def sticky(job):
    """One token at a time through 4 layers. Each cluster keeps what it used last."""
    fraction, policy = job
    s = pm.System([('w', 8, 0)] * 8, [125.])
    layers, model = 4, 4 * lm.E * 3 * lm.D * lm.H
    room = fraction * model / len(s.clusters)
    kept, used = [OrderedDict() for _ in s.clusters], [0.] * len(s.clusters)
    hits, total, times = 0, 0, []
    for token in range(60):
        for layer in range(layers):
            tasks = pm.make_tasks(pm.route_layer(1, token, layer), s, WHOLE, 'mixed')
            if policy == 'one list':
                parts = pm.one_list(s, tasks)
            else:
                queues = [deque() for _ in range(2 * len(s.clusters))]
                for i, t in enumerate(tasks):
                    place = t.expert if policy == 'sticky experts' else t.expert + t.key[2] + 3 * t.stage
                    queues[place % len(s.clusters) + len(s.clusters) * (t.stage - 1)].append(i)
                _, tries = pm.divided(s, tasks, 'cluster', 'nearest')
                parts = queues, tries

            def cached(w, t):
                nonlocal hits, total
                c, key = s.cluster[w], (layer, t.key)
                hit = key in kept[c]
                if hit:
                    kept[c].move_to_end(key)
                elif t.bytes <= room:
                    kept[c][key] = t.bytes
                    used[c] += t.bytes
                    while used[c] > room:
                        used[c] -= kept[c].popitem(last=False)[1]
                if token >= 30:
                    hits, total = hits + hit, total + 1
                return hit
            time = pm.run(s, tasks, parts, cached=cached)
            if token >= 30:
                times.append(time)
    return np.mean(times), hits / total


if __name__ == '__main__':
    with ProcessPoolExecutor() as pool:
        table(pool, '1', 'Size and order of tasks, one list', SIZES)
        table(pool, '2', 'Lists for clusters, and whom to help', HELP)
        print('\n3. Speeds from the table or measured\nsystem', 'every 4th core', 'tokens', *SPEEDS, sep='\t')
        rows = [(s, slow, t) for s in ('8 + 8', '128 mixed, 16 clusters') for slow in (1., .5) for t in (1, 8, 128)]
        results = pool.map(speeds, [(*r, p) for r in rows for p in SPEEDS.values()])
        for s, slow, t in rows:
            print(s, 'as in table' if slow == 1 else 'half speed', t, *[next(results) for _ in SPEEDS], sep='\t', flush=True)
        names = 'one list', 'sticky experts', 'sticky panels'
        print('\n4. One token, 8 clusters of 8. Time / time without reuse (weights found in fast memory)')
        print('fast memory / all weights', *names, sep='\t')
        rows = (.01, .05, .1, .2, .5, 1.)
        results = pool.map(sticky, [(f, n) for f in (0., *rows) for n in names])
        base = next(results)[0]
        next(results), next(results)
        for f in rows:
            print(f, *['%.2f (%.0f%%)' % (r[0] / base, 100 * r[1]) for r in (next(results) for _ in names)], sep='\t', flush=True)
