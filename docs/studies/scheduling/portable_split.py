"""Does one schedule without system numbers suit very different systems? Uses layer_model.py.

Cuts weight panels by depth, either into a fixed number of parts or until a task is at most a
given share of the work that each core gets on average ("share"). Same layer and shared list
everywhere. Speeds of VLEN 256 and 1024 cores are the measured ones. Assumptions: a matrix unit
is 8 times as fast as VLEN 1024, memory speeds, 80 ns to take a task on any system, and 4
multiply-adds of time for each int32 sum that is added again after a cut. Prints time / best
possible and, in brackets, the number of tasks.
"""
import math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import layer_model as model

for table in (model.SPEED, model.SPEED_BLOCKS):
    table['m'] = tuple(8 * v for v in table['w'])
model.SPEED_LATER['m'] = 8 * model.SPEED_LATER['w']

SYSTEMS = {                                    # cores, bytes/ns of memory
    '1 narrow': ('n', 11), '1 narrow + 1 wide': ('nw', 11), '8 equal': ('n' * 8, 20),
    '8 + 8': ('n' * 8 + 'w' * 8, 11), '14 narrow + 2 matrix': ('n' * 14 + 'mm', 50),
    '64 wide, little bandwidth': ('w' * 64, 50), '128 mixed': ('nw' * 64, 250),
    '512 mixed, HBM': ('nw' * 256, 1000)}
CUTS = {'whole panels': lambda s: 1, 'always 4': lambda s: 4,
        'share 1/2': lambda s: math.ceil(s * 2), 'share 1/4': lambda s: math.ceil(s * 4),
        'share 1/8': lambda s: math.ceil(s * 8)}
MOST = 16                                      # parts of 64 to 128 rows


def make_tasks(counts, cores, cut):
    total = sum(counts) * 3 * model.D * model.H
    out = []
    for e, t in enumerate(counts):
        if not t:
            continue
        for stage, panels, size in ((1, 32, 131072), (2, 32, 65536)):
            n = min(MOST, max(1, cut(size * t * cores / total)))
            again = 4 * 64 * t if n > 1 else 0
            out += [(e, stage, t, size / n * t + again, size / n)] * (panels * n)
    return out


def run(job):
    system, tokens, cut = job
    kinds, model.BW = list(SYSTEMS[system][0]), float(SYSTEMS[system][1])
    counts = model.route(tokens, .75, np.random.default_rng(0))
    whole = make_tasks(counts, len(kinds), CUTS['whole panels'])
    macs = sum(t[3] for t in whole)
    mean = sum(t[2] * t[3] for t in whole) / macs
    best = max(macs / sum(model.macs_per_ns_blocks(k, mean, None) for k in kinds),
               sum(t[4] for t in whole) / model.BW)
    tasks = make_tasks(counts, len(kinds), CUTS[cut])
    if len(tasks) * len(kinds) > 1.2e7:
        return '- (%d)' % len(tasks)            # takes too long
    sim = model.Sim(kinds, tasks, 'shared_mixed', 'blocks', 0, None, np.random.default_rng(0))
    return '%.2f (%d)' % (sim.run() / best, len(tasks))


if __name__ == '__main__':
    jobs = [(s, t, c) for s in SYSTEMS for t in (1, 8, 128) for c in CUTS]
    print('system', 'tokens', *CUTS, sep='\t')
    with ProcessPoolExecutor() as pool:
        results = pool.map(run, jobs)
        for s in SYSTEMS:
            for t in (1, 8, 128):
                print(s, t, *[next(results) for _ in CUTS], sep='\t', flush=True)
