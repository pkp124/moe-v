"""Can one task per weight panel keep hundreds of cores busy? Uses layer_model.py.

One OLMoE layer, half VLEN 256 and half VLEN 1024 cores, one shared list in mixed order.
Memory gives 1000 bytes/ns, about one or two HBM stacks. This is an assumption, like 16 bytes/ns
for one core. Free here: taking tasks, distance to memory, adding partial sums, and everything
outside the tasks. Prints time / best possible, and the number of tasks.
"""
import numpy as np
import layer_model as model

model.BW, model.CLAIM = 1000., 0.
CUTS = (('whole panels', 1, 10**9), ('at most 16 tokens', 1, 16), ('depth in 4', 4, 10**9))


def make_tasks(counts, depth, most_tokens):
    out = []
    for e, t in enumerate(counts):
        parts = -(-t // most_tokens)
        for i in range(parts):
            tokens = t // parts + (i < t % parts)
            for stage, panels, size in ((1, 32, 131072), (2, 32, 65536)):
                out += [(e, stage, tokens, size / depth * tokens, size / depth)] * (panels * depth)
    return out


def best(tasks, kinds):
    macs = sum(t[3] for t in tasks)
    tokens = max(sum(t[2] * t[3] for t in tasks) / macs, 1)
    compute = macs / sum(model.macs_per_ns_blocks(k, tokens, None) for k in kinds)
    return max(compute, sum(t[4] for t in tasks) / model.BW)


if __name__ == '__main__':
    print('cores', 'tokens', *[c[0] for c in CUTS], sep='\t')
    for cores in (16, 128, 512):
        kinds = ['n'] * (cores // 2) + ['w'] * (cores // 2)
        for tokens in (1, 128):
            counts = model.route(tokens, .75, np.random.default_rng(0))
            row = []
            for _, depth, most in CUTS:
                tasks = make_tasks(counts, depth, most)
                sim = model.Sim(kinds, tasks, 'shared_mixed', 'blocks', 0, None, np.random.default_rng(0))
                row.append('%.2f (%d)' % (sim.run() / best(make_tasks(counts, 1, 10**9), kinds), len(tasks)))
            print(cores, tokens, *row, sep='\t', flush=True)
