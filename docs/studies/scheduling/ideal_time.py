"""The best possible times for the runs of schedules.c, in million cycles.

Draws the same experts as schedules.c, and uses the bound of layer_model.py with speeds
from kernel_speed.c on gem5 and the bandwidth from dram_speed.c.
"""
import layer_model as model

model.BW = 11.2
model.SPEED = {'n': (4.77, 3.73), 'w': (10.91, 5.49)}


def experts(tokens, seed):
    """Tokens for each expert, most popular expert first."""
    def draw(below):
        nonlocal seed
        seed = (seed * 6364136223846793005 + 1442695040888963407) % 2**64
        return (seed >> 32) % below

    share = [round(65536 / (e + 1) ** .75) for e in range(model.E)]
    for e in range(model.E - 1, 0, -1):      # schedules.c mixes the numbers of the experts
        draw(e + 1)
    counts = [0] * model.E
    for _ in range(tokens):
        chosen = set()
        while len(chosen) < model.TOPK:
            at, e = draw(sum(share)), 0
            while at >= share[e]:
                at -= share[e]
                e += 1
            chosen.add(e)
        for e in chosen:
            counts[e] += 1
    return counts


if __name__ == '__main__':
    print('cores', 'tokens', 'seed', 'busiest / mean', 'compute', 'DRAM', 'ideal', sep='\t')
    for cores, runs in ((8, ((1, 1), (32, 1), (32, 2), (128, 1), (128, 2))), (4, ((1, 1),)), (2, ((1, 1), (128, 1))), (1, ((1, 1),))):
        kinds = ['n'] * cores + ['w'] * cores
        for tokens, seed in runs:
            counts = experts(tokens, seed)
            tasks = model.make_tasks(counts, 'panels', len(kinds))
            size = sum(t[4] for t in tasks)
            compute, dram = model.bound(tasks, kinds, None, 0), size / model.BW
            print(f'{cores} + {cores}', tokens, seed, round(max(counts) * model.E / sum(counts), 1),
                  *(f'{v / 1e6:.2f}' for v in (compute, dram, max(compute, dram))), sep='\t')
