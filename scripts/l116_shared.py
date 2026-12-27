"""Can one grid move preserve every dual success for a query in a B fold?"""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l114_score import read
from l116_frontier import best_single
from l116_matched import NAMES, RUN
from l116_moves import geometry
from l116_run import BLOCKS, SEEDS
from l116_score import verified

EPS = 1.e-12


def shared(x, gap, cap, amount, grid):
    """One direction, one amount, every margin above EPS. B oracle only."""
    need = gap <= EPS
    if not need.any():
        return True
    avail = np.minimum(cap, amount)
    up, down = np.nonzero(np.minimum(avail[:, None], avail) >= grid)
    if not len(up):
        return False
    limits = np.minimum(avail[up], avail[down]) / grid
    steps = np.ones_like(limits)
    # The first grid point meeting all lower bounds is the best chance
    # to respect upper bounds on comparisons already won.
    for row, margin in zip(x[need], gap[need]):
        rate = grid * (row[up] - row[down])
        low = np.divide(EPS - margin, rate, out=np.full_like(rate, np.inf), where=rate > 0.)
        steps = np.maximum(steps, np.floor(low) + 1.)
    legal = steps <= limits
    up, down, steps = up[legal], down[legal], steps[legal]
    for row, margin in zip(x, gap):
        keep = margin + (row[up] - row[down]) * (steps * grid) > EPS
        up, down, steps = up[keep], down[keep], steps[keep]
        if not len(steps):
            return False
    return True


def audit(f, cap, block, moves, policy):
    ix = block['ix'][block[policy]]
    where = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][where]
    w = f['q'][row]
    x = f['x'][where] / w
    gap = np.einsum('ij,ij->i', w, x) + f['alpha'] * f['lex'][ix].ravel()
    check((abs(gap) > EPS).all(), 'Borderline baseline')
    delta = moves[:, NAMES.index(policy)]
    changed = gap + np.einsum('ij,ij->i', delta[row], x)
    check((changed > EPS).all(), 'Borderline joint win')
    amounts = abs(delta).sum(1) / 2.
    needed = np.unique(row[gap < 0.])
    singles, conflict, feasible = [], [], []
    for j in needed:
        subset = row == j
        diff, margin = x[subset], gap[subset]
        grid = 2. ** (np.floor(np.log2(1.25 * f['q'][j].max())) - 10.)
        budget = amounts[j]
        caps = np.broadcast_to(cap[j], diff.shape)
        gain = best_single(diff, caps, np.full(len(diff), budget))
        if np.any(margin + gain <= EPS):
            singles.append(j)
        elif not shared(diff, margin, cap[j], budget, grid):
            conflict.append(j)
        else:
            feasible.append(j)
    return dict(exposed=np.unique(row), needed=needed, single=np.array(singles, int),
                conflict=np.array(conflict, int), feasible=np.array(feasible, int))


def main():
    dest = RUN / 'shared.json'
    check(not dest.exists(), 'Existing audit')
    f = verified()
    cap = geometry(f['q'])[0]
    report = json.loads((RUN / 'report.json').read_text())
    lock = RUN / 'selection.json'
    check(digest(lock) == report['selection'], 'Selection drift')
    files = json.loads(lock.read_text())['files']
    n = len(SEEDS) * len(BLOCKS)
    result = {}
    for start, label in enumerate(('original', 'fresh')):
        name = label + '.npz'
        check(digest(RUN / name) == report['files'][name], 'Result drift')
        rows = read(RUN / name)
        records = {k: [] for k in ('small', 'common', 'both')}
        offset = 0
        for i in range(start * n, (start + 1) * n):
            key = f'moves-{i}.npz'
            check(digest(RUN / key) == files[key], 'Movement drift')
            data = read(RUN / key)
            end = offset + len(data['ix'])
            block = {k: x[offset:end] for k, x in rows.items()}
            check(np.array_equal(block['ix'], data['ix']), 'Order')
            delta = data['delta'].astype('d')
            for k, v in records.items():
                v.append(audit(f, cap, block, delta, k))
            offset = end
        check(offset == len(rows['ix']), 'Coverage')
        result[label] = {}
        for k, v in records.items():
            counts = {}
            for name in v[0]:
                ids = np.concatenate([r[name] for r in v])
                counts[name] = dict(folds=len(ids), unique=len(np.unique(ids)))
            result[label][k] = counts
        print(label, result[label])
    bind(dest, dict(panels=result, report=digest(RUN / 'report.json'), code=digest(Path(__file__)),
                    frontier=digest(Path(__file__).with_name('l116_frontier.py'))))


if __name__ == '__main__':
    main()
