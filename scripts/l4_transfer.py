"""L4.21: restore isolated action effects in each original question frame."""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_prior_bank import walk
from l4_run import check, save
from l4_swap import EPS, PANELS, ROLES, SEEDS, enumerate_one, inputs, panel


def frames(rows, q):
    half = len(rows) // 2
    check(half % 2 == 0 and rows[:half] == rows[half:] and
          all(len(a) == len(rows) for a in q.values()), 'Frame pairing')
    for i in range(0, half, 2):
        a, b = rows[i:i + 2]
        check(a['group'] == b['group'] and (a['side'], b['side']) == (0, 1)
              and set(a['positive']) == set(b['negative'])
              and set(b['positive']) == set(a['negative']), 'Direction pairing')
    return [(rows[:half], {k: v[start:start+half] for k, v in q.items()})
            for start in (0, half)]


def net(m):
    return sum(m[k] for k in ROLES)


def useful(m):
    return ((m['own'] > EPS) & (net(m) > EPS) &
            (m['loss'] == 0) & (m['exits'] == 0))


def harmful(m):
    return ((m['own'] < -EPS) | (net(m) < -EPS) |
            (m['loss'] > 0) | (m['exits'] > 0))


def reconcile(a, b, ref):
    check(a.keys() == b.keys() == ref.keys(), 'Missing effect')
    for k, x in ref.items():
        check(np.allclose(a[k] + b[k], x, atol=EPS, rtol=0), f'Drift: {k}')


def main(out, name, pin):
    ref, meta = walk(name, pin, 'j62')
    t, unit, bank, latest = inputs(*meta['source'])
    stats = {}
    for label in PANELS:
        batch = frames(*panel(bank, latest, label))
        for seed in SEEDS:
            tag = f'{label}{seed}'
            parts = []
            for i, (rows, q) in enumerate(batch):
                m, _, _ = enumerate_one(rows, q, t, seed, unit)
                parts.append(m)
                np.savez(out / f'{tag}_{i}.npz', **m)
            reconcile(*parts, load(ref, tag))
            a, b = map(useful, parts)
            stats[tag] = dict(A=int(a.sum()), B=int(b.sum()),
                              both=int((a & b).sum()))
            print(tag, stats[tag], flush=True)
    save(out / 'summary.json', dict(source=[name, pin], stats=stats))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
