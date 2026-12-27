"""Replay frozen directions and decisions; B never enters selection."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import aggregate, read
from l116_moves import geometry
from l117_null import placebos
from l117_run import config
from l117_steps import BLOCKS, SEEDS, validate

TESTS = [('fit', name) for name in
         ('frozen', 'full', 'half', 'a1', 'shuffled', 'joint', 'dose', 'reverse', 'rule')]
TESTS += [('gate_full', 'gate'), ('gate_half', 'half_gate'),
          ('fit', 'gate_full'), ('fit', 'gate_half'), ('rejected_back', 'rejected_forward'),
          ('rejected_back', 'frozen'), ('rejected_forward', 'frozen'),
          ('raw', 'frozen'), ('full', 'frozen'), ('half', 'frozen'),
          ('rule', 'frozen'), ('rule', 'rule_null'), ('relaxed', 'frozen'),
          ('relaxed', 'relaxed_null'), ('relaxed', 'relaxed_a1'), ('relaxed', 'relaxed_shuffled')]


def verified():
    rec = receipt('selection')
    check(config() == receipt('lock') and rec['lock'] == digest(OUT / 'lock.json'), 'Lock drift')
    for name, sha in rec['files'].items():
        check(digest(OUT / name) == sha, name)
    return read(OUT / 'fixed.npz')


def replay(f, d, cap, grid):
    ix = d['ix']
    where = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][where]
    q = f['q']
    up, down, size = d['up'], d['down'], d['size']
    validate(q, cap, grid, (up, down, size))
    x = f['x'][where] / q[row]
    lex = f['alpha'] * f['lex'][ix].ravel()
    i = np.arange(len(q))
    results = []
    for k in (0, 1, 2, -2, -1):
        w = q.copy()
        w[i, up] += size * k / 2
        w[i, down] -= size * k / 2
        check(np.array_equal(w, w.astype('f2')), 'Off grid')
        s = np.einsum('ij,ij->i', w[row], x) + lex
        if not k:
            old = (f['sem'][ix] + f['alpha'] * f['lex'][ix]).ravel()
            check(np.array_equal(s > 0., old > 0.) and np.allclose(s, old, atol=2.e-6), 'Base drift')
        results.append(s > 0.)
    hits = np.column_stack(results)
    eligible = d['eligible']
    fit, a1, shuffled = d['choice'].T
    relaxed, ra, rs = d['relaxed'].T
    active = fit > 0
    reject = (eligible & ~active).astype(int)
    arms = dict(frozen=np.zeros(len(q), int), full=2 * eligible, half=eligible.astype(int),
                raw=2 * (size > 0), fit=fit, a1=a1, shuffled=shuffled, rule=d['rule'],
                relaxed=relaxed, relaxed_a1=ra, relaxed_shuffled=rs,
                gate_full=2 * active, gate_half=active.astype(int), reverse=-fit,
                rejected_forward=reject, rejected_back=-reject)
    wins = {}
    for key, step in arms.items():
        side = hits[np.arange(len(row)), step[row]]
        wins[key] = side.reshape(-1, 2).all(1).astype(float)
    counts = {}
    for name, step in [('fit', fit), ('rule', d['rule']), ('relaxed', relaxed)]:
        controls = placebos(hits[:, :3], row, size, eligible, step)
        for tag, (expected, mixed) in controls.items():
            if name == 'fit' or tag == 'joint':
                key = tag if name == 'fit' else name + '_null'
                wins[key] = expected
                counts['mixed_' + key] = mixed
        counts[name + '_exposure'] = np.bincount(step[row], minlength=3)
        counts[name + '_mass'] = (size[row] * step[row]).sum() / 2
    counts.update(no_direction=(size[row] == 0.).sum(),
                  no_evidence=((size[row] > 0.) & (d['n'][row] == 0)).sum(),
                  eligible=eligible[row].sum(), crossing=d['cross'][row].sum(),
                  valid=d['valid'].sum(), changed=d['changed'].sum(),
                  small_train=(d['changed'] & (f['block'] != 0)).sum())
    return dict(group=f['g'][ix], ix=ix, **wins), counts


def decisions(stats):
    comp = stats['comparisons']
    pooled = stats['pooled']
    keys = ['frozen', 'full', 'half', 'joint', 'a1', 'shuffled']
    return dict(gain=comp['fit:frozen']['mean'] >= .0025,
                controls=all(comp['fit:' + name]['ci'][0] > 0. for name in keys),
                pooled=all(pooled['fit'] > pooled[k] for k in ('frozen', 'joint')),
                repeat=sum(r['fit'] > r['joint'] for r in stats['repeats']) >= 6,
                gate=comp['gate_full:gate']['ci'][0] > 0. and pooled['gate_full'] > pooled['gate'],
                dose=comp['fit:dose']['ci'][0] > 0. and pooled['fit'] > pooled['dose'])


def main():
    check(not (OUT / 'report.json').exists(), 'Already evaluated')
    f = verified()
    cap = geometry(f['q'])[0]
    grid = np.exp2(np.floor(np.log2(f['q'].max(1) * 1.25)) - 10)
    all_rows, counts = [], []
    for rep in range(len(SEEDS)):
        for k in range(len(BLOCKS)):
            path = OUT / f'steps-{rep * len(BLOCKS) + k}.npz'
            rows, c = replay(f, read(path), cap, grid)
            rows['split'] = np.full(len(rows['ix']), rep * 3)
            all_rows.append(rows)
            counts.append(c)
        ix = np.concatenate([v['ix'] for v in all_rows[-len(BLOCKS):]])
        check(np.array_equal(np.sort(ix), np.arange(14987)), 'Incomplete B')
    panel = {k: np.concatenate([v[k] for v in all_rows]) for k in all_rows[0]}
    stats = aggregate(panel, TESTS, f['links'])
    stats['pooled'] = {k: float(panel[k].sum()) for k in stats['means']}
    stats['flips'] = {k: [float(np.maximum(panel[k] - panel['frozen'], 0.).sum()),
                          float(np.maximum(panel['frozen'] - panel[k], 0.).sum())]
                      for k in stats['means']}
    exposure = {k: np.sum([v[k] for v in counts], axis=0).tolist() for k in counts[0]}
    exposure['train_quantiles'] = np.percentile([v['small_train'] for v in counts],
                                               [0, 25, 50, 75, 100]).tolist()
    checks = decisions(stats)
    path = OUT / 'panel.npz'
    check(not path.exists(), 'Existing panel')
    np.savez_compressed(path, **panel)
    bind(OUT / 'report.json', dict(selection=digest(OUT / 'selection.json'), files={path.name: digest(path)},
                                   code=digest(Path(__file__)), null=digest(Path(__file__).with_name('l117_null.py')),
                                   stats=stats, checks=checks, advance=all(checks.values()), exposure=exposure))
    print(checks)


if __name__ == '__main__':
    main()
