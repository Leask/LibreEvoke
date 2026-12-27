"""Paired mass controls and decomposition of two-action joint gains."""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import aggregate, read
from l116_matched import FRESH, NAMES, RUN, check_moves, config
from l116_moves import geometry
from l116_run import BLOCKS, SEEDS
from l116_score import verified


def replay(f, cap, d):
    ix = d['ix']
    q, delta = f['q'], d['delta'].astype('d')
    mass = check_moves(q, cap, f['limit'], delta)
    where = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][where]
    x = f['x'][where] / q[row]
    lex = f['alpha'] * f['lex'][ix].ravel()

    def wins(w):
        score = np.einsum('ij,ij->i', x, w[row]) + lex
        return (score > 0.).reshape(-1, 2).all(1)

    result = dict(group=f['g'][ix], ix=ix, frozen=wins(q))
    for n, name in enumerate(NAMES):
        result[name] = wins((q + delta[:, n]).astype('f2').astype('d'))
    result['interaction'] = (result['both'].astype(int) - result['first']
                             - result['second'] + result['frozen'])
    result['zero'] = np.zeros(len(ix))
    active = mass[row, 4] > 0.
    slots = [(cap[row[active]] >= mass[row[active], n, None]).sum(1) for n in (0, 7)]
    sparse = (delta[row[active], 2] != 0.).sum(1)
    trimmed = mass[row, 1] > mass[row, 7]
    data = dict(trimmed=int(trimmed.sum()),
                saturated=int((trimmed & (mass[row, 7] == mass[row, 0])).sum()),
                sides=len(row), added=int(active.sum()), reverted=int((sparse == 2).sum()),
                slots_first=int(slots[0].sum()), slots_common=int(slots[1].sum()),
                mass=mass[row].sum(0).tolist())
    return result, data


def comparisons(rows, links):
    tests = [('both', k) for k in ('first', 'large', 'reverse', 'random', 'frozen')]
    tests.extend([('small', 'first'), ('second', 'frozen'), ('interaction', 'zero'),
                  ('first', 'frozen'), ('large', 'first'), ('both', 'small'),
                  ('common', 'large'), ('both', 'common'), ('common', 'first')])
    stats = aggregate(rows, tests, links)
    stats['pooled'] = {k: int(rows[k].sum()) for k in stats['means']}
    _, code, count = np.unique(rows['group'], return_inverse=True, return_counts=True)
    sensitivity = {}
    for a, b in tests:
        delta = rows[a].astype(int) - rows[b].astype(int)
        per = np.bincount(code, weights=delta) / count
        sensitivity[a + ':' + b] = dict(
            up=int((per > 0.).sum()), down=int((per < 0.).sum()),
            better=int((delta > 0).sum()), worse=int((delta < 0).sum()),
            after_five=float(per[np.argsort(abs(per))[:-5]].mean()))
    stats['sensitivity'] = sensitivity
    return stats


def main():
    check(not (RUN / 'report.json').exists(), 'Already compared')
    f = verified()
    cap = geometry(f['q'])[0]
    rec = json.loads((RUN / 'selection.json').read_text())
    check(rec['lock'] == digest(RUN / 'lock.json'), 'Selection lock')
    check(config() == json.loads((RUN / 'lock.json').read_text()), 'Controls drift')
    for name, sha in rec['files'].items():
        check(digest(RUN / name) == sha, name)
    check(digest(OUT / 'joint.npz') == receipt('report')['files']['joint.npz'], 'Score drift')
    primary = read(OUT / 'joint.npz')
    files, stats, use = {}, {}, {}
    for label, start, seeds in [('original', 0, SEEDS), ('fresh', len(SEEDS), FRESH)]:
        results, parts = [], []
        for rep in range(len(seeds)):
            for k in range(len(BLOCKS)):
                i = (rep + start) * len(BLOCKS) + k
                row, data = replay(f, cap, read(RUN / f'moves-{i}.npz'))
                row['split'] = np.full(len(row['ix']), rep * 3)
                results.append(row)
                parts.append(data)
            ix = np.concatenate([r['ix'] for r in results[-len(BLOCKS):]])
            check(np.array_equal(np.sort(ix), np.arange(len(f['g']))), 'Coverage')
        rows = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
        if start == 0:
            for k, v in [('first', 'cap1'), ('both', 'cap2'), ('ix', 'ix'), ('frozen', 'frozen')]:
                check(np.array_equal(rows[k], primary[v]), 'Primary replay: ' + k)
        use[label] = {k: np.sum([p[k] for p in parts], axis=0).tolist() for k in parts[0]}
        stats[label] = comparisons(rows, f['links'])
        path = RUN / (label + '.npz')
        check(not path.exists(), 'Existing rows')
        np.savez_compressed(path, **rows)
        files[path.name] = digest(path)
    bind(RUN / 'report.json', dict(stats=stats, use=use, code=digest(Path(__file__)),
                                   selection=digest(RUN / 'selection.json'), files=files))
    print(stats['fresh']['comparisons']['common:large'])


if __name__ == '__main__':
    main()
