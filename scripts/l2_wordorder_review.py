"""CPU review from locked artifacts, without any scoring model."""

import json

import numpy as np

from l1_encode import check, digest
from l2_supply_run import ROOT, load, run


def one(y, scores):
    gains = np.array([0., .01, .1, 1.])[y]
    discount = [1 / np.log2(i + 2) if i < 10 else 0. for i in range(len(y))]
    ideal = sum(a * b for a, b in zip(sorted(gains, reverse=True), discount, strict=True))
    groups = {}
    for i, j in enumerate(np.argsort(-scores, kind='stable')):
        groups.setdefault(scores[j], []).append(discount[i])
    total = sum(gains[i] * (sum(groups[v]) / len(groups[v])) for i, v in enumerate(scores))
    i, j = np.triu_indices(len(y), 1)
    preference = np.sign(y[i].astype(int) - y[j].astype(int))
    concordance = preference * np.sign(scores[i] - scores[j])
    nonzero = preference != 0
    accuracy = (1 + concordance[nonzero].mean()) / 2 if nonzero.any() else np.nan
    return total / ideal if ideal else 0., accuracy


def contrasts(rows):
    effect = rows['teacher'] - rows['teacher_rev']
    diffs = {'teacher_sensitivity': effect}
    for name in ('blank', 'lexical', 'english', 'multi'):
        diffs['vs_' + name] = rows['teacher'] - rows[name]
    for name in ('english', 'multi'):
        v = rows[name] - rows[name + '_rev']
        diffs[name + '_sensitivity'] = v
        diffs[name + '_interaction'] = effect - v
        diffs['reversed_vs_' + name] = rows['teacher_rev'] - rows[name + '_rev']
    return diffs


def verify(rows, index, expected):
    mask = np.isfinite(rows['teacher'][:, index])
    a = {k: v[mask, index] for k, v in rows.items()}
    check(all(np.isfinite(x).all() for x in a.values()), 'Coverage')
    rng = np.random.default_rng(23801)
    draws = rng.integers(mask.sum(), size=(4096, int(mask.sum())))
    differences = contrasts(a)
    check(expected.keys() == differences.keys(), 'Missing contrast')
    for k, v in differences.items():
        ci = np.percentile(v[draws].mean(1), [2.5, 97.5])
        check(abs(expected[k]['mean'] - v.mean()) < 1.e-9, 'Mean ' + k)
        check(np.allclose(ci, expected[k]['ci'], rtol=0., atol=1.e-9), 'Bootstrap ' + k)
    return dict(count=int(mask.sum()), intervals=len(differences))


def evidence(folder, r):
    for n in ('32', '256', '2048'):
        check(digest(folder / (n + '.npz')) == r['panels'][n], 'Snapshot ' + n)
    with np.load(folder / '2048.npz', allow_pickle=False) as src:
        z = dict(src)
    for n in (32, 256):
        with np.load(folder / f'{n}.npz', allow_pickle=False) as prev:
            check(set(prev.files) == set(z), 'Snapshot keys')
            for k in prev.files:
                check(np.array_equal(z[k][:len(prev[k])], prev[k]), 'Snapshot ' + k)
    sizes, grades = z.pop('sizes'), z.pop('grade')
    parent = ROOT / 'results/j3701'
    source = load(parent / 'receipt.json', r['grades'])
    s = load(parent / 'grades.json', source['grades'])[1024:3072]
    check(np.array_equal(sizes, [len(g) for g in s]), 'Sizes')
    check(np.array_equal(grades, ['ICSE'.index(g) for label in s for g in label]), 'Labels')
    check(len(grades) == r['titles'] and len(sizes) == r['queries'] == 2048, 'Roster')
    return z, sizes, grades


def review(out):
    folder = ROOT / 'results/w3801'
    check(not (folder / 'failure.json').exists(), 'Incomplete parent')
    sha = json.loads((folder / 'done.json').read_text())['receipt']
    r = load(folder / 'receipt.json', sha)
    lock = load(folder / 'lock.json', r['lock'])
    check(lock['code'] == r['code'] and r['stage'] == 'L2.38a', 'Lock')
    for name, value in r['code'].items():
        check(digest(ROOT / 'code/w3801' / name) == value, 'Source ' + name)
    z, sizes, grades = evidence(folder, r)
    rows = {}
    for name, p in z.items():
        a = np.array([one(grades[j - n:j], p[j - n:j])
                      for j, n in zip(sizes.cumsum(), sizes, strict=True)])
        check(abs(a[:, 0].mean() - r['scores'][name]['ndcg']) < 1.e-9, 'nDCG')
        check(abs(np.nanmean(a[:, 1]) - r['scores'][name]['strict']) < 1.e-9, 'Pairs')
        rows[name] = a
    ndcg = verify(rows, 0, r['changes'])
    strict = verify(rows, 1, r['strict_changes'])
    check(len(rows) == 12 and strict['count'] == r['informative'], 'Size')
    return dict(parent=sha, bootstrap_seed=23801, summary=dict(
        ndcg=ndcg, strict=strict, arms=len(rows), titles=len(grades)))


if __name__ == '__main__':
    run('L2.38a-review', review)
