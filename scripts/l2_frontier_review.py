"""Verify a completed L2.42a run without importing its scoring implementation."""

import json
from pathlib import Path

import numpy as np

from l1_encode import check, digest
from l2_fiqa_run import ROOT, parent, run
from l2_marginal_run import SOURCE

POOL = '6d2918e42138f3f84e38d834d863016b246eaeff7d2a2f10a37d351e8b9a7839'
TEACHER = 't4201'


def tie_average(x, hit, total):
    idx = np.argsort(-x, kind='stable')
    x, hit = x[idx], hit[idx]
    gains = np.zeros(10)
    start = 0
    while start < min(10, len(x)):
        end = start + 1
        while end < len(x) and x[end] == x[start]:
            end += 1
        gains[start:min(end, 10)] = hit[start:end].mean()
        start = end
    weights = np.log2(np.arange(2, 12)) ** -1.
    return float((weights @ gains) / weights[:total].sum())


def verify_stats(z, rows, components):
    names = ('Anchor', 'All', 'Teacher', 'Blank')
    order = np.argsort(components, kind='stable')
    group = components[order]
    edges = np.r_[0, 1 + np.flatnonzero(group[:-1] != group[1:]), len(order)]
    size = np.diff(edges)
    check(len(size) == 3095 and len(rows) == 3096, 'Coverage')
    rng = np.random.default_rng(23901)
    ids = rng.integers(len(size), size=(4096, len(size)))
    den = size[ids].sum(1)
    passed = True
    for j, name in enumerate(names):
        np.testing.assert_allclose(rows[:, j].mean(), z['summary']['means'][name], atol=1.e-12, rtol=0.)
        if name == 'Teacher':
            continue
        diff = rows[order, 2] - rows[order, j]
        agg = np.add.reduceat(diff, edges[:-1])
        ci = np.percentile(agg[ids].sum(1) / den, [2.5, 97.5])
        ref = z['delta'][name]
        np.testing.assert_allclose(ci, ref['ci'], rtol=0., atol=1.e-12)
        check(abs(diff.mean() - ref['mean']) < 1.e-12, 'Difference')
        wins, losses = (diff > 1.e-8).sum(), (diff < -1.e-8).sum()
        check(wins == ref['gains'] and losses == ref['losses'], 'Win count')
        passed &= diff.mean() >= .005 and ci[0] > 0 and (name != 'Anchor' or wins > losses)
    check(bool(passed) == z['summary']['passed'], 'Decision')


def audit(out):
    pool, r = parent('f4201', POOL)
    done = ROOT / 'results' / TEACHER / 'done.json'
    pin = json.loads(done.read_text())['receipt']
    folder, t = parent(TEACHER, pin)
    check(t['pool'] == POOL and t['config']['source'] == r['source'] == SOURCE, 'Chain')
    for file, expected in t['code'].items():
        check(Path(file).name == file and digest(ROOT / 'code' / TEACHER / file) == expected, 'Code')
    check(json.loads((folder / 'teacher.json').read_text()) == t['config'], 'Configuration')
    with np.load(pool / 'pool.npz', allow_pickle=False) as z:
        data = dict(z)
    edges = np.r_[0, data['lengths'].cumsum()]
    blocks, lengths = [], []
    for lo in range(0, len(data['ids']), 32):
        end = min(lo + 32, len(data['ids']))
        mark = json.loads((folder / f'progress-{end:04d}.json').read_text())
        name = f'logits-{lo:04d}.npz'
        check(mark == dict(start=lo, end=end, sha=t['files'][name], name=name,
                           lock=t['files']['teacher.json']), 'Progress')
        with np.load(folder / name, allow_pickle=False) as shard:
            check(np.array_equal(shard['ids'], data['ids'][lo:end]), 'IDs')
            check(np.array_equal(shard['docs'], data['docs'][edges[lo]:edges[end]]), 'Candidates')
            blocks.append(shard['logits'])
            lengths.append(shard['lengths'])
    lens = np.concatenate(lengths)
    check(len(lens) == t['pairs'] and int((lens > 512).sum()) == t['truncated'], 'Truncation')
    x = np.column_stack((data['scores'], np.vstack(blocks)))
    check(len(x) == 42085 and x.shape[1] == 4 and np.isfinite(x).all(), 'Scores')
    rows = []
    for j, total in enumerate(data['total']):
        sl = slice(edges[j], edges[j + 1])
        rows.append([tie_average(col, data['relevant'][sl], total) for col in x[sl].T])
    scores = np.asarray(rows)
    np.testing.assert_allclose(scores[:, :2], data['baseline'], atol=1.e-12, rtol=0.)
    verify_stats(t, scores, data['components'])
    return dict(teacher=pin, pool=POOL, summary=dict(verified=True, queries=len(rows),
                shards=len(blocks), pairs=len(x), passed=t['summary']['passed']))


if __name__ == '__main__':
    run('L2.42a-review', audit)
