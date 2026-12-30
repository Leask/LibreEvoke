"""Retrospective D192 switch benefits from immutable L2.72 FIT tables."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from l3_supply import require


PRIOR = 'docs/research-sae/reports/l2-72c-transfer.json'
PIN = 'c25fda671da44d9becd48401f4cb7eca27ec0a6214a0d29c5aa08f1a1942ab4d'
SOURCES = {'Antique': (1455, 1455, 32301), 'FiQA': (3096, 3095, 32302)}
NAMES = ('specificity', 'cheap', 'Window', 'Shuffle')
AXES = ('topics', 'work')
DRAWS = 4096


def digest(raw):
    return sha256(raw).hexdigest()


def checked(raw, name, parent):
    n, groups, _ = SOURCES[name]
    require(digest(raw) == parent['files'][name + '.npz'], 'Table digest')
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    require(len(arrays) == 26 and arrays['features'].shape == (n, 12)
            and np.isfinite(arrays['features']).all(), 'Feature layout')
    root = arrays['group']
    require(root.shape == (n,) and root.dtype == np.int64
            and len(np.unique(root)) == groups, 'Group count')
    for arm, ref in parent['domains'][name]['arms'].items():
        y, work = arrays[arm], arrays['work_' + arm]
        require(y.shape == (n, 2) and work.shape == (n,) and work.dtype == np.int64
                and y.min() >= 0 and y.max() <= 1 + 1e-12 and work.min() >= 0,
                'Metric layout')
        np.testing.assert_allclose(
            [*y.mean(axis=0), work.mean(), np.percentile(work, 95)],
            [ref[k] for k in ('ndcg', 'recall', 'mean', 'p95')], rtol=1e-13, atol=1e-12,
        )
        if 'actions' in ref:
            choice = arrays['choice_' + arm]
            require(choice.shape == (n,) and choice.dtype == np.int64
                    and np.all((choice >= -3) & (choice <= 3)), 'Choice range')
            np.testing.assert_array_equal(np.bincount(choice + 3, minlength=7), ref['actions'])
            np.testing.assert_array_equal(work, arrays['work_Cut'])
    cost = arrays['work_Lexical']
    np.testing.assert_array_equal(arrays['work_Full'], arrays['work_Semantic'] + cost)
    np.testing.assert_array_equal(arrays['Full'][cost == 0], arrays['Semantic'][cost == 0])
    signals = (-arrays['features'][:, 10], -cost, arrays['choice_Window'], arrays['choice_Shuffle'])
    return root, arrays['Semantic'], arrays['Full'], cost, np.stack(signals)


def ranks(score, cost):
    """Indices of each observation's exact tie block in descending order."""
    require(score.shape == cost.shape and score.ndim == 1 and np.isfinite(score).all()
            and np.isfinite(cost).all() and cost.min() >= 0 and cost.sum() > 0, 'Budget')
    ascending = np.sort(score)
    return (np.argsort(score, kind='stable')[::-1],
            len(cost) - np.searchsorted(ascending, score, side='right'),
            len(cost) - np.searchsorted(ascending, score, side='left'))


def integrate(order, cost, delta, counts):
    """One row per bootstrap draw. Count repeated topics both in cost and gain."""
    ids, start, stop = order
    prefix = np.zeros((len(counts), len(cost) + 1), dtype=np.float64)
    np.cumsum((counts * cost)[:, ids], axis=1, out=prefix[:, 1:])
    total = prefix[:, -1:]
    require(np.all(total > 0) and np.all(counts >= 0), 'Empty resampled budget')
    left, right = prefix[:, start], prefix[:, stop]
    centered = .5 - (left + right) / (2 * total)
    probabilities = np.divide(total * .5 - left, right - left,
                              out=np.zeros_like(left), where=right > left)
    np.clip(probabilities, 0., 1., out=probabilities)
    np.testing.assert_allclose((counts * probabilities) @ cost, total[:, 0] * .5, rtol=1e-12)
    size = counts.sum(axis=1, keepdims=True)
    return np.stack([(weights * counts) @ delta / size
                     for weights in (centered, probabilities - .5)], axis=1)


def direct(score, cost, delta):
    """Independent trapezoids in rank order, without midpoint weights."""
    order = np.argsort(-score, kind='stable')
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(score[order]))]
    sizes = np.add.reduceat(cost[order], starts)
    gains = np.add.reduceat(delta[order], starts, axis=0)
    require(np.all(gains[sizes == 0] == 0), 'Free gain')
    x = np.r_[0., sizes[sizes > 0].cumsum() / cost.sum()]
    y = np.vstack((np.zeros(delta.shape[1]), gains[sizes > 0].cumsum(axis=0))) / len(cost)
    residual = y - x[:, None] * y[-1]
    area = np.diff(x) @ ((residual[1:] + residual[:-1]) / 2)
    return np.array([area, [np.interp(.5, x, col) for col in residual.T]])


def point(cost, delta, signals):
    """Check direct areas, half-spend and each metric's own unattainable order."""
    equal = np.ones_like(cost)
    table, upper = [], []
    for c in (equal, cost):
        ratios = delta / np.maximum(1, c[:, None])
        values = []
        for score in [*signals, *ratios.T]:
            expected = direct(score, c, delta)
            actual = integrate(ranks(score, c), c, delta, equal[None, :])[0]
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            values.append(actual)
        best = np.column_stack([v[:, j] for j, v in enumerate(values[-2:])])
        require(np.all(np.asarray(values) <= best + 1e-12), 'Exchange bound')
        table.append(values[:-2])
        upper.append(best)
    return np.array(table), np.array(upper)


def resample(root, cost, delta, signals, seed, repeats=DRAWS):
    _, inverse = np.unique(root, return_inverse=True)
    groups = inverse.max() + 1
    rng = np.random.default_rng(seed)
    witness = sha256()
    budgets = (np.ones_like(cost), cost)
    orders = [[ranks(score, c) for score in signals] for c in budgets]
    out = np.empty((repeats, 2, len(signals), 2, 2))
    for a in range(0, repeats, 64):
        n = min(64, repeats - a)
        draw = rng.integers(groups, size=(n, groups), dtype=np.int32)
        witness.update(draw.tobytes())
        counts = np.array([np.bincount(row, minlength=groups) for row in draw])[:, inverse]
        for i, c in enumerate(budgets):
            for j, order in enumerate(orders[i]):
                out[a:a + n, i, j] = integrate(order, c, delta, counts)
    return out, witness.hexdigest()

def cells(delta):
    sign = np.where(np.abs(delta) > 1e-9, np.sign(delta), 0)
    result = {}
    for i, x in enumerate(('loss', 'tie', 'gain'), -1):
        for j, y in enumerate(('loss', 'tie', 'gain'), -1):
            selected = delta[(sign[:, 0] == i) & (sign[:, 1] == j)]
            result[x + '_' + y] = dict(
                n=len(selected), net=(selected.sum(0) / len(delta)).tolist(),
                upside=(np.maximum(selected, 0).sum(0) / len(delta)).tolist(),
            )
    return result


def describe(values, sample):
    out = {}
    for a, axis in enumerate(AXES):
        def stack(x):
            return np.concatenate((x, x[..., :1, :, :] - x[..., 1:2, :, :]), axis=-3)

        means = stack(values[a])
        lo, hi = np.quantile(stack(sample[:, a]), [.025, .975], axis=0)
        out[axis] = {}
        for j, name in enumerate((*NAMES, 'specificity_minus_cheap')):
            out[axis][name] = {
                field: np.stack([v[j, k] for v in (means, lo, hi)], axis=1).tolist()
                for k, field in enumerate(('area', 'half'))
            }
    return out


def domain(table, seed):
    root, semantic, full, cost, signals = table
    delta = full - semantic
    stages = []
    for end in (32, 256, len(root)):
        scores, upper = point(cost[:end], delta[:end], signals[:, :end])
        stages.append([end, digest(scores.tobytes()), digest(upper.tobytes())])
    boot, pin = resample(root, cost, delta, signals, seed)
    best = delta[:, 0] < 0
    safe = (delta <= 0).all(axis=1) & (delta < 0).any(axis=1)

    def switch(mask):
        return dict(switched_to_sae=int(mask.sum()), saved_work=int(cost[mask].sum()),
                    vs_full=(-delta[mask].sum(0) / len(root)).tolist())

    row = dict(mean_delta=delta.mean(0).tolist(), cells=cells(delta),
               n=len(root), zero_cost=int((cost == 0).sum()), stages=stages,
               ceiling=upper.tolist(), best_ndcg=switch(best), safe=switch(safe),
               lexical=int(cost.sum()), draws=pin, estimates=describe(scores, boot))
    return row, scores, boot


def advance(domains, macro):
    return bool(all(item['estimates'][axis][name]['area'][0][0] > 0
                    for item in domains.values() for axis, name in (
                        ('work', 'specificity'), ('work', 'specificity_minus_cheap'),
                        ('topics', 'specificity')))
                and all(macro['work'][key]['area'][0][1] > 0
                        for key in ('specificity', 'specificity_minus_cheap'))
                and macro['work']['specificity']['area'][1][1] >= -.002)


def analyze(fetch):
    """Caller supplies four files, read-only; no raw rows written or returned."""
    start = time.monotonic()
    raw = Path(PRIOR).read_bytes()
    require(digest(raw) == PIN, 'Published source')
    published = json.loads(raw)
    done = json.loads(fetch('done.json'))
    original = fetch('receipt.json')
    require(done == {'receipt': published['receipt']} and digest(original) == published['receipt']
            and json.loads(original) == {k: v for k, v in published.items() if k != 'receipt'},
            'Archived source')
    domains, scores, samples = {}, [], []
    for name, (_, _, seed) in SOURCES.items():
        table = checked(fetch(name + '.npz'), name, published)
        row, s, b = domain(table, seed)
        domains[name] = row
        scores.append(s)
        samples.append(b)
    macro = describe(np.mean(scores, axis=0), np.mean(samples, axis=0))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        peak *= 1024
    elapsed = time.monotonic() - start
    require(elapsed < 180 and peak < 2 * 2 ** 30, 'Resources')
    return dict(parent=PIN, domains=domains, macro=macro, next_study=advance(domains, macro),
                numpy=np.__version__, seconds=elapsed, peak=peak, draws=DRAWS)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    print(json.dumps(analyze(lambda name: (folder / name).read_bytes()),
                     sort_keys=True, allow_nan=False))
