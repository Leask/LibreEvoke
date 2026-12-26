"""Out-of-fold allocation metrics and intervention tests at native precision."""

from pathlib import Path

import numpy as np
from scipy.special import rel_entr

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l114_model import ARMS, CUT
from l114_train import SEEDS, config


def normalize(x):
    total = x.sum(1, keepdims=True)
    return np.where(total > 0., x / np.maximum(total, 1.e-30), 1. / x.shape[1])


def top(target, x, k=8):
    """Random tie expectation, including uniform and unseen atom controls."""
    threshold = np.partition(x, -k, axis=1)[:, -k, None]
    over, tie = x > threshold, x == threshold
    credit = (k - over.sum(1)) / tie.sum(1)
    return (target * (over + credit[:, None] * tie)).sum(1)


def js(p, q):
    m = (p + q) * .5
    return .5 * (rel_entr(p, m) + rel_entr(q, m)).sum(1)


def by_source(origin, value, seed):
    """Equalize or randomly permute within, not across, source tokens."""
    rows = np.arange(len(origin))[:, None]
    _, idx, count = np.unique(origin.astype('int64') + rows * (int(origin.max()) + 1),
                              return_inverse=True, return_counts=True)
    idx = idx.reshape(origin.shape)
    total = np.bincount(idx.ravel(), weights=value.ravel())
    order = np.argsort(origin, axis=1, kind='stable')
    shuffle = np.lexsort((np.random.default_rng(seed).random(origin.shape), origin))
    check(np.array_equal(origin[rows, order], origin[rows, shuffle]), 'Token drift')
    mixed = np.empty_like(value)
    mixed[rows, order] = value[rows, shuffle]
    return 1. / count[idx], (total / count)[idx], mixed


def allocate(weights, sign, budget):
    """Water fill over available coordinates: min(.25, tau * weight)."""
    check((weights >= 0.).all() and (budget >= 0.).all(), 'Negative mass')
    live = sign != 0.
    check((budget <= .25 * live.sum(1) + 1.e-8).all(), 'Infeasible budget')
    w = np.where(live, np.maximum(weights, 1.e-12), 0.)
    result = np.zeros_like(w, dtype='d')
    for _ in range(w.shape[1] + 1):
        remaining = np.maximum(0., budget - result.sum(1))
        part = w * (remaining / np.maximum(1.e-30, w.sum(1)))[:, None]
        over = part > .25
        if not over.any():
            result += part
            break
        saturated = over.any(1)
        result[over] = .25
        result[~saturated] += part[~saturated]
        w[over | ~saturated[:, None]] = 0.
    check(np.allclose(result.sum(1), budget, atol=1.e-8), 'Budget mismatch')
    return sign * result


def policies(f, d, i):
    strength = f['strength'].astype('d')
    token, equal, shuffle = by_source(f['origins'], d['G'], 114500 + i)
    return {k: normalize(x) for k, x in dict(
        uniform=np.ones_like(strength), strength=strength, token=token, equal=equal,
        shuffle=shuffle, prior=d['prior'], sd=d['sd'], ideal=abs(d['target']),
        **{a: d[a] for a in ARMS}).items()}


def share_rows(f, d, p):
    truth = p['ideal']
    b = abs(d['target']).sum(1)
    use = d['eligible'] & (b >= CUT)
    result = {'group': f['group'][use], 'q': f['ids'][use]}
    for k, v in p.items():
        result['top_' + k] = top(truth[use], v[use])
        result['js_' + k] = js(truth[use], v[use])
    result['orientation'] = (truth * (d['sign'] * d['target'] > 0.)).sum(1)[use]
    result['positive'] = (truth * (d['target'] > 0.)).sum(1)[use]
    result['support'] = (d['target'][use] != 0.).sum(1)
    result['budget'] = b[use]
    result['budget_error'] = abs(b - d['budget'])[use]
    stable = d['eligible'] & (abs(d['a']).sum(1) >= CUT) & (abs(d['b']).sum(1) >= CUT)
    a, other = (normalize(abs(d[k][stable])) for k in ('a', 'b'))
    cross = dict(group=f['group'][stable], q=f['ids'][stable], js=js(a, other),
                 transfer=.5 * (top(a, other) + top(other, a)),
                 strength=.5 * (top(a, p['strength'][stable]) + top(other, p['strength'][stable])),
                 optimal=.5 * (top(a, a) + top(other, other)))
    small = d['eligible'] & (b < CUT)
    quiet = dict(group=f['group'][small], q=f['ids'][small], true=b[small],
                 predicted=d['budget'][small], direct=abs(d['direct'][small]).sum(1),
                 active=(d['budget'][small] >= CUT))
    return result, cross, quiet


def rank_rows(f, d, p):
    subset = d['which']
    ix = np.flatnonzero(subset)
    take = np.repeat(subset, 2)
    ids, index = np.unique(f['row'][take], return_inverse=True)
    q = f['strength'][ids].astype('d')
    x = f['x'][take] / q[index]
    lex = f['alpha'] * f['lex'][subset].ravel()
    truth = d['target'][ids]
    sign, budget = np.sign(truth), abs(truth).sum(1)
    pred, size = d['sign'][ids], d['budget'][ids]
    result = dict(group=f['g'][subset], ix=ix)

    def win(u):
        check(abs(u).max() <= .250001, 'Update too large')
        w = (q * (1. + u)).astype('f2').astype('d')
        check((w > 0.).all() and np.isfinite(w).all(), 'Changed support')
        return (np.einsum('ij,ij->i', w[index], x) + lex > 0.).reshape(-1, 2)

    base = win(np.zeros_like(q))
    ref = f['sem'][subset] + f['alpha'] * f['lex'][subset] > 0.
    result['drift'] = (base != ref).any(1)
    result['base'] = base.all(1)
    result['direct'] = win(d['direct'][ids]).all(1)
    result['pooled'] = win(truth).all(1)
    for name, values in p.items():
        share = values[ids]
        oracle = allocate(share, sign, budget)
        result['oracle_' + name] = win(oracle).all(1)
        result['student_' + name] = win(allocate(share, pred, size)).all(1)
    check(np.array_equal(result['oracle_ideal'], result['pooled']), 'Oracle round trip')
    result['true_budget'] = win(allocate(p['G'][ids], pred, budget)).all(1)
    # Oracle zero support imposes a hard limit on the attainable budget.
    feasible = np.minimum(size, .25 * (sign != 0.).sum(1))
    result['true_direction'] = win(allocate(p['G'][ids], sign, feasible)).all(1)
    result['direction_limited'] = (size > feasible)[index].reshape(-1, 2).any(1)
    result['rescued'] = ~result['base'] & result['student_G']
    result['damaged'] = result['base'] & ~result['student_G']
    return result


def aggregate(rows, comparisons, links):
    keys = [k for k in rows if k not in ('group', 'q', 'ix', 'split')]
    group, inv = np.unique(rows['group'], return_inverse=True)
    n = np.bincount(inv)
    check(len(group) > 0, 'Empty outcome')
    means = {k: np.bincount(inv, weights=rows[k]) / n for k in keys}
    _, cluster = np.unique(links[group], return_inverse=True)
    counts = np.bincount(cluster)
    small = cluster != counts.argmax()
    deltas = {}
    for a, b in comparisons:
        x = means[a] - means[b]
        deltas[a + ':' + b] = dict(
            **interval(x), excluding_largest=float(x[small].mean()) if small.any() else None,
            linked=float((np.bincount(cluster, weights=x) / counts).mean()))
    spread = []
    for i in np.unique(rows['split'] // 3):
        take = rows['split'] // 3 == i
        _, idx = np.unique(inv[take], return_inverse=True)
        size = np.bincount(idx)
        spread.append({k: float((np.bincount(idx, weights=rows[k][take]) / size).mean()) for k in keys})
    return dict(means={k: float(v.mean()) for k, v in means.items()}, comparisons=deltas,
                observations=len(inv), distinct=len(np.unique(rows['q' if 'q' in rows else 'ix'])),
                groups=len(group), linked=len(counts), largest=int(counts.max()), repeats=spread)


def decisions(report):
    shares, rank = report['shares']['comparisons'], report['rank']['comparisons']
    checks = dict(
        top=all(shares['top_G:top_' + k]['ci'][0] > 0. for k in ('strength', 'prior', 'shuffle')),
        js=shares['js_strength:js_G']['mean'] > 0.,
        gain=rank['student_G:base']['mean'] >= .005,
        controls=all(rank['student_G:' + k]['ci'][0] > 0. for k in ('base', 'direct', 'student_strength')),
        repeated=sum(v['student_G'] > v['base'] for v in report['rank']['repeats']) >= 3)
    return checks


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def main():
    check(not (OUT / 'report.json').exists(), 'Already scored')
    run = receipt('fit')
    check(digest(OUT / 'lock.json') == run['lock'] and config() == receipt('lock'), 'Run drift')
    for k, sha in run['files'].items():
        check(digest(Path(k)) == sha, k)
    f = read(OUT / 'fixed.npz')
    controls = ('uniform', 'strength', 'prior', 'token', 'equal', 'shuffle', 'sd', 'K', 'I', 'T', 'R')
    tests = dict(
        shares=[('top_G', 'top_' + k) for k in controls] + [('js_strength', 'js_G')],
        cross=[('transfer', 'strength')], quiet=[],
        rank=[('student_G', k) for k in ('base', 'direct', 'student_strength', 'student_shuffle',
                                        'student_equal', 'student_ideal', 'student_R', 'student_I')]
        + [('oracle_G', 'oracle_' + k) for k in controls]
        + [(k, 'base') for k in ('direct', 'pooled', 'true_direction', 'true_budget',
                                  'student_ideal', 'student_R', 'oracle_G')]
        + [('pooled', 'oracle_G')])
    parts = {k: [] for k in tests}
    for i in range(3 * len(SEEDS)):
        d = read(OUT / f'{i}.npz')
        p = policies(f, d, i)
        batches = (*share_rows(f, d, p), rank_rows(f, d, p))
        for name, batch in zip(parts, batches, strict=True):
            parts[name].append(dict(**batch, split=np.full(len(batch['group']), i)))
    stats, files = {}, {}
    for name, chunks in parts.items():
        rows = {k: np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
        stats[name] = aggregate(rows, tests[name], f['links'])
        path = OUT / (name + '.npz')
        check(not path.exists(), 'Existing output')
        np.savez_compressed(path, **rows)
        files[name] = digest(path)
    check(stats['rank']['means']['drift'] == 0., 'Reference mismatch')
    checks = decisions(stats)
    bind(OUT / 'report.json', dict(code=digest(Path(__file__)), fit=digest(OUT / 'fit.json'),
                                   stats=stats, checks=checks, advance=all(checks.values()), files=files))
    print(checks)


if __name__ == '__main__':
    main()
