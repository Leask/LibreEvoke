"""Conditional diagnostic for coherent lexical evidence, never an inference path."""

import numpy as np

from l1_encode import check
from l2_channel_account import bootstrap
from l2_fiqa_run import parent, run
from l2_keepprice import FIELD, feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import columns, metric, total
from l2_marginal_run import SOURCE, inputs

ROUTE = '1df3216b000273b4e7bcf552fde12efa75ab7b31b77c3314d942c5ba825fc821'


def strata(lex):
    check(lex.format == 'csc' and lex.has_canonical_format and (lex.data > 0).all(), 'Words')
    width = max(1, (lex.shape[1] + 7) // 8)
    raw = np.zeros((lex.shape[0], width), dtype=np.uint8)
    for j, (a, b) in enumerate(zip(lex.indptr[:-1], lex.indptr[1:], strict=True)):
        raw[lex.indices[a:b], j // 8] |= 1 << (j % 8)
    live = np.flatnonzero(raw.any(axis=1))
    keys = raw[live].view(np.dtype((np.void, width))).ravel()
    return live, np.unique(keys, return_inverse=True)[1].ravel()


def joint(lex, actual, rng):
    live, groups = strata(lex)
    count = np.bincount(groups)
    sizes = np.bincount(groups[actual[live]], minlength=len(count))
    # One uniform permutation of rows, stably grouped into independent strata.
    order = rng.permutation(len(live))
    ordered = order[np.argsort(groups[order], kind='stable')]
    relative = np.arange(len(live)) - np.repeat(np.cumsum(count) - count, count)
    result = np.zeros(len(actual), dtype=bool)
    result[live[ordered]] = relative < sizes[groups[ordered]]
    check(np.array_equal(sizes, np.bincount(groups[result[live]], minlength=len(count))), 'Stratum')
    paid = 0
    for a, b in zip(lex.indptr[:-1], lex.indptr[1:], strict=True):
        rows = lex.indices[a:b]
        cost = int(actual[rows].sum())
        check(result[rows].sum() == cost, 'Marginal visits')
        paid += cost
    eligible = ((sizes > 0) & (sizes < count))[groups]
    return result, live, int(eligible.sum()), paid


def exposure(scores, changed):
    k = min(10, len(scores))
    threshold = np.partition(scores, -k)[-k]
    above = scores > threshold
    value = float(changed[above].sum())
    if threshold > 0:
        tied = scores == threshold
        value += (k - above.sum()) * changed[tied].mean()
    return value


def audit(out):
    folder, r = parent('b4101', ROUTE)
    _, m = parent('m3901', MARGINAL)
    check(r['marginal'] == MARGINAL and r['source'] == m['source'] == SOURCE, 'Parent chain')
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    alpha = m['alpha']
    items = feature_set(q, d, lq, ld, win, alpha, ids)
    with np.load(folder / 'fit.npz', allow_pickle=False) as z:
        check(np.array_equal(ids, z['ids']), 'Fit order')
        old = dict(z)
    rng = np.random.default_rng(24103)
    records = []
    for j, (i, item) in enumerate(zip(ids, items, strict=True)):
        gold = roles['positives'][i]
        anchor = select(item, 'SemanticCap')[:item[3]]
        base = total(columns(d, q, i)[:, anchor])
        lex = columns(ld, lq, i)
        orig = old['qc'][j] == old['dc']
        placebo, live, movable, paid = joint(lex, orig, rng)
        check(paid == old['extra'][j], 'Total work')
        word = alpha * total(lex)
        for k, val in [('None', base), ('All', base + word), ('Routed', base + orig * word)]:
            np.testing.assert_allclose(metric(val, gold)[0, :2], old[k][j], rtol=0., atol=1.e-12)
        result = metric(base + placebo * word, gold)[0, :2]
        changed = (orig != placebo) & (word > 0.)
        records.append((*result, len(live), movable, int(changed.sum()), exposure(base, changed),
                        int(changed[gold].sum()), int((orig[gold] & (word[gold] > 0)).sum()),
                        int(placebo[gold].sum()), paid))
        if j + 1 in (32, 256, 1024, 2048, len(ids)):
            print('Joint', j + 1, flush=True)
    a = np.array(records)
    new = a[:, :2]
    first = old['Routed'] - new
    second = new - old['Shuffle']
    both = old['Routed'] - old['Shuffle']
    np.testing.assert_allclose(first + second, both, rtol=0., atol=1.e-12)
    delta = bootstrap(dict(alignment=first, pattern=second, total=both, over_anchor=new - old['None']),
                      np.take(roles['component'], ids))
    stats = dict(zip(('matches', 'movable', 'changed', 'top10_exposure', 'gold_switch',
                      'gold_routed', 'gold_joint', 'visits'), a[:, 2:].sum(0).tolist(), strict=True))
    stats.update(movable_queries=int((a[:, 3] > 0).sum()), changed_queries=int((a[:, 4] > 0).sum()),
                 top10_queries=int((a[:, 5] > 0).sum()), gold_queries=int((a[:, 6] > 0).sum()))
    summary = dict(questions=len(ids), support=stats['top10_queries'] >= 256, verified=True,
                   **dict(zip(FIELD, new.mean(0).tolist(), strict=True)))
    return dict(summary=summary, stats=stats, delta=delta, seed_joint=24103, route=ROUTE, source=SOURCE)


if __name__ == '__main__':
    run('L2.41b-joint', audit)
