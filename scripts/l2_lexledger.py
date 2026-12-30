"""Decompose regret and cost for the failed L2.40b rule without retuning."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l2_addition import EPS
from l2_fiqa_run import parent, run
from l2_lexutility import HEADS
from l2_marginal_run import SOURCE
from l2_word_context import ACTION

TRAINED = 'd8ddfb9f9090bb0a591162da4ba3b1710db479855488bf801c27114200aee044'


def ledger(best, realized, active, cost):
    check((best >= realized).all() and (best >= 0).all(), 'Optimum')
    check((realized[~active] == 0).all() and ((cost > 0) == active).all(), 'Abstain')
    skip = best * ~active
    wrong = (best - np.maximum(realized, 0.)) * active
    hurt = np.maximum(-realized, 0.)
    np.testing.assert_allclose(skip + wrong + hurt, best - realized, rtol=0., atol=1.e-12)
    values = dict(abstained=skip, wrong_choice=wrong, harm=hurt)
    groups = dict(gain=realized > 0, loss=realized < 0, unchanged=active & (realized == 0))
    return dict(regret=float((best - realized).mean()), opportunities=int((best > 0).sum()),
                actionable=int(((best > 0) & active).sum()),
                optimal=int(((best > 0) & (best == realized)).sum()),
                parts={k: float(x.mean()) for k, x in values.items()},
                outcomes={k: dict(queries=int(m.sum()), work=int(cost[m].sum()),
                                  mean_gain=float((realized * m).mean())) for k, m in groups.items()})


def histogram(df, gain, selected, docs):
    bins = dict(rare=df * 100 < docs, medium=(df * 100 >= docs) & (df * 10 < docs),
                common=df * 10 >= docs)
    out = {}
    for k, group in bins.items():
        m = selected & group
        out[k] = dict(count=int(m.sum()), visits=int(df[m].sum()), gain=int((gain[m] > 0).sum()),
                      harm=int((gain[m] < 0).sum()), benefit=float(gain[m].clip(min=0).sum()),
                      damage=float(-gain[m].clip(max=0).sum()))
    check(sum(x['count'] for x in out.values()) == selected.sum(), 'Bins')
    return out


def audit(out):
    import json

    root, _ = parent('f3901', SOURCE)
    actions, ar = parent('i4001', ACTION)
    models, tr = parent('u4001', TRAINED)
    check(ar['source'] == tr['source'] == SOURCE and tr['action'] == ACTION, 'Chain')
    roles = json.loads((root / 'roles.json').read_text())
    ids = np.flatnonzero(~np.array(roles['held']))
    lq = sparse.load_npz(root / 'lq.npz')[ids]
    ld = sparse.load_npz(root / 'ld.npz').tocsc()
    check(ld.shape[1] == lq.shape[1] and ld.has_canonical_format, 'Lexical columns')
    df = np.diff(ld.indptr).astype(np.int64)[lq.indices]
    components = np.take(roles['component'], ids)
    folds = np.searchsorted(np.unique(components), components) % 5
    owner = np.repeat(np.arange(len(ids)), np.diff(lq.indptr))
    with np.load(actions / 'fit.npz', allow_pickle=False) as z:
        check(np.array_equal(z['ids'], ids) and np.array_equal(z['lengths'], np.diff(lq.indptr)), 'Actions')
        change, allowed = z['actions'], z['feasible']
        ideal, baseline = z['scores'][:, 3], z['scores'][:, 0]
    gain = np.where(abs(change[:, 0]) > EPS, change[:, 0], 0.)
    best = np.zeros(len(ids))
    np.maximum.at(best, owner[allowed], gain[allowed])
    np.testing.assert_allclose(best, (ideal - baseline)[:, 0], rtol=0., atol=1.e-12)
    winners = np.full(len(ids), len(owner), dtype=int)
    valid = allowed & (gain > 0) & (best[owner] == gain)
    np.minimum.at(winners, owner[valid], np.flatnonzero(valid))
    chosen = np.zeros(len(owner), dtype=bool)
    chosen[winners[best > 0]] = True
    bins = dict(feasible=histogram(df, gain, allowed, ld.shape[0]),
                best=histogram(df, gain, chosen, ld.shape[0]))
    tables = {}
    with np.load(models / 'oof.npz', allow_pickle=False) as oof:
        check(np.array_equal(oof['ids'], ids) and np.array_equal(oof['folds'], folds), 'Folds')
        np.testing.assert_allclose(oof['None'], baseline, rtol=0., atol=1.e-12)
        for name in HEADS:
            with np.load(models / (name + '.npz'), allow_pickle=False) as z:
                check(np.array_equal(z['folds'], folds), 'Head folds')
                check(np.array_equal(z['index'], np.flatnonzero(allowed)), 'Allowed')
                value = np.full(len(owner), -np.inf)
                value[allowed] = z['pred']
                decisions = z['chosen']
            peak = np.full(len(ids), EPS)
            np.maximum.at(peak, owner, value)
            take = (value > EPS) & (value == peak[owner])
            pos = np.full(len(ids), len(owner), dtype=int)
            np.minimum.at(pos, owner[take], np.flatnonzero(take))
            active = pos < len(owner)
            check(np.array_equal(np.where(active, pos, -1), decisions), 'Selection')
            picked = np.zeros(len(owner), dtype=bool)
            picked[pos[active]] = True
            bins[name] = histogram(df, gain, picked, ld.shape[0])
            result = np.zeros(len(ids))
            result[active] = gain[picked]
            delta = np.zeros_like(baseline)
            delta[active] = change[picked]
            np.testing.assert_allclose(oof[name] - baseline, delta, rtol=0., atol=1.e-12)
            cost = oof['visits_' + name] - oof['visits_None']
            check(np.array_equal(cost[active], df[picked]), 'Work')
            tables[name] = ledger(best, result, active, cost)
    summary = dict(queries=len(ids), arms=len(HEADS), verified=True, **tables['Token'])
    return dict(summary=summary, hist=bins, ledger=tables, source=SOURCE, actions=ACTION, trained=TRAINED)


if __name__ == '__main__':
    run('L2.40c-ledger', audit)
