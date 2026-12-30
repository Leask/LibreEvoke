"""Feasible lexical alternatives from a fixed semantic anchor on TRAIN."""

import numpy as np

from l1_encode import check, digest
from l2_channel_account import bootstrap
from l2_fiqa_run import parent, run
from l2_keepprice import FIELD, feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import TOP, columns, metric, total
from l2_marginal_run import SOURCE, inputs

EPS = 1.e-8
ARMS = ('anchor', 'complete', 'any', 'feasible', 'deletion')


def additions(base, lex, alpha, gold, verify=False):
    check(alpha > 0 and (base >= 0).all() and (lex.data >= 0).all(), 'Sign')
    best = np.zeros_like(base)
    np.maximum.at(best, lex.indices, alpha * lex.data)
    cut = np.partition(base, -TOP)[-TOP] if len(base) >= TOP else 0.
    # Retain all ties; if the threshold is zero, ignore only permanent zeros.
    high = base + best
    use = np.flatnonzero((high > 0.) & (high >= cut))
    lookup = {int(doc): j for j, doc in enumerate(use)}
    x = base[use, None]
    raw = np.column_stack((x, x + alpha * lex[use, :].toarray()))
    scores = metric(raw, gold, lookup)[:, :2]
    if verify:
        for j in range(-1, lex.shape[1]):
            trial = base.copy()
            if j >= 0:
                sl = slice(lex.indptr[j], lex.indptr[j + 1])
                trial[lex.indices[sl]] += alpha * lex.data[sl]
            np.testing.assert_allclose(metric(trial, gold)[0, :2], scores[j + 1], atol=1.e-12, rtol=0.)
    return scores


def choice(value, allowed):
    """One-based action, zero for no change."""
    best = np.flatnonzero(allowed & (value > EPS))
    return int(best[np.argmax(value[best])]) + 1 if len(best) else 0


def outcomes(deltas, allowed, lengths, deletion):
    pos = (deltas > EPS) & allowed
    neg = (deltas < -EPS) & allowed
    ignored = pos & (deletion <= EPS)
    starts = np.r_[0, lengths.cumsum()]

    def count(mask):
        cumul = np.r_[0, np.cumsum(mask)]
        return int(np.count_nonzero(np.diff(cumul[starts])))

    return dict(keys=int(allowed.sum()), positive=int(pos.sum()), negative=int(neg.sum()),
                zero=int(allowed.sum() - pos.sum() - neg.sum()), live_queries=count(allowed),
                gain_queries=count(pos), harm_queries=count(neg), omitted=int(ignored.sum()),
                omitted_queries=count(ignored), gain_mass=float(deltas[pos].sum()),
                loss_mass=float(-deltas[neg].sum()), wrong_sign=int((pos & (deletion < -EPS)).sum()),
                harmful_keep=int((neg & (deletion > EPS)).sum()))


def decision(feasible, delta):
    gain = delta['feasible']['ndcg']
    support = min(feasible['gain_queries'], feasible['harm_queries'])
    over = delta['over_complete']['ndcg']['mean']
    return dict(support=support, headroom=gain['mean'], lower=gain['ci'][0], over_complete=over,
                passed=bool(support >= 128 and gain['mean'] >= .010 and gain['ci'][0] >= .005
                            and over >= .005))


def experiment(out):
    folder, r = parent('m3901', MARGINAL)
    check(r['source'] == SOURCE, 'Parent')
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    with np.load(folder / 'fit.npz', allow_pickle=False) as z:
        check(np.array_equal(ids, z['ids']), 'Fit order')
        lengths = z['lengths']
        old = np.split(z['deltas'][:, 0], lengths.cumsum()[:-1])
    items = feature_set(q, d, lq, ld, win, r['alpha'], ids)
    values, caps, tables, costs, moves = [], [], [], [], []
    verified = 0
    for j, (i, item, prev) in enumerate(zip(ids, items, old, strict=True)):
        _, df, _, n = item
        gold = roles['positives'][i]
        mask = select(item, 'SemanticCap')
        check(not mask[n:].any() and len(df) == len(prev), 'Anchor')
        cap = 4 * int(df.sum()) // 5
        paid = int(df[mask].sum())
        cost = df[n:]
        allowed = (cost > 0) & (cost <= cap - paid)
        sem, lex = columns(d, q, i), columns(ld, lq, i)
        complete = metric(total(sem), gold)[0, :2]
        base = total(sem[:, mask[:n]])
        verify = j < 4 or j % 512 == 0
        scores = additions(base, lex, r['alpha'], gold, verify)
        verified += int(verify)
        delta = scores[1:] - scores[0]
        check(len(delta) == len(cost) and (cost > 0).all(), 'Lexical order')
        every = choice(delta[:, 0], cost > 0)
        best = choice(delta[:, 0], allowed)
        prior = choice(prev[n:], allowed)
        tables.append([scores[0], complete, scores[every], scores[best], scores[prior]])
        bill = np.r_[0, cost] + paid
        costs.append([paid, df[:n].sum(), bill[every], bill[best], bill[prior]])
        moves.append([every, best, prior])
        values.append(delta)
        caps.append(allowed)
        if j + 1 in (32, 256, 1024, 2048, len(ids)):
            print('FIT additions', j + 1, flush=True)
    actions, feasible = np.vstack(values), np.concatenate(caps)
    scores, visits, decisions = np.array(tables), np.array(costs), np.array(moves)
    lens = np.diff(lq.indptr)[ids]
    previous = np.concatenate([v[t[3]:] for v, t in zip(old, items, strict=True)])
    check(len(actions) == lens.sum() and len(previous) == len(actions), 'Coverage')
    fg = outcomes(actions[:, 0], feasible, lens, previous)
    all_keys = outcomes(actions[:, 0], np.ones(len(actions), dtype=bool), lens, previous)
    a, c, u, f, p = scores.transpose(1, 0, 2)
    delta = bootstrap(dict(feasible=f - a, unrestricted=u - a, over_complete=f - c, cost_loss=u - f,
                           prior=p - a, over_prior=f - p), np.take(roles['component'], ids))
    summary = decision(fg, delta)
    summary.update(queries=len(ids), verified=verified, documents=d.shape[0])
    arms = {}
    for k, name in enumerate(ARMS):
        arms[name] = dict(zip(FIELD, scores[:, k].mean(0).tolist(), strict=True))
        arms[name].update(mean_visits=float(visits[:, k].mean()), p95=float(np.percentile(visits[:, k], 95)))
    path = out / 'fit.npz'
    with path.open('xb') as file:
        np.savez(file, ids=ids, lengths=lens, actions=actions, feasible=feasible,
                 scores=scores, visits=visits, decisions=decisions)
    return dict(source=SOURCE, parent=MARGINAL, summary=summary, arms=arms, delta=delta,
                feasible=fg, all_keys=all_keys, chosen=np.count_nonzero(decisions, axis=0).tolist(),
                missed_queries=int(((decisions[:, 1] > 0) & (decisions[:, 2] == 0)).sum()),
                files={path.name: digest(path)})


if __name__ == '__main__':
    run('L2.40a-addition', experiment)
