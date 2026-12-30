"""Finite, paired leave-one-group checks, without changing the estimand."""

import numpy as np

from l1_encode import check
from l1174_signcredit import ARMS, decompose, value

FIELDS = ('count', 'linked', 'worst', 'weakest')
METRICS = ('W_live', 'P_live', 'W_sign', 'P_sign', 'W_gate', 'P_gate', 'ordinary')


def deletion(v, groups, links):
    g, c, size = np.unique(groups, return_counts=True, return_inverse=True)
    _, ix, extent = np.unique(links[g], return_counts=True, return_inverse=True)
    check(len(extent) > 1, 'Single link')
    comp = np.bincount(c, weights=v)
    raw = np.bincount(ix, weights=comp)
    macro = np.bincount(ix, weights=comp / size) / extent
    a = raw.sum() - raw.max()
    b = (macro.sum() - macro.max()) / (len(macro) - 1)
    return dict(count=float(raw.sum()), linked=float(macro.mean()), worst=float(a), weakest=float(b),
                best=float(raw.sum() - raw.min()), biggest_loss=float(raw.min()), links=len(raw),
                improved=int((raw > 1.e-12).sum()), harmed=int((raw < -1.e-12).sum()),
                passed=bool(min(a, b) > 1.e-12))


def concentration(ids, delta):
    ids = np.asarray(ids)
    _, ix = np.unique(ids.ravel(), return_inverse=True)
    values = delta.repeat(ids.size // len(ids))
    pos = np.bincount(ix, np.maximum(values, 0.))
    net = np.bincount(ix, values)
    return dict(active=int((pos > 0).sum()), top=int(pos.max()), worst=int(delta.sum() - net.max()))


def interaction(old, new, docs, links):
    first = docs == docs[:, :1]
    states = [value(a, b, first, True)[:, 0].astype(int)
              for a, b in ((old, old), (new, old), (old, new), (new, new))]
    baseline, left, right, final = states
    delta = final - left - right + baseline
    code = baseline * 2 + final
    part = np.bincount(code, weights=delta, minlength=4).astype(int)
    pairs = np.sort(docs[:, :2], axis=1)
    _, pair = np.unique(pairs, axis=0, return_inverse=True)
    check(part.sum() == delta.sum(), 'Attribution')
    return dict(counts=np.bincount(code, minlength=4).tolist(), parts=part.tolist(),
                positive=int(delta.clip(min=0).sum()), total=int(delta.sum()),
                synergy=int(((code == 1) & (left + right == 0)).sum()),
                preserved=int(((code == 3) & (left + right < 2)).sum()),
                link=concentration(links, delta), item=concentration(pairs, delta),
                pair=concentration(pair.ravel(), delta))


def analyze(db, keys, scores, prev, outside):
    rows = db['dual']
    if outside:
        rows = rows[db['block'][rows[:, 0]] != 0]
    scope = 2 if outside else 0
    block = db['block'][rows[:, 0]]
    group = db['group'][rows[:, 0]]
    links = db['links']
    data = {name: np.zeros((len(rows), 2)) for name in ARMS}
    for k in np.unique(block):
        take = block == k
        pair = rows[take]
        rec = prev['history'][str(k)]
        docs = keys[pair, 1]
        args = [scores[key][pair] for key in ('live', 'effect', 'effect_reverse', 'disagree')]
        values = decompose(docs == docs[:, :1], True, *args, rec['n'], rec['m'])
        for name in ARMS:
            data[name][take] = values[name][1]
    metrics = {}
    for i, name in enumerate(ARMS):
        for j in (0, 1):
            direct = data['actual'][:, j]
            diff = direct if i == 0 else direct - data[name][:, j]
            metrics[METRICS[2*i + j]] = deletion(diff, group, links)
            got = deletion(data[name][:, j], group, links)
            ref = prev['summary'][name][1]
            check(abs(got['count'] - ref[scope][j+1]) < 1.e-9, 'Raw replay')
            check(abs(got['linked'] - ref[scope+1][j+1]) < 1.e-12, 'Linked replay')
    detail = interaction(scores['live'][rows], scores['effect'][rows], keys[rows, 1], links[group])
    prior = prev['summary']['actual']
    check(detail['total'] == prior[1][scope][1] - 2 * prior[0][scope][1], 'Interaction')
    ordinary = db['ordinary']
    if outside:
        ordinary = ordinary[db['block'][ordinary[:, 0]] != 0]
    a, b = ordinary.T
    after = (scores['effect'][a] > scores['effect'][b]).astype(int)
    gain = after - (scores['live'][a] > scores['live'][b])
    g = db['group'][a]
    metrics['ordinary'] = deletion(gain, g, links)
    check(metrics['ordinary']['count'] == prior[1][scope][0], 'Ordinary replay')
    third = db['block'][a] == 3
    return dict(detail=detail, metrics=metrics, third=deletion(gain[third], g[third], links),
                robust=all(metrics[k]['passed'] for k in METRICS[:-1]))
