"""Measure finite within-list decisions before fitting any student."""

import numpy as np

from l1_encode import check
from l13_data import GAINS
from l1202_crosscodes import unpack
from l1216_companions import transfer

CHUNK = 32
MID = 256
MAX = 2048
ARMS = ('base', 'raw', 'reflect')
CONTRASTS = ('base', 'reflect')


def compare(s, y):
    """Count strict wins and list quality; -1 denotes undefined."""
    i, j = np.where(y[:, None] > y[None, :])
    wins = s[i] > s[j]
    n = len(y)
    discount = 1. / np.log2(np.arange(2, min(n, 10) + 2))
    ideal = np.sort(y)[::-1][:10] @ discount
    order = np.argsort(-s, axis=0, kind='stable')[:10]
    gain = discount @ y[order] / ideal if ideal else np.full(3, -1.)
    hits = wins.sum(0)
    accuracy = hits / len(i) if len(i) else np.full(3, -1.)
    changed = (wins[:, 1:2] != wins[:, [0, 2]]).sum(0)
    return hits, changed, accuracy, gain


def measure(s, y):
    groups = [compare(s, y)] + [compare(s[j::2], y[j::2]) for j in (0, 1)]
    hits = np.stack([v[0] for v in groups])
    delta = hits[:, 1:2] - hits[:, [0, 2]]
    return dict(delta=delta, changed=np.stack([v[1] for v in groups]),
                accuracy=groups[0][2], ndcg=groups[0][3])


def evaluate(batch):
    qi, qw = batch['qi'], batch['qw']
    q = unpack(qi, qw)
    docs = unpack(batch['di'], batch['dw'])
    check((qi >= 0).all() and len(qi) == len(batch['length']), 'Q64')
    check(batch['length'].sum() == docs.shape[0] == len(batch['grade']), 'Coverage')
    full = []
    start = 0
    for r, n in enumerate(batch['length']):
        end = start + int(n)
        w = qw[r].astype(float)
        step = transfer(qi[r], w, w)[0]
        weights = np.stack([w, w + step, w - step])
        check((weights > 0.).all() and np.array_equal(weights, weights.astype('e')), 'Grid')
        check(abs(step).sum() > 0, 'Movement')
        goods = docs[start:end]
        scores = goods[:, qi[r]].toarray() @ weights.T
        check(np.array_equal(scores[:, 0], (goods @ q[r].T).toarray().ravel()), 'Scores')
        grades = np.array([GAINS['ICSE'[i]] for i in batch['grade'][start:end]])
        full.append(dict(step=step, scores=scores, **measure(scores, grades)))
        start = end
    return {k: np.concatenate([v[k] if k == 'scores' else v[k][None] for v in full])
            for k in full[0]}


def inventory(bundle):
    info = dict(n=len(bundle['length']), products=len(bundle['grade']))
    for i, name in enumerate(CONTRASTS):
        d = bundle['delta'][:, :, i]
        change = bundle['changed'][:, :, i]
        full, a, b = np.sign(d).T
        vote = np.sign(d[:, 1:].sum(1))
        info[name] = dict(
            changed=int((change[:, 0] > 0).sum()), full=int((full != 0).sum()),
            signs=[[int((x == h).sum()) for h in (-1, 0, 1)] for x in (full, a, b)],
            both=int((a * b != 0).sum()), agree=int((a * b > 0).sum()),
            differ=int((full != vote).sum()), hidden=int(((full != 0) & (a == 0) & (b == 0)).sum()))
    for name in ('accuracy', 'ndcg'):
        metric = bundle[name]
        valid = metric[:, 0] >= 0
        check(valid.any(), 'No informative slate')
        info[name] = dict(n=int(valid.sum()), means=metric[valid].mean(0).tolist())
    return info


def decision(history):
    return dict(split=[k for k in CONTRASTS if all(h[k]['both'] >= 64 for h in history.values())],
                full=all(h['reflect']['full'] >= 128 for h in history.values()))
