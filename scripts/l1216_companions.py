"""Train a shared Q64 rule from a source market, not the test slate."""

import numpy as np
from scipy import sparse
from scipy.stats import rankdata

from l1_encode import check
from l1202_crosscodes import WIDTH
from l1203_masscurve import LIMIT, features
from l1205_pairedcurve import train
from l1211_separate import evidence, expected

ARMS = ('full', 'frequency', 'strength', 'neutral', 'flipped')
FIELDS = ('start', 'end', 'norm', 'wins', 'net', 'private')
SEED = 121601
CHUNK = 32


def companions(ids, bank, training):
    """Summarize overlap at each slot, subtracting the slot itself."""
    check(ids.shape[1] == bank.shape[1] == 64, 'Slots')
    if training:
        check(np.array_equal(ids, bank) and len(ids) % 2 == 0, 'Ordered training pairs')
    rows = np.repeat(np.arange(len(bank)), 64)
    x = sparse.csr_matrix((np.ones(len(rows)), (rows, bank.ravel())), shape=(len(bank), WIDTH))
    check(x.nnz == len(rows), 'Repeated slot')
    x = x.tocsc()
    result = []
    for r, query in enumerate(ids):
        incidence = x[:, query].tocsr()
        hit = np.diff(incidence.indptr)
        use = np.ones(len(bank))
        if training:
            use[r & ~1:(r & ~1) + 2] = 0.
        count = incidence.T @ use
        shared = incidence.T @ (use * (hit - 1))
        result.append(np.stack([count, shared / (63 * (count + 1))], axis=1))
    return np.stack(result)


def basis(w, raw):
    values = np.concatenate([w[:, :, None], raw], axis=2)
    ranked = (rankdata(values, axis=1) - .5) / 64
    avg = np.einsum('ij,ijk->ik', w, ranked) / w.sum(1, keepdims=True)
    full = (ranked - avg[:, None, :]) / np.sqrt(3.)
    check(np.linalg.norm(full, axis=2).max() <= 1., 'Radius')
    return dict(full=full, frequency=full * [1., 1., 0.], strength=features(w))


def design(w, delta, y, f):
    sign = np.column_stack([y, -y]).reshape(-1, 1)
    reward = w * delta * sign
    base = reward.sum(1)
    temp = np.sqrt(np.mean(base.reshape(-1, 2).sum(1) ** 2))
    check(temp > 0., 'Temperature')
    h = LIMIT * np.einsum('ij,ijk->ik', reward, f)
    return np.column_stack([base, h]).reshape(-1, 2, 4) / temp


def transfer(ids, w, priority):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / unit).astype(int)
    limit = min(int(.025 * w.sum() / unit), (cap.sum() - cap.max()) // 2)
    order = np.lexsort((ids, priority))

    def take(c):
        return np.minimum(c, np.maximum(0, limit - np.cumsum(c) + c))

    delta = np.zeros_like(w)
    delta[order] = unit * (take(cap[order[::-1]])[::-1] - take(cap[order]))
    check(not delta.sum() and abs(delta).sum() == 2 * limit * unit, 'Cost')
    check((abs(delta) <= .25 * w).all(), 'Limit')
    ties = False
    if limit:
        ties = priority[delta > 0].min() == priority[delta < 0].max()
    return delta, bool(ties)


def learn(data):
    w, ids, _, delta = evidence(data)
    feat = basis(w, companions(ids, ids, True))
    n = len(data['target'])
    check(n % 2 == 0, 'Balanced signs')
    flipped = np.random.default_rng(SEED).permutation(np.arange(n) % 2)
    params, log, store = {}, {}, {}
    for k in ARMS:
        f = feat.get(k, feat['full'])
        y = dict(neutral=np.full(n, .5), flipped=flipped).get(k, np.ones(n))
        matrix = design(w, delta, data['target'], f)
        params[k], log[k] = train(matrix, y)
        store['design_' + k] = matrix
        store['label_' + k] = y
    return params, log, store


def encode(bank, ids, w, params):
    feat = basis(w, companions(ids, bank, False))
    steps, logs = {}, {}
    for k, b in params.items():
        z = feat.get(k, feat['full']) @ b
        pairs = [transfer(*r) for r in zip(ids, w, z, strict=True)]
        steps[k] = np.stack([p[0] for p in pairs])
        logs[k] = dict(ties=sum(p[1] for p in pairs), flat=int((np.ptp(z, axis=1) == 0.).sum()))
    steps.update(reverse=-steps['full'], base=np.zeros_like(w))
    target = abs(steps['full']).sum(1)
    for k, x in steps.items():
        if k != 'base':
            check(np.array_equal(abs(x).sum(1), target), 'Movement drift')
        after = w + x
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
    return steps, logs


def score(data, steps):
    w, _, private, h = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).ravel()
    result, saved = {}, {}
    before = ((w * h).sum(1) * y > 0.).reshape(-1, 2).all(1)
    for k, change in steps.items():
        after = w + change
        m = (after * h).sum(1) * y
        stats = expected(m[:, None])
        win = stats[:, 0].astype(bool)
        own = (after[:, None, :] * private).sum(2) * data['labels']
        result[k] = dict(wins=int(win.sum()), net=int(stats[:, 1].sum()), private=int((own > 0.).sum()),
                         repairs=int((win & ~before).sum()), loss=int((before & ~win).sum()))
        saved['step_' + k] = change
        saved['margin_' + k] = m
    return result, saved


def experiment(src, dst):
    params, logs, saved = learn(src)
    w = dst['qw'].astype(float)
    steps, details = encode(src['qi'], dst['qi'], w, params)
    scores, archive = score(dst, steps)
    for k in ARMS:
        logs[k].update(scores[k], **details[k])
    ref = scores['full']
    gate = {k: ref['wins'] > v['wins'] and ref['net'] > v['net'] for k, v in scores.items() if k != 'full'}
    gate['retention'] = ref['private'] >= scores['base']['private']
    return dict(learned=logs, scores=scores, gate=gate, passed=all(gate.values()),
                train=len(src['target']), test=len(dst['target']),
                mass=float(abs(steps['full']).sum() / w.sum())), {**saved, **archive}
