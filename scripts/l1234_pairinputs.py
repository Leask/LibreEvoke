"""Hold the first 312 labels fixed and cross the final row's inputs."""

import numpy as np

from l1_encode import check
from l1202_crosscodes import unpack
from l1216_companions import score, transfer
from l1229_contrastmap import GRID, assign_one, normalize
from l1233_selfgap import SIZE, query_codes, solve_map, window

CELLS = ('both', 'partner', 'products', 'neither')
ARMS = (*CELLS, 'paired_copy', 'copy', 'inside', 'outside', 'raw', 'base')


def design(data, count):
    q = query_codes(data)
    raw = unpack(data['qi'], data['qw'])
    doc = unpack(data['di'], data['dw'])
    d = doc[::10] - doc[1::10]
    n = len(data['target'])
    left = np.arange(0, 2 * n, 2)
    right = left + 1
    current = np.arange(2 * count)
    filler = (current // 2 + SIZE) % n
    a = np.r_[left, current]
    b = np.r_[right, 2 * filler + 1 - current % 2]
    x = normalize(q[a] - q[b])
    gap = raw[a] - raw[b]
    lhs = (x @ x.T).toarray() + np.eye(len(a))
    center = ((q[a] + q[b]) @ x.T).toarray() / 2.
    kernel = (q[:2 * count] @ x.T).toarray()
    return lhs, center, kernel, x, normalize(d), (gap @ d.T).toarray()


def side(params, data, p, prior):
    lhs, center, kernel, x, y, orient = params
    n = len(data['target'])
    i = p // 2
    slots = data['qi'][p]
    w = data['qw'][p].astype(float)
    rows = window(i, n, 'outside')
    common, f = rows[:-1], rows[-1]
    train = y[common][:, slots].toarray() * data['target'][common, None]
    actions, coefficients, signs = {}, [], []

    def action(s):
        return assign_one(prior, np.rint(s * GRID) / GRID, w, False)

    for last, key, cells in ((i, 'paired_copy', CELLS[:2]), (n + p, 'copy', CELLS[2:])):
        rows[-1] = last
        c = solve_map(lhs, center, kernel[p:p + 1], rows)[0]
        coefficients.append(c)
        fixed = c[:-1] @ train
        actions[key] = action(fixed + c[-1] * x[last, slots].toarray().ravel())
        for k, item in zip(cells, (i, f), strict=True):
            signal = orient[last, item]
            sign = 1 if signal >= 0. else -1
            signs.append(signal)
            extra = c[-1] * y[item, slots].toarray().ravel()
            actions[k] = action(fixed + sign * extra)
            if k == 'both':
                actions['inside'] = action(fixed + data['target'][i] * extra)
    return actions, np.stack(coefficients), np.array(signs)


def judgments(s):
    def beats(a, b):
        return all(s[a][k] > s[b][k] for k in ('wins', 'net'))

    def difference(k):
        return s['both'][k] - s['partner'][k] - s['products'][k] + s['neither'][k]

    effect = {k: difference(k) for k in ('wins', 'net', 'private')}
    copy = all(beats('copy', b) for b in ('outside', 'raw'))
    return dict(interaction=effect, products=beats('products', 'partner'),
                partner=beats('partner', 'products'),
                independent=copy and s['copy']['private'] >= s['base']['private'])


def evaluate(home, target, old):
    count = len(target['target'])
    params = design(home, count)
    ids, w = target['qi'], target['qw'].astype(float)
    raw = np.stack([transfer(j, v, v)[0] for j, v in zip(ids, w, strict=True)])
    outputs = [side(params, home, p, r) for p, r in enumerate(raw)]
    steps = {k: np.stack([a[k] for a, _, _ in outputs]) for k in outputs[0][0]}
    steps.update(raw=raw, outside=old['step_outside'][:count].reshape(-1, 64), base=np.zeros_like(w))
    for k in ('inside', 'raw', 'outside', 'base'):
        check(np.array_equal(steps[k], old['step_' + k][:count].reshape(-1, 64)), 'Reference ' + k)
    for k, move in steps.items():
        if k == 'base':
            continue
        same = (np.sort(move) == np.sort(raw)).all(1)
        reverse = (np.sort(move) == np.sort(-raw)).all(1)
        check((same | reverse).all(), 'Movement')
        check(np.array_equal(w + move, (w + move).astype('e')) and (w + move > 0.).all(), 'Storage')
    scores, arrays = score(target, steps)
    coef = np.stack([c for _, c, _ in outputs]).reshape(-1, 2, 2, SIZE)
    signs = np.stack([s for _, _, s in outputs]).reshape(-1, 2, 4)
    saved = {k: v.reshape(count, 2, -1) for k, v in arrays.items()}
    saved.update(coef=coef, contrasts=signs)
    ties = dict(zip(CELLS, (signs == 0.).sum((0, 1)).tolist(), strict=True))
    return dict(learned=scores, gate=judgments(scores), ties=ties), saved
