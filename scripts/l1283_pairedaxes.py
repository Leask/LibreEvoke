"""Transport source-primary direction choices without averaging coefficients."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import score
from l1276_jointfloor import basis, encode
from l1281_solidangle import decode, sample, thresholds

ARMS = ('first', 'second')
FIELDS = ('chosen', 'same', 'opposite', 'shared', 'conflict')


def active(counts, controls):
    loose, high, floor = thresholds(controls)
    wp = counts[:, :, :2]
    better = (wp > wp[:, ::-1]).all(-1)
    primary = better & (wp > loose).all(-1)
    strict = better & (wp > high).all(-1) & (counts[:, :, 2] >= floor)
    return primary, strict


def compare(source, target, origin, dest):
    s, hard = active(source, origin)
    t, strong = active(target, dest)
    counts = dict(chosen=int(s.sum()), same=int((s & t).sum()),
                  opposite=int((s & t[:, ::-1]).sum()), shared=int((hard & strong).sum()),
                  conflict=int((hard & strong[:, ::-1]).sum()))
    means = dict(uniform=target.mean((0, 1)).tolist())
    if not counts['chosen']:
        return counts, dict(**means, passed=False)
    use = target[s]
    back = target[:, ::-1][s]
    order = [use.mean(0), back.mean(0)]
    loose, _, floor = thresholds(dest)
    ref = np.maximum.reduce([loose, order[1][:2], means['uniform'][:2]])
    passed = (order[0][:2] > ref).all() and order[0][2] >= floor
    means.update(train=source[s].mean(0).tolist(), selected=order[0].tolist(),
                 mirror=order[1].tolist(), passed=bool(passed),
                 odd=((order[0] - order[1]) / 2).tolist(),
                 even=(np.mean(order, axis=0) - means['uniform']).tolist())
    return counts, means


def geometry(rows, bank, params):
    w, ids, priv, d = evidence(rows)
    signs = np.column_stack([rows['target'], -rows['target']]).reshape(-1, 1)
    diff = np.concatenate([(signs * d)[:, None], rows['labels'][:, :, None] * priv], axis=1)
    steps, _ = encode(ids, w, bank, params)
    stats, _ = score(rows, {k: steps[k] for k in ('bands', 'duals', 'raw', 'reflect', 'base')})
    controls = {k: [v['wins'], v['net'], v['private']] for k, v in stats.items()}
    return (ids, w, basis(ids, w, bank), diff, abs(steps['raw']).sum(1)), controls


def replay(axes, frozen, host, origin, dest):
    ids, w, x, diff, mass = host
    states = np.stack([sample(ids, w, x, a, diff, mass) for a in axes])
    source = decode(frozen).sum(-2)
    target = decode(states).sum(-2)
    check(len(axes) == 2 and source.shape == target.shape, 'Bank shape')
    tables, learned = {}, {}
    for k, s, t in zip(ARMS, source, target, strict=True):
        learned[k], tables[k] = compare(s, t, origin, dest)
    passed = all(x['passed'] for x in tables.values())
    return dict(learned=learned, tables=tables, passed=passed), states
