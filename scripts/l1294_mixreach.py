"""Sharp paired hybrid endpoints on the balanced query grid."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1220_pairnoise import grid
from l1293_pairhybrid import ARMS, PILOT

CELLS = ('word_a', 'word_b', 'gram_a', 'gram_b')
FIELDS = ('base', 'ceiling', 'repairs', 'floor', 'net', 'best_net', 'worst_net',
          'fixed', 'opposed', 'tied', 'supported', 'safe', 'new', 'lost', 'sides')


def outcomes(m):
    good = np.all(m > 0., axis=-1)
    wrong = np.all(m < 0., axis=-1)
    return good, good.astype(int) - wrong.astype(int)


def margins(semantic, signs, lexical, scale):
    """Margins indexed by episode, view, side and comparison."""
    gap = (lexical[:, :, :, 0, 0] - lexical[:, :, :, 1, 0]) * signs[None]
    shift = gap[:, None] * scale.T[:, :, None, None]
    offsets = shift.reshape(4, -1, 2, 3).transpose(1, 0, 2, 3)
    return semantic.reshape(-1, 1, 2, 3) + offsets, offsets


def endpoints(rows, semantic, signs):
    w, ids, private, target = evidence(rows)
    y = np.column_stack([rows['target'], -rows['target']]).ravel()
    check(np.array_equal(signs, np.column_stack([y, rows['labels']])), 'Labels')
    columns = np.concatenate([target[:, None], private], axis=1) * signs[:, :, None]
    native = (w[:, None] * columns).sum(-1)
    check(np.array_equal(native, semantic[:, :, ARMS.index('base')]), 'Base')
    step = grid(ids, w, columns[:, 0, :, None])(np.ones(1))
    for delta in (step, -step):
        after = w + delta
        check((after > 0).all() and np.array_equal(after, after.astype('e')), 'Encoding')
        check((abs(delta) <= .25 * w).all() and not delta.sum(1).any(), 'Cap')
    check((abs(step).sum(1) > 0.).all(), 'Empty motion')
    effect = (step[:, None] * columns).sum(-1)
    check(((abs(semantic[:, 0] - native[:, :1])) <= effect[:, :1]).all(), 'Endpoint')
    return native, step, effect


def measure(base, effect, offset, actual):
    delta = effect.reshape(-1, 1, 2, 3)
    lo, hi = base - delta, base + delta
    m = base[:, :, :, 0]
    b, p = outcomes(m)
    l, s = outcomes(lo[:, :, :, 0])
    h, t = outcomes(hi[:, :, :, 0])
    student, _ = outcomes(actual[:, :, :, 0])
    private_loss = ((base[:, :, :, 1:] > 0.) & (hi[:, :, :, 1:] <= 0.)).any((2, 3))
    repairs = h & ~b
    eligible = (m <= 0.) & (hi[:, :, :, 0] > 0.)
    bins = np.sign(offset[:, :, :, 0])
    counts = [((bins == v) & eligible).sum(2) for v in (-1, 0, 1)]
    switches = ((m > 0.) != (actual[:, :, :, 0] > 0.)).sum(2)
    totals = np.stack([b, h, repairs, l, p, t, s, (h == l) & (t == s), *counts,
                       repairs & ~private_loss, student & ~b, b & ~student, switches], axis=2)
    learned = {k: dict(zip(FIELDS, v.tolist(), strict=True))
               for k, v in zip(CELLS, totals.sum(0), strict=True)}
    clean = ~private_loss.any(1)
    common = repairs.all(1)
    mixed = h.all(1) & b.any(1) & ~b.all(1)
    silent = (bins[:, 0] == 0.).all(1)
    summary = dict(episodes=len(b), any=int(repairs.any(1).sum()), common=int(common.sum()),
                   safe=int((common & clean).sum()), mixed=int(mixed.sum()),
                   quiet=int((common & silent).sum()), private_lost=int((~clean).sum()),
                   captured=int((common & student.all(1)).sum()),
                   word=int(repairs[:, :2].all(1).sum()), gram=int(repairs[:, 2:].all(1).sum()))
    return learned, summary


def evaluate(rows, semantic, signs, lexical, scale):
    native, step, effect = endpoints(rows, semantic, signs)
    baseline, offsets = margins(native, signs, lexical, scale)
    student, _ = margins(semantic[:, :, ARMS.index('dd')], signs, lexical, scale)
    learned, summary = measure(baseline, effect, offsets, student)
    m = native[:, 0].reshape(-1, 2)
    r = effect[:, 0].reshape(-1, 2)
    lo, p = outcomes(m - r)
    hi, t = outcomes(m + r)
    summary.update(pure=int((hi & ~outcomes(m)[0]).sum()), sensitive=int(((lo != hi) | (p != t)).sum()))
    return learned, summary, dict(step=step, effect=effect, baseline=baseline)
