"""Measure direction reliability before adding any unjudged competitions."""

import numpy as np

from l1_encode import check, digest
from l15_slates import DATA, receipt
from l17_teacher import CAL, CHUNK, LIMIT, SHIFT
from l17_utility import I, J, LEVEL, normalize


def teacher():
    info = receipt('teacher')
    check(info['fit'] == digest(SHIFT / DATA / 'fit.npz'), 'Teacher alignment')
    rows = []
    for a in range(0, LIMIT, CHUNK):
        path = DATA / f'fit-{a}.npy'
        check(digest(path) == info['files'][path.name]['sha'], 'Score drift')
        rows.append(np.load(path))
    return np.vstack(rows)


def accuracy(mask, teacher_gap, y):
    selected = mask & (y[:, I] != y[:, J])
    correct = (teacher_gap > 0) == y[:, I]
    n = selected.sum(1)
    values = (selected & correct).sum(1)[n > 0] / n[n > 0]
    if not len(values):
        return dict(n=0, pairs=0, passed=False)
    draws = np.random.default_rng(41).choice(values, size=(4000, len(values)))
    ci = np.quantile(draws.mean(1), [.025, .975]).tolist()
    return dict(mean=float(values.mean()), ci=ci, pairs=int(n.sum()), n=len(values),
                passed=len(values) >= 30 and ci[0] > .5)


def random_mask(eligible, selected):
    rng = np.random.default_rng(17)
    mask = np.zeros_like(eligible)
    for i, count in enumerate(selected.sum(1)):
        mask[i, rng.choice(np.flatnonzero(eligible[i]), count, replace=False)] = True
    return mask


def calibrate(ds, scores, cal=CAL):
    b, y, known = [ds[k][:len(scores)] for k in ('start', 'gains', 'judged')]
    gap = scores[:, I] - scores[:, J]
    candidate = ((I < 10) & (b[:, I] - b[:, J] < .5) & (abs(gap) >= 2.))
    both = known[:, I] & known[:, J]
    eligible = candidate & ~both
    eligible[:cal] = False
    passed = np.zeros_like(eligible)
    audit = {}
    for k, direction in [('keep', gap > 0), ('reverse', gap < 0)]:
        mask = (candidate & both & direction)[:cal]
        rows = [accuracy(mask, gap[:cal], y[:cal] >= v) for v in LEVEL]
        if all(row['passed'] for row in rows):
            passed |= direction
        audit[k] = rows
    selected = eligible & passed
    masks = {'ALL': eligible}
    if 0 < selected.sum() < eligible.sum():
        masks.update(SEL=selected, RND=random_mask(eligible, selected))
    check(eligible.any() and not (eligible & both).any(), 'Bad teacher support')
    aux = {key: normalize(mask) * np.sign(gap) for key, mask in masks.items()}
    if selected.any() and (gap[selected] > 0).all():
        # Reproduce SEL's budget and sign without teacher-based pair choice.
        pool = ((I < 10) & (b[:, I] - b[:, J] < .5) & ~both)
        extra = random_mask(pool, selected)
        masks['KEEP'] = extra
        aux['KEEP'] = normalize(extra)
    return aux, dict(cells=audit, selected=int(selected.sum()),
                     pairs={k: int(m.sum()) for k, m in masks.items()},
                     queries={k: int(m.any(1).sum()) for k, m in masks.items()})
