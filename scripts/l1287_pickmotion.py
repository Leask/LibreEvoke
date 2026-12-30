"""Cross motion identity and orientation on disjoint product halves."""

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics, perturb
from l1248_halfcross import EPS, FIELDS, PILOT
from l1251_farvote import screen

MENU = ('hh', 'hb', 'bh', 'bb', 'uh', 'ub', 'fair', 'anti_hh', 'anti_bb')
ARMS = (*MENU, 'raw', 'reflect', 'full', 'base')
CONTROLS = ('bh', 'bb', 'uh', 'fair', 'anti_hh', 'anti_bb', 'raw', 'reflect', 'base')


def options(response):
    h, b = response.T
    ties = abs(response) >= abs(response).max(0) - EPS
    a, c = (ties / ties.sum(0)).T
    u = np.full_like(a, 1. / len(a))

    def weigh(axis, y):
        positive = np.where(abs(y) <= EPS, .5, y > 0.)
        return np.concatenate([axis * positive, axis * (1. - positive)])

    chooser = [(a, h), (a, b), (c, h), (c, b), (u, h), (u, b),
               (u, np.zeros_like(h)), (a, -h), (c, -b)]
    probs = np.stack([weigh(x, y) for x, y in chooser])
    check(np.max(abs(probs.sum(1) - 1.)) < EPS, 'Probability')
    active = (abs(response).max(0) > EPS).all()
    counts = [active, active and not np.array_equal(a, c),
              active and ties[:, 0].sum() > 1, active and ties[:, 1].sum() > 1]
    return probs, np.array(counts, dtype=np.int32)


def contrasts(values):
    # Average half transfers at the query level before resampling.
    rows = (values - values[:, :, -1:]).mean(1)
    learned = {name: dict(zip(FIELDS, v.tolist(), strict=True))
               for name, v in zip(ARMS, rows.mean(0), strict=True)}
    hh, hb, bh, bb = rows[:, :4, 2:].transpose(1, 0, 2)
    identity = .5 * ((hh - bh) + (hb - bb))
    orientation = .5 * ((hh - hb) + (bh - bb))
    check(np.allclose(identity + orientation, hh - bb, rtol=0., atol=EPS), 'Factorization')
    controls = rows[:, [ARMS.index(k) for k in CONTROLS], 2:]
    diff = np.concatenate([identity[:, None], hh[:, None] - controls], axis=1)
    factors = np.stack([identity, orientation], axis=1)
    result = screen(diff)
    return dict(learned=learned, factors=factors.mean(0).tolist(),
                screen=result, gate=result['passed'])


def evaluate(data, axes, old):
    rows, menus, switches = [], [], []
    for r, (docs, grade) in enumerate(lists(data)):
        w, raw = data['qw'][r].astype(float), data['step'][r]
        delta = perturb(data['qi'][r], w, r)
        check((abs(delta).sum(1) == abs(raw).sum()).all(), 'Equal cost')
        unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
        code = (delta / unit).astype(np.int16)
        check(np.array_equal(code * unit, delta), 'Menu archive')
        menus.append(code)
        scores = docs @ np.vstack([w + delta, w - delta]).T
        observed = [metrics(scores[i::2], grade[i::2]) for i in (0, 1)]
        parts = []
        for side in (0, 1):
            votes = axes[r, side, [0, 7]]
            probs, counts = options(delta @ votes.T)
            switches.append(counts)
            values = probs @ np.column_stack([observed[side], observed[1 - side]])
            # Frozen L1.251: raw, reflected raw, unrestricted human, no change.
            parts.append(np.vstack([values, old[r, side, [9, 10, 0, 11]]]))
        rows.append(parts)
    values = np.asarray(rows)
    counts = np.stack(switches).reshape(len(rows), 2, 4)
    info = dict(counts=counts.sum((0, 1)).tolist(), **contrasts(values))
    return info, dict(values=values, menu=np.stack(menus), counts=counts)
