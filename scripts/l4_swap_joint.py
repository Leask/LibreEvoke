"""L4.20: distinguish useful isolated moves from jointly safe moves."""

from pathlib import Path
import sys

import numpy as np

from l4_kp_eval import measure
from l4_ladder import load
from l4_repair import verified
from l4_run import check, save
from l4_swap import (EPS, PANELS, ROLES, SEEDS, inputs, legal, matches,
                     panel, replay)
from l4_switch import cost


def guard(m):
    return ((m['own'] > EPS) & (m['loss'] == 0) & (m['exits'] == 0)
            & (m['visits'] <= 0))


def choose(value, mask, work):
    """Return (document, rank to remove, incoming slot); no-op is implicit."""
    v = np.where(mask & (value > EPS), value, -np.inf)
    best = v.max((1, 2), keepdims=True)
    ties = np.isfinite(v) & (v >= best - EPS)
    d = np.flatnonzero(ties.any((1, 2)))
    index = np.where(ties, work, np.inf).reshape(len(v), -1).argmin(1)[d]
    k, a = np.divmod(index, v.shape[2])
    return d, k, a


def replace(slots, moves):
    d, k, a = moves
    check(len(np.unique(d)) == len(d) and not (slots[d] == a[:, None]).any(),
          'Not a single swap')
    result = slots.copy()
    result[d, k] = a
    return result


def subset(moves, ix):
    return tuple(x[ix] for x in moves)


def conflicts(q, t, seed, moves):
    d, k, a = moves
    b = t[f'S{seed}'][d, k]
    query, signed, amp = matches(q, t, seed)

    def impact(j):
        return query[:, signed[d, j]].toarray().T * amp[d, j, None]

    return impact(a) != impact(b)


def disjoint(touches, priority):
    """At most one changed score per observed query; empty footprints pass."""
    busy = np.zeros(touches.shape[1], bool)
    take = np.zeros(len(touches), bool)
    for i in np.argsort(-priority, kind='stable'):
        if not (touches[i] & busy).any():
            busy |= touches[i]
            take[i] = True
    return take


def protection(rows, original, new):
    loss = exits = repairs = 0
    for row, x, y in zip(rows, original, new, strict=True):
        p, n = (np.array(row[k], int) for k in ('positive', 'negative'))
        won = x[p, None] > x[n]
        now = y[p, None] > y[n]
        loss += int((won & ~now).sum())
        repairs += int((~won & now).sum())
        old100 = np.argsort(-x, kind='stable').argsort()[p] < 100
        new100 = np.argsort(-y, kind='stable').argsort()[p] < 100
        exits += int((old100 & ~new100).sum())
    return dict(loss=loss, repairs=repairs, exits=exits)


def joint(rows, q, t, seed, unit, m, moves, masked=False):
    slots = t[f'S{seed}']
    if masked:
        moves = subset(moves, t[f'E{seed}'][moves[0]])
    src, work = replay(q, t, seed, unit, slots, masked)
    dst, visits = replay(q, t, seed, unit, replace(slots, moves), masked)
    before, after = (measure(x, rows)[:, :2] for x in (src, dst))
    roles = {k: float(m[k][moves].sum()/len(rows)) for k in ROLES}
    gain = float((after - before)[:, 0].mean())
    delta = visits.sum() - work.sum()
    check(delta == m['visits'][moves].sum(), 'Posting visit drift')
    record = dict(
        moved=len(moves[0]), touched=int(np.any(src != dst, axis=1).sum()),
        multiple=int(((src != dst).sum(1) > 1).sum()),
        isolated=sum(roles.values()), gain=gain, interaction=gain-sum(roles.values()),
        roles=roles, recall=float((after - before)[:, 1].mean()),
        prior_work=cost(work), work=cost(visits), extra=int(delta),
        F_before=protection(rows, q['base'], src)['loss'],
        F_after=protection(rows, q['base'], dst)['loss'],
        **protection(rows, src, dst))
    # Two directions contiguous within family; frame blocks are stacked.
    family = np.stack([before, after]).reshape(2, 2, -1, 2, 2).mean((1, 3))
    return record, family


def analyze(rows, q, t, seed, unit, m):
    net = sum(m[k] for k in ROLES)
    ok = legal(t[str(seed)], t[f'S{seed}'])
    good = ok & guard(m) & (net > EPS)
    check(not (net[~ok] != 0).any(), 'Illegal edits')
    out = dict(feasible=int(good.sum()), own_negative=int(
        ((m['own'] > EPS) & (net < -EPS)).sum()))
    for name, value, mask in [('own', m['own'], ok), ('net', net, ok),
                              ('safe', net, good)]:
        moves = choose(value, mask, m['visits'])
        result, _ = joint(rows, q, t, seed, unit, m, moves)
        result['no_own'] = int((m['own'][moves] <= EPS).sum())
        out[name] = result
    take = disjoint(conflicts(q, t, seed, moves), net[moves])
    distinct = subset(moves, take)
    control, _ = joint(rows, q, t, seed, unit, m, distinct)
    check(abs(control['interaction']) < EPS and not control['multiple']
          and not control['exits'] and not control['loss'], 'Disjoint guard')
    out['distinct'] = control
    out['masked'] = joint(rows, q, t, seed, unit, m, moves, True)[0]
    return out


def main(out, name, pin):
    src, info = verified(name, pin)
    t, unit, bank, latest = inputs(*info['source'])
    report = {}
    for label in PANELS:
        rows, q = panel(bank, latest, label)
        for seed in SEEDS:
            tag = f'{label}{seed}'
            report[tag] = analyze(rows, q, t, seed, unit, load(src, tag))
    gains = {label: float(np.mean([report[f'{label}{seed}']['safe']['gain']
                                   for seed in SEEDS])) for label in 'abc'}
    control = float(np.mean([v['distinct']['gain'] for k, v in report.items()
                             if k[0] in 'abc']))
    save(out / 'summary.json', dict(source=[name, pin], panels=report, gains=gains,
                                    control=control, ready=min(gains.values()) > .001
                                    and control > .001))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
