"""Teach changes in human-consistent response across queries to one document."""

from collections import defaultdict

import numpy as np

from l4_run import check
from l4_wikiqa import digest


def split(rows):
    groups = sorted({r['group'] for r in rows}, key=lambda g: digest('L44:' + g))
    return np.array([groups.index(r['group']) % 4 for r in rows])


def subset(rows, fold, docs):
    inside = np.flatnonzero(split(rows) != fold)
    train = {rows[i]['group'] for i in inside}
    which = [i for i, d in enumerate(docs) if d['group'] in train]
    mapping = {j: k for k, j in enumerate(which)}
    fit = [dict(rows[i], **{k: [mapping[j] for j in rows[i][k]]
                           for k in ('positive', 'negative')}) for i in inside]
    return inside, which, fit


def targets(rows, scores, teacher):
    # Flatten in exactly the positive-then-negative order used by judge_links.
    rates, rescued, signs, refs, temperatures = [], [], [], [], []
    by_doc = defaultdict(list)
    for r, s, t in zip(rows, scores, teacher, strict=True):
        ids = r['positive'] + r['negative']
        high, low = np.ix_(r['positive'], r['negative'])
        check(np.isfinite(t[ids]).all(), 'Missing human comparison')
        order = np.argsort(-s, kind='stable')
        ranks = order.argsort()
        error = ranks[high] > ranks[low]
        fixed = error & (t[high] > t[low])
        for axis, sign in ((1, 1), (0, -1)):
            n = error.sum(axis)
            rates.extend(error.mean(axis))
            rescued.extend(fixed.sum(axis) / n.clip(min=1))
            signs.extend([sign] * len(n))
        for j in ids:
            by_doc[j].append(len(refs))
            refs.append(s[j])
        temperatures.extend([.1 * s[order[:10]].mean()] * len(ids))
    r, p, y = map(np.asarray, (rates, rescued, signs))
    eligible = [idx for idx in by_doc.values() if len(set(y[idx])) == 2]
    check(eligible and min(temperatures) > 0, 'No contrasts')
    loc = np.full((len(eligible), max(map(len, eligible))), -1, int)
    for i, idx in enumerate(eligible):
        loc[i, :len(idx)] = idx
    return dict(r=r, p=p, y=y, loc=loc, refs=np.asarray(refs),
                temperatures=np.asarray(temperatures))


def shuffled(rows, target, seed):
    rng = np.random.default_rng(seed)
    perm = target['p'].copy()
    bands = np.searchsorted([0, 1 / 3, 2 / 3, 1], target['r'])
    start = 0
    for row in rows:
        for group in (row['positive'], row['negative']):
            sl = slice(start, start + len(group))
            for b in range(1, 4):
                idx = start + np.flatnonzero(bands[sl] == b)
                perm[idx] = rng.permutation(perm[idx])
            start += len(group)
    check(start == len(perm), 'Shuffle alignment')
    return perm


def center(values, loc):
    mask = loc >= 0
    v = values[loc] * mask
    return v - mask * (v.sum(1) / mask.sum(1))[:, None]


def supervision(rows, target, seed):
    v = target['r'] * target['y']
    responses = dict(E=v * target['p'], P=v * shuffled(rows, target, seed), R=v)
    loc = target['loc']
    projected = {k: center(x, loc) for k, x in responses.items()}
    moved = np.count_nonzero(np.abs(projected['E'] - projected['P']) > 1e-10)
    check(len(rows) >= 32 and len(loc) >= 32 and moved >= 32
          and all(np.any(np.abs(w) > 1e-10) for w in projected.values())
          and np.count_nonzero(responses['E'] != responses['P']) >= 32,
          'Uninformative control')
    note = dict(documents=len(loc), moved=int(moved), usable=int((loc >= 0).sum()),
                rms={k: float(np.sqrt((w ** 2).sum() / (loc >= 0).sum()))
                     for k, w in projected.items()})
    return responses, note


def objective(target, values, device):
    import torch

    idx = torch.as_tensor(target['loc'], device=device)
    mask = idx >= 0
    size = mask.sum(1)
    refs = torch.as_tensor(target['refs'], device=device)
    temp = torch.as_tensor(target['temperatures'], device=device)
    goal = torch.as_tensor(values, device=device)

    def loss(predicted):
        diff = (predicted - refs) / temp - goal
        v = diff[idx] * mask
        residual = v - mask * (v.sum(1) / size)[:, None]
        return (residual.square().sum(1) / size).mean()

    return loss
