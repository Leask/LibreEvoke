"""L3.12: optimizer regret at fixed support, not a ranking or selection rule."""

from base64 import b64decode
from itertools import combinations
import json
import math
import sys

import numpy as np

from l3_supply import require
from l3_supply_run import sha
from l3_train_pairs import ARMS, SEEDS
from l3_train_spectrum import LEARNED, unpack


CAP = .25
EPS = 1.e-10
SHRINK = CAP / (CAP + 2.e-12)


def history(packet):
    """Original receiver authenticates the terminal, matrices and schedules."""
    unpack(packet)
    doc = json.loads(b64decode(packet['receipt'], validate=True))['result']
    require(set(packet['epochs']) == {k + '.json' for k in LEARNED}, 'Trace inventory')
    traces = {}
    for key in LEARNED:
        item = doc['fits'][key]
        name = key + '.json'
        raw = b64decode(packet['epochs'][name], validate=True)
        require(sha(raw) == doc['files'][name], 'Trace digest')
        x = np.asarray(json.loads(raw), dtype=np.float64)
        require(x.shape == (9, 2) and np.isfinite(x).all()
                and x.min() >= 0. and x[0, 1] == 0. and x[:, 1].max() <= CAP + 1.e-12
                and (x[0, 0], x[-1, 0], x[-1, 1]) == (item['start'], item['end'], item['norm']),
                'Trace identity')
        traces[key] = x.tolist()
    return doc['fits'], traces


def risk(row, protect):
    """Same labels, temperature and examples; undo only the quadratic guard."""
    return row['end'] + .5 * (int(protect) - int(row['protect'])) * row['drift_rms'] ** 2


def chord(left, right):
    """Best guaranteed protected value via reverse triangle, not actual interpolation."""
    a, r = left
    b, s = right
    curve = (r - s) ** 2
    if not curve:
        return min(a, b)
    t = min(1., max(0., .5 + (a - b) / curve))
    return (1. - t) * a + t * b - .5 * t * (1. - t) * curve


def paired(fits):
    """Post-hoc cross-check only: measured in the common human outcome space."""
    pairs = {}
    for arm in ARMS:
        for seed in SEEDS:
            raw, guarded = (fits[f'{seed}-{p}-{arm}'] for p in (0, 1))
            item = dict(risk_drop=risk(raw, False) - risk(guarded, False),
                        human_drop=raw['true_loss'] - guarded['true_loss'],
                        rms_drop=raw['drift_rms'] - guarded['drift_rms'])
            for group in ('fine', 'coarse'):
                counts = [1024 * x[group]['rate'] for x in (raw, guarded)]
                require(all(0. <= v <= 1024 and int(2 * v) == 2 * v for v in counts),
                        'Half wins')
                item[group] = counts[1] - counts[0]
            pairs[f'{seed}-{arm}'] = item
    return pairs

def inspect(fits, traces):
    by_head, summary = {}, {}
    for arm in ARMS:
        group = [key for key in LEARNED if fits[key]['arm'] == arm]
        require(len(group) == 6, 'Missing paired fits')
        initial = max(fits[key]['start'] for key in group)
        require(all(abs(fits[key]['start'] - initial) < 1.e-12 for key in group),
                'Different initialization')
        for key in group:
            row = fits[key]
            guard = row['protect']
            losses, radii = zip(*traces[key], strict=True)
            seed = row['seed']
            if arm == 'both':
                require(abs(row['true_loss'] - risk(row, False)) < 1.e-12, 'Risk mismatch')
            points = [(initial, 0.)]
            for other in group:
                m = fits[other]
                rms = SHRINK * m['drift_rms'] if guard else 0.
                bound = SHRINK * risk(m, False) + (1. - SHRINK) * initial + .5 * rms ** 2
                points.append((bound, rms))
            best_pair = min(chord(x, y) for x, y in combinations(points, 2))
            best_final = min(x[0] for x in points)
            matching = [k for k in group if fits[k]['protect'] == guard]
            earlier = min(value for k in matching for value, _ in traces[k])
            feasible = SHRINK * earlier + (1. - SHRINK) * initial
            final = row['end']
            record = dict(total=initial - final, last=losses[-2] - final,
                          increases=sum(y > x + EPS for x, y in zip(losses, losses[1:])),
                          first_cap=next((j for j, r in enumerate(radii) if r >= CAP - EPS), None),
                          earlier=max(0., final - min(losses)),
                          same_trace=max(0., final - feasible),
                          same_seed_guard=final - risk(fits[f'{seed}-{int(not guard)}-{arm}'], guard),
                          endpoint=max(0., final - best_final), chord=max(0., final - best_pair),
                          floor=max(0., final - min(feasible, best_pair)))
            if arm == 'both':
                blind = fits[f'{seed}-{int(guard)}-blind']
                size = blind['true_loss'] + .5 * int(guard) * blind['drift_rms'] ** 2 - final
                record.update(label_contrast=size, material=record['floor'] >= abs(size) + EPS)
            by_head[key] = record
        for guard in (0, 1):
            items = [by_head[f'{s}-{guard}-{arm}'] for s in SEEDS]
            summary[f'{guard}-{arm}'] = dict(
                last=[x['last'] for x in items], floors=[x['floor'] for x in items],
                reached=[x['first_cap'] for x in items],
                rises=sum(x['increases'] for x in items),
                witnessed=sum(x['floor'] > EPS for x in items),
                **(dict(material=all(x['material'] for x in items)) if arm == 'both' else {}))
    return dict(heads=by_head, summary=summary, traces=traces, pairs=paired(fits))


def bracket(matrix, objective, steps=24):
    """One spectral-ball certificate for a differentiable convex objective.

    objective takes a fixed matrix and returns loss and full gradient. The
    upper bound is a supporting-plane gap. The feasible decrease evaluates
    the original loss along one segment; it does not bound ranking error.
    """
    w = np.asarray(matrix, dtype=np.float64)
    require(w.ndim == 2 and w.size > 0 and np.isfinite(w).all()
            and np.linalg.norm(w, 2) <= CAP + 1.e-12 and type(steps) is int
            and 0 <= steps <= 48, 'Domain')
    w = w * SHRINK
    value, grad = objective(w)
    require(math.isfinite(value) and grad.shape == w.shape and np.isfinite(grad).all(), 'Gradient')
    u, singular, vh = np.linalg.svd(grad, full_matrices=False)
    upper = float(np.sum(w * grad) + CAP * singular.sum())
    corner = -(CAP * SHRINK) * (u @ vh)
    require(upper >= -1.e-11 and np.linalg.norm(corner, 2) <= CAP, 'Oracle')
    delta = corner - w
    tangent = upper
    rate, best, lo, hi = 0., value, 0., 1.
    for i in range(steps + 1):
        t = 1. if not i else (lo + hi) / 2
        trial, g = objective(w + t * delta)
        require(math.isfinite(trial) and g.shape == w.shape and np.isfinite(g).all(),
                'Nonfinite evaluation')
        slope = float(np.sum(g * delta))
        require(trial >= value + t * float(np.sum(grad * delta)) - EPS
                and value >= trial - t * slope - EPS, 'Convexity witness')
        # Each existing tangent bounds the same optimum over the entire ball.
        trial_gap = np.sum((w + t * delta) * g) + CAP * np.linalg.norm(g, 'nuc')
        require(trial_gap >= -1.e-11 and math.isfinite(trial_gap), 'Supporting plane')
        upper = min(upper, float(value - trial + trial_gap))
        if trial < best:
            best, rate = trial, t
        if slope <= 0:
            if t == 1.:
                break
            lo = t
        else:
            hi = t
    require(value - best <= upper + EPS, 'Inconsistent bounds')
    return dict(start=value, lower=value - best, upper=max(value - best, upper),
                tangent=max(0., tangent), step=rate)


def fixed_objective(data, signs, field, scale, protect):
    """Adapt the original learner without a new loss, minibatches or optimizer."""
    import torch
    from l3_train_learn import objective

    def run(w):
        matrix = torch.tensor(w, dtype=torch.double, device='cpu', requires_grad=True)
        cost = objective(data, signs, field, matrix, scale, protect)
        grad, = torch.autograd.grad(cost, matrix)
        return float(cost.detach()), grad.numpy()

    return run


if __name__ == '__main__':
    print(json.dumps(inspect(*history(json.load(sys.stdin))), sort_keys=True, allow_nan=False))
