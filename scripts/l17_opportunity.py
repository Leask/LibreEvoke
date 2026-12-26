"""Post-hoc one-swap opportunity, never a deployable ranking score."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l13_eval import bootstrap
from l13_scores import D
from l15_slates import DATA, OUT, receipt


def proposal(known, b, residual):
    """First crossing within unit scale; adjacent in the judged subsequence."""
    slots = np.flatnonzero(known)
    i, j = slots[:-1], slots[1:]
    margin = b[i] - b[j]
    speed = residual[j] - residual[i]
    eligible = np.flatnonzero((i < 10) & (speed > margin))
    if not len(eligible):
        return None
    k = eligible[(margin[eligible] / speed[eligible]).argmin()]
    return int(i[k]), int(j[k])


def opportunity(ds):
    n = len(ds['ideal'])
    valid = ds['ideal'] > 0
    ds.update(keys=np.arange(n), domains=np.repeat('panel', n))
    trials = []
    for xa, d in zip(ds['residual_XA'], ds['residual_D'], strict=True):
        rows = []
        for i in range(n):
            b, mask = ds['start'][i].astype('d'), ds['judged'][i]
            a, c = [proposal(mask, b, r[i]) for r in (xa, d)]
            vals = []
            for pair in (a, c):
                v = 0.
                if pair and valid[i]:
                    j, k = pair
                    y = ds['gains'][i]
                    v = (y[k] - y[j]) * (D[j] - D[k]) / ds['ideal'][i]
                vals.append(v)
            rows.append([*vals, a is not None, c is not None, a == c])
        trials.append(rows)
    u, v, has_a, has_d, same = np.asarray(trials).transpose(2, 0, 1)
    both = (has_a > 0) & (has_d > 0)
    masks = dict(either=(has_a + has_d > 0), both=both, agree=both & (same > 0),
                 differ=both & (same == 0), both_harm=both & (u < 0) & (v < 0),
                 opposite=both & (u * v < 0))
    counts = {k: int(mask[:, valid].sum()) for k, mask in masks.items()}
    best = np.maximum(0., np.maximum(u, v))
    # The incremental opportunity is after a perfect accept/reject gate
    # on the single model, not after accepting all its suggestions.
    gains = dict(xa=u, d=v, xa_guard=np.maximum(0., u), d_guard=np.maximum(0., v),
                 oracle=best, add_d=best - np.maximum(0., u), add_xa=best - np.maximum(0., v),
                 both_oracle=best * both, both_add_xa=(best - np.maximum(0., v)) * both,
                 both_add_d=(best - np.maximum(0., u)) * both)
    return dict(n=int(valid.sum()), seeds=len(trials), counts=counts, effects={
        k: dict(mean=float(w[:, valid].mean()), ci=bootstrap(ds, w.mean(0)))
        for k, w in gains.items()})


if __name__ == '__main__':
    audit = receipt('audit')
    review = digest(OUT / 'review.json')
    check(receipt('review')['audit'] == digest(OUT / 'audit.json'), 'Expected frozen review')
    result = {}
    for name, entry in audit['panels'].items():
        path = DATA / (name + '-predictions.npz')
        check(digest(path) == entry['sha'], name)
        with np.load(path) as z:
            result[name] = opportunity(dict(z))
    bind(OUT / 'opportunity.json', dict(code=digest(Path(__file__)), review=review,
                                         panels=result))
