"""Fixed-score controls; no fitting or support changes."""

import numpy as np

from l1_encode import check

SEED = 114401
ARMS = ('lexical', 'hard', 'soft', 'teacher', 'a', 'b', 'null_a', 'null_b')


def permute(q, values):
    check(q.shape == values.shape and np.isfinite(values).all(), 'Permutation input')
    rng = np.random.default_rng(SEED)
    ids = np.argsort(q, kind='stable')
    cuts = np.flatnonzero(np.diff(q[ids])) + 1
    result = np.empty_like(values)
    for rows in np.split(ids, cuts):
        result[rows] = values[rng.permutation(rows)]
    return result


def combine(soft, teacher, control, models):
    x = np.stack([soft, teacher, control]).astype(float)
    check(np.isfinite(x).all(), 'Incomplete scores')
    out = {}
    for key, direction in [('a', 'a_to_b'), ('b', 'b_to_a')]:
        m = models[direction]
        w = np.asarray(m['weights'])
        prior = m['model']
        check(w.shape == (2,) and np.all(w > 0.), 'Two positive weights')
        check(np.allclose(w * prior['rms'], prior['standardized'], rtol=0., atol=1.e-12),
              'Scale drift')
        out[key] = x[0] * w[0] + x[1] * w[1]
        out['null_' + key] = x[0] * w[0] + x[2] * w[1]
    return out


def screen(tables, key):
    arms = tables['dual']['arms']
    result = {}
    for name in ('lexical', 'hard', 'soft', 'null_' + key):
        result[name] = bool((np.array(arms[key]) > np.array(arms[name]) + 1.e-12).all())
    for task in ('ordinary', 'agree'):
        panel = tables[task]['arms']
        target = np.array(panel[key][0])
        result[task] = all(np.all(target + 1.e-12 >= panel[base][0])
                           for base in ('lexical', 'soft'))
    return result


def changes(rows, scores):
    def strict(v):
        return (v[rows[:, ::2]] > v[rows[:, 1::2]]).all(1)

    before = strict(scores['soft'])
    out = {}
    for arm in ('teacher', 'a', 'b'):
        now = strict(scores[arm])
        out[arm] = [int((now & ~before).sum()), int((before & ~now).sum())]
    return out
