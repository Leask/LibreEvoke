"""Partition token-level training directions without changing features."""

import numpy as np

from l1_encode import check
from l1180_actionvalue import ARMS as PRIOR

NEW = ('eligible', 'indirect', 'eligible_null', 'eligible_reverse', 'eligible_feasible')
ARMS = (*PRIOR, *NEW)


def split(whole, norm, direct, size):
    rest = whole * norm - direct * size
    length = np.linalg.norm(rest, axis=0)
    check((length > 1.e-10 * norm).all(), 'Insufficient indirect evidence')
    unit = rest / length
    cosine = (direct * unit).sum(0)
    a, b = size / norm, length / norm
    check(np.allclose(a * a + b * b + 2 * a * b * cosine, 1., rtol=0., atol=1.e-10), 'Projection')
    return unit, dict(ratio=a[:8].tolist(), rest=b[:8].tolist(), cosine=cosine[:8].tolist())


def separate(token, pos, peak, contrast):
    valid = token[pos] >= 0
    use = peak[pos]
    check(not (use & ~valid).any(), 'Unmapped supervision')
    full = np.abs(contrast[valid]).sum(0)
    share = np.abs(contrast[use]).sum(0) / full
    check(np.isfinite(share).all() and (share <= 1. + 1.e-10).all(), 'Reward mass')

    def count(mask):
        return np.count_nonzero(contrast[mask], axis=0).tolist()

    return contrast * use[:, None], dict(all=count(valid), direct=count(use), mass=share.tolist())


def screen(table):
    a = table['dual']['arms']
    gate = {k: bool(np.all(np.array(a['eligible']) > np.array(a[k]) + 1.e-12))
            for k in a if k != 'eligible'}
    for task in ('agree', 'ordinary'):
        w = table[task]['arms']
        gate[task] = all(bool((np.asarray(w['eligible'][0]) + 1.e-12 >= w[k][0]).all())
                         for k in ('lexical', 'live', 'soft'))
    return gate
