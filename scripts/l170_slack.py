"""Spare-range contextual calibration preserving document band totals."""

import numpy as np

from l1_encode import check


def adjust(d, band, coef, pos, t, grouped=True):
    check(d.nnz == len(band) == len(pos), 'Size')
    check(coef.shape == (9,) and min(coef) >= .5 and max(coef) <= 1.5, 'Bounds')
    check(np.max(np.abs(t)) <= 1. and pos.min() >= -1 and pos.max() < len(t), 'Gate')
    output = d.copy()
    counts = np.zeros(3, dtype=np.int64)
    for i in range(0, d.shape[0], 1024):
        j = min(i + 1024, d.shape[0])
        sl = slice(d.indptr[i], d.indptr[j])
        row = np.repeat(np.arange(j - i), np.diff(d.indptr[i:j + 1]))
        group = row * 9 + band[sl] if grouped else row
        mass = d.data[sl].astype(float)
        c = coef[band[sl]]
        slack = np.minimum(c - .5, 1.5 - c) * (pos[sl] >= 0)
        gate = t[pos[sl]].astype(float)
        weights = mass * slack
        total = np.bincount(group, weights)
        value = np.bincount(group, weights * gate)
        mean = np.divide(value, total, out=np.zeros_like(total), where=total > 0)
        delta = .5 * slack * (gate - mean[group])
        m = c + delta
        check(m.min() >= .5 - 1.e-12 and m.max() <= 1.5 + 1.e-12, 'Overflow')
        check(np.abs(np.bincount(group, mass * delta)).max() < 1.e-10, 'Mass leak')
        new = (mass * m).astype('e')
        check(np.isfinite(new).all() and new.min() > 0., 'Lost support')
        output.data[sl] = new
        counts += [(slack > 0.).sum(), (abs(delta) > 1.e-12).sum(),
                   (new != (mass * c).astype('e')).sum()]
    return output, counts.tolist()


def wind(score, old, ix):
    def margin(s):
        return s[ix[:, ::2]] - s[ix[:, 1::2]]

    left, right = margin(score), margin(old)
    return dict(changed=int((np.abs(left - right) > 1.e-12).any(1).sum()),
                crossed=int(((left > 0.) != (right > 0.)).any(1).sum()))
