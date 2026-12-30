"""Independent box reach of two simultaneous human preferences."""

import numpy as np

from l1_encode import check


def support(b, z, lower, upper):
    return b + np.maximum(z * lower, z * upper).sum(-1)


def reachable(b, z, lower, upper):
    check(z.ndim == 3 and b.shape == z.shape[:2] and b.shape[1] == 2, 'Bad margins')
    check(np.all(np.asarray(lower) <= upper), 'Inverted bounds')
    check(np.isfinite(b).all() and np.isfinite(z).all(), 'Non-finite')
    sides = support(b, z, lower, upper).min(1)
    optimum = sides.copy()
    shift = z[:, 0] - z[:, 1]
    for j in range(shift.shape[1]):
        cross = np.flatnonzero(z[:, 0, j] * z[:, 1, j] < 0.)
        t = -z[cross, 1, j] / shift[cross, j]
        mix = z[cross, 1] + t[:, None] * shift[cross]
        offset = b[cross, 1] * (1. - t) + b[cross, 0] * t
        best = support(offset, mix, lower, upper)
        optimum[cross] = np.minimum(optimum[cross], best)
    return optimum, sides


def compare(boxes, base, teacher, ix):
    def oriented(s):
        return s[ix[:, ::2]] - s[ix[:, 1::2]]

    def won(s):
        return (oriented(s) > 0.).all(1)

    old, new = won(base), won(teacher)
    rescue = ~old & new
    counts = dict(n=len(old), old=int(old.sum()), new=int(new.sum()),
                  rescue=int(rescue.sum()), harm=int((old & ~new).sum()))
    output = {}
    for name, (fixed, z, lower, upper) in boxes.items():
        if ix.shape[1] == 4:
            value, one = reachable(oriented(fixed), oriented(z), lower, upper)
        else:
            value = one = support(oriented(fixed), oriented(z), lower, upper).ravel()
        can = value > 1.e-8
        blocked = one < -1.e-8
        conflict = (one > 1.e-8) & (value < -1.e-8)
        near = ~(can | blocked | conflict)
        check((can.astype(int) + blocked + conflict + near == 1).all(), 'Partition')

        def summary(mask):
            return [int((mask & v).sum()) for v in (can, blocked, conflict, near)]

        output[name] = dict(all=summary(np.ones(len(can), bool)), lost=summary(~old),
                            rescue=summary(rescue), harm=summary(old & ~new))
    return dict(counts=counts, boxes=output)
