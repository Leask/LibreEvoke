"""Human reversals with equal component weights. Margins favor the human winner."""

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l13_data import paired
from l15_slates import DATA, receipt
from l19_head import with_weights

ARMS = ('U', 'O', 'X', 'N', 'A')
GRID = (1., 1. / .75**2, 0., .25, .5, 2.5, 4., 8., 16., 32.)


def path(name):
    file = DATA / (name + '.npz')
    check(digest(file) == receipt('parts')[name]['sha'], name)
    return file


def lexical():
    return sparse.load_npz(path('lq')), sparse.load_npz(path('ld'))


def read(split):
    with np.load(path(split), allow_pickle=False) as z:
        return z['edges'], z['components']


def coords(e):
    return e[:, [0, 0, 1, 1]].ravel(), e[:, [2, 3, 3, 2]].ravel()


def margins(q, d, e):
    r, c = coords(e)
    scores = []
    for a in range(0, len(r), 4096):
        ix = slice(a, a + 4096)
        scores.append(paired(q, d, r[ix], c[ix]))
    v = np.concatenate(scores).reshape(-1, 2, 2).astype('d')
    return v[:, :, 0] - v[:, :, 1]


def weights(groups):
    _, ix, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    return 1. / (len(sizes) * sizes[ix])


def calibrate(sem, lex, groups, alpha):
    scores = []
    w = weights(groups)
    for factor in GRID:
        right = sem + alpha * factor * lex > 0
        scores.append((float(w @ right.all(1)), float(w @ right.mean(1))))
    j = max(range(len(GRID)), key=scores.__getitem__)
    return dict(alpha=alpha * GRID[j], factor=GRID[j], curve=[list(s) for s in scores])


def project(s, l, target, w):
    x = np.column_stack((s.ravel(), l.ravel()))
    root = np.sqrt(np.broadcast_to(w[:, None], s.shape)).reshape(-1, 1)
    coef = np.linalg.lstsq(root * x, root[:, 0] * target.ravel(), rcond=None)[0]
    return (x @ coef).reshape(target.shape)


def targets(sem, lex, w, alpha):
    gap = sem + alpha * lex
    scale = float(np.median(abs(gap)))
    check(scale > 0., 'No usable margin scale')
    r = np.clip(1. - gap / scale, 0., 1.)
    s, l = sem.mean(1, keepdims=True), lex.mean(1, keepdims=True)
    y = r.mean(1, keepdims=True)
    z = y * np.random.default_rng(11103).choice([-1., 1.], size=y.shape)
    cross = np.repeat(y - project(s, l, y, w), 2, axis=1)
    noise = np.repeat(z - project(s, l, z, w), 2, axis=1)
    return .1 * scale, dict(U=r, O=r - project(sem, lex, r, w), X=cross, A=cross, N=noise)


def radial(original, learned):
    check(np.array_equal(original.indptr, learned.indptr) and
          np.array_equal(original.indices, learned.indices), 'Support mismatch')

    def dot(x):
        return np.asarray(original.multiply(x).sum(1)).ravel()

    multiplier = dot(learned) / np.maximum(dot(original), 1.e-12)
    return with_weights(original, original.data * np.repeat(multiplier, np.diff(original.indptr)))


def diagnostic(sem, lex, student, alpha):
    margin = student + alpha * lex
    correct = margin > 0
    wrong = (sem < -1.e-6) & (lex < -1.e-6)
    good = (sem > 1.e-6) & (lex > 1.e-6)
    return dict(joint=correct.all(1), single=correct.mean(1), signed=(margin.mean(1) > 0),
                eligible=(wrong | good).sum(1), fixed=(wrong & (margin > 1.e-6)).sum(1),
                lost=(good & (margin < -1.e-6)).sum(1))
