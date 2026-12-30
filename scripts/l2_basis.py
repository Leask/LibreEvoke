"""L2.8a: gradient-informed subspaces with row-Gram matched controls."""

import numpy as np

from l2_fit import panel

ARMS = ('Align', 'Scramble')
PILOT = 32
PERM_SEED = 28001


def capture(g, a):
    basis = np.linalg.qr(a.T, mode='reduced')[0]
    return float(np.square(g @ basis).sum() / np.square(g).sum())


def factors(grad, initial, rng):
    g, a = grad.astype(float), initial.astype(float)
    if (g.ndim != 2 or min(g.shape) < 4 or a.shape != (4, g.shape[1])
            or not np.isfinite(g).all() or not np.isfinite(a).all()
            or np.linalg.matrix_rank(a) != 4):
        raise ValueError('Invalid pilot')
    _, values, right = np.linalg.svd(g, full_matrices=False)
    if values[3] <= values[0] * max(g.shape) * np.finfo(float).eps:
        raise ValueError('No usable fourth direction')
    v = right[:4]
    v *= np.sign(v[np.arange(4), np.argmax(abs(v), axis=1)])[:, None]
    gram = a @ a.T
    aligned = (np.linalg.cholesky(gram) @ v).astype(np.float32)
    null = aligned[:, rng.permutation(a.shape[1])]
    plans = dict(Align=aligned, Scramble=null)
    error, energy = {}, dict(C=capture(g, a))
    for name, item in plans.items():
        x = item.astype(float)
        error[name] = float(np.linalg.norm(x @ x.T - gram) / np.linalg.norm(gram))
        energy[name] = capture(g, x)
    optimum = float(np.square(values[:4]).sum() / np.square(values).sum())
    if (max(error.values()) > 1.e-6 or abs(energy['Align'] - optimum) > 1.e-10
            or energy['Align'] <= max(energy['C'], energy['Scramble'])):
        raise ValueError('Ineffective subspace contrast')
    return plans, dict(error=error, energy=energy, norm=float(np.linalg.norm(g)))


def summaries(rows, grades, baseline, scores):
    cuts = {'pilot': slice(0, PILOT), 'rest': slice(PILOT, None), 'all': slice(None)}
    sizes = np.array([b - a for _, a, b in rows])
    y = np.concatenate([grades[a:b] for _, a, b in rows])
    if len(rows) != 199 or baseline.shape != scores.shape or baseline.shape != y.shape:
        raise ValueError('Training panel mismatch')
    out = {}
    start = int(sizes[:PILOT].sum())
    for key, lists in cuts.items():
        docs = {'pilot': slice(0, start), 'rest': slice(start, None), 'all': slice(None)}[key]
        out[key] = panel(baseline[docs], scores[docs], y[docs], sizes[lists])
    return out
