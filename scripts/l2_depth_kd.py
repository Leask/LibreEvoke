"""L2.73: convex supervision of a single-pass sparse query adjustment."""

import numpy as np
from scipy.special import expit


P = 11
RADIUS = .5 / np.sqrt(P)
ARMS = ('Depth', 'Final', 'Human', 'Wrong')


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def features(weights, u, v, agreement):
    """Rows are retained atoms; columns of u,v are valid token positions."""
    k = len(weights)
    checked(u.shape == v.shape == (k, len(agreement)) and k and len(agreement), 'Size')
    checked(np.all(weights > 0.), 'Weight')
    index = u.argmax(axis=1)
    now = u.max(axis=1)
    mid = v[np.arange(k), index]
    x = np.column_stack([np.log(weights), now, u.mean(1), u.std(1), mid,
                         v.max(1), v.mean(1), v.std(1), now - mid, v.max(1) - mid, agreement[index]])
    x -= x.mean(0)
    span = abs(x).max(axis=0)
    x /= np.where(span > 0., span, 1.)
    x -= np.average(x, axis=0, weights=weights)
    x *= .5
    checked(np.isfinite(x).all() and abs(x).max() <= 1. + 1.e-12, 'Features')
    return x


def moves(x, beta, arm):
    checked(arm in ARMS and beta.shape == (P,) and np.linalg.norm(beta) <= RADIUS + 1.e-12, 'Beta')
    width = 4 if arm == 'Final' else P
    a = 1. + x[:, :width] @ beta[:width]
    checked(a.min() >= .5 - 1.e-12 and a.max() <= 1.5 + 1.e-12, 'Trust region')
    return a


def contrast(h, known):
    checked(h.ndim == 1 and np.isfinite(h).all(), 'Scores')
    mask = np.ones(len(h), dtype=bool)
    mask[known] = False
    ids = np.flatnonzero(mask)
    checked(len(ids) >= 32, 'Missing competitors')
    return ids[np.argsort(-h[ids], kind='stable')[:32]]


def design(h, a, grades, teacher):
    """First 32 rows are background; subsequent rows are explicit grades."""
    checked(h.shape == (32 + len(grades),) and a.shape == (len(h), P), 'Documents')
    checked(teacher.shape == (32, 2) and np.all(np.isin(grades, [0, 1])), 'Targets')
    s = .1 * np.sqrt(np.mean(h[:32] ** 2))
    sd = teacher.std(0)
    checked(s > 0. and sd.min() > 0., 'Scale')
    x = np.column_stack([h, a]) / s
    hi, lo = np.where(grades[:, None] > grades)
    checked(len(hi) > 0, 'No preference')
    pairs = x[32 + hi] - x[32 + lo]
    base = x[:32] - x[:32].mean(0)
    scores = (teacher - teacher.mean(0)) / sd
    residual = np.column_stack([base[:, [0]] - scores, base[:, 1:]])
    checked(np.isfinite(pairs).all() and np.isfinite(residual).all(), 'Nonfinite')
    return pairs, residual


def assemble(items, arm):
    """Average human pairs within question, then equally across questions."""
    checked(arm in ARMS and len(items), 'Model')
    pairs, residual = zip(*items, strict=True)
    p = np.vstack(pairs)
    w = np.concatenate([np.full(len(a), 1. / (len(items) * len(a))) for a in pairs])
    e = np.vstack(residual)
    checked(e.shape == (32 * len(items), P + 2), 'Residual shape')
    if arm == 'Final':
        p[:, 5:] = e[:, 6:] = 0.
    return p[:, 0], p[:, 1:], w, e[:, :2], e[:, 2:]


def objective(items, arm):
    h, a, w, e, b = assemble(items, arm)
    m = np.eye(P)
    c = np.zeros(P)
    offset = 0.
    if arm != 'Human':
        y = e[:, int(arm == 'Wrong')]
        m += b.T @ b / len(b)
        c = b.T @ y / len(b)
        offset = .5 * float(y @ y) / len(b)
    lip = np.linalg.eigvalsh(m + .25 * (a.T * w) @ a)[-1]

    def evaluate(beta):
        z = h + a @ beta
        loss = float(w @ np.logaddexp(0., -z))
        grad = m @ beta + c - a.T @ (w * expit(-z))
        total = loss + offset + beta @ c + .5 * (beta @ m @ beta)
        return total, grad

    def audit(beta):
        sq = .5 * np.mean((e + (b @ beta)[:, None]) ** 2, axis=0)
        return dict(human=float(w @ np.logaddexp(0., -(h + a @ beta))),
                    teacher=float(sq[0]), wrong=float(sq[1]), norm=float(np.linalg.norm(beta)))

    return evaluate, audit, lip


def project(z):
    return z / max(1., np.linalg.norm(z) / RADIUS)


def fit(items, arm):
    evaluate, audit, lip = objective(items, arm)
    beta = np.zeros(P)
    prev = np.inf
    for i in range(20001):
        loss, grad = evaluate(beta)
        checked(loss <= prev + 1.e-11, 'Descent')
        nxt = project(beta - grad / lip)
        norm = float(lip * np.linalg.norm(nxt - beta))
        if norm <= 1.e-7:
            return beta, dict(steps=i, objective=float(loss), mapping=norm, **audit(beta))
        beta, prev = nxt, loss
    raise ValueError('No convergence')


def decision(rows):
    current = rows['Depth']
    human = current['human'] < rows['Hybrid']['human']
    auxiliary = current['teacher'] < rows['Hybrid']['teacher']
    control = current['teacher'] < rows['Wrong']['teacher']
    return dict(human=human, auxiliary=auxiliary, control=control, advance=human and auxiliary and control)
