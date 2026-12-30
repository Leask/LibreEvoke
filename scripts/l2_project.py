"""An offline, per-query feasibility probe. No training or runtime API."""

import numpy as np

from l2_metrics import evaluate, delta


def background(scores, left, right, count=256):
    if (not 0 <= left < right <= len(scores) or count < 1
            or len(scores) - (right - left) < count or not np.isfinite(scores).all()):
        raise ValueError('Selection')
    trial = scores.copy()
    trial[left:right] = -np.inf
    return np.argsort(-trial, kind='stable')[:count]


def target(student, teacher):
    s, t = student - student.mean(), teacher - teacher.mean()
    a, b = np.linalg.norm(s), np.linalg.norm(t)
    if not a or not b:
        return np.zeros_like(s)
    return t * (a / b) - s


def project(x, residual, q):
    if (x.shape != (len(residual), len(q)) or not (q > 0).all()
            or not all(np.isfinite(a).all() for a in (x, residual, q))):
        raise ValueError('Malformed projection')
    centered = x - x.mean(0)
    gram = centered.T @ centered
    reg = np.trace(gram) / len(q)
    if reg == 0. or not np.any(residual):
        return q.copy()
    u = np.linalg.solve(gram + reg * np.eye(len(q)), centered.T @ (residual - residual.mean()))
    out = (q * (1 + u.clip(-.5, .5))).astype(np.float16).astype(float)
    if not np.isfinite(out).all() or (out <= 0).any():
        raise ValueError('Posting budget violation')
    return out


def error(scores, ref, residual):
    diff = scores - ref - residual
    return float(np.mean((diff - diff.mean()) ** 2))


def compare(scores, grade, sizes):
    by_arm = {k: evaluate(x, grade, sizes) for k, x in scores.items()}
    info = {k: dict(ndcg=float(v[:, 0].mean()), strict=float(np.nanmean(v[:, 1])))
            for k, v in by_arm.items()}

    def gap(a, b):
        mask = np.isfinite(by_arm[b][:, 1])
        return dict(ndcg=delta(by_arm[a][:, 0], by_arm[b][:, 0]),
                    strict=delta(by_arm[a][mask, 1], by_arm[b][mask, 1]))

    g = {k: gap(k, 'zero') for k in ('background', 'permuted', 'privileged', 'dense')}
    g['identity'] = gap('background', 'permuted')
    x = g['background']
    checks = dict(gain=x['ndcg']['mean'] >= .002, lower=x['ndcg']['ci'][0] > 0.,
                  identity=g['identity']['ndcg']['mean'] >= .001, strict=x['strict']['mean'] >= 0.)
    return dict(stats=info, gaps=g, checks=checks, eligible=all(checks.values()),
                possible=g['privileged']['ndcg']['mean'] >= .005)
