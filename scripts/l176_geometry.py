"""Gradient transfer diagnostics for three human preference tasks."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l1_encode import check
from l123_bias import balance

TASKS = ('ordinary', 'dual', 'agree', 'sides')


def units(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    check(np.isfinite(norm).all() and norm.min() > 1.e-12, 'Degenerate derivative')
    return x / norm


def project(u, normals):
    """Project u onto the cone n @ x >= 0 for two unit normals."""
    n = units(normals)
    check(n.shape == (2, len(u)), 'Two constraints')
    candidates = [np.zeros_like(u), u]
    for v in n:
        candidates.append(u - v * (v @ u))
    candidates.append(u - np.linalg.lstsq(n, n @ u, rcond=None)[0])
    feasible = [x for x in candidates if (n @ x).min() >= -1.e-9]
    return min(feasible, key=lambda v: np.linalg.norm(v - u))


def summary(train, test):
    a, b = units(train), units(test)
    p = project(a[0], a[1:3])
    retained = float(np.linalg.norm(p))
    normal = p / retained if retained > 1.e-10 else p
    return dict(train=(a @ a.T).tolist(), transfer=(a @ b.T).tolist(),
                baseline=(b @ a[0]).tolist(), retained=retained,
                protected=(b @ normal).tolist(), constrained=(a @ normal).tolist(),
                norms=np.linalg.norm(train, axis=1).tolist())


def tasks(db, paired, take, device):
    out = {}
    for name in TASKS:
        ix = paired['agree'][0] if name == 'agree' else db['dual' if name == 'sides' else name]
        x = ix[take[ix[:, 0]]]
        check(len(x) and take[x].all(), 'Leakage')
        w = balance(db['group'][x[:, 0]])
        out[name] = (torch.as_tensor(x, device=device),
                     torch.as_tensor(w, device=device, dtype=torch.float64))
    return out


def risks(scores, data):
    costs = []
    for name in TASKS:
        ix, wt = data[name]
        diff = scores[ix[:, 1::2]] - scores[ix[:, ::2]]
        if name in ('ordinary', 'sides'):
            loss = softplus(diff).mean(1)
        else:
            loss = torch.logsumexp(torch.cat([torch.zeros_like(diff[:, :1]), diff], dim=1), 1)
        costs.append(wt @ loss)
    return torch.stack(costs)


def derivatives(fn, vec):
    x = vec.detach().clone().requires_grad_(True)
    values = fn(x)
    mat = torch.stack([torch.autograd.grad(v, x, retain_graph=True)[0] for v in values])
    direction = torch.tensor(np.random.default_rng(176).normal(size=len(vec)), device=x.device)
    direction /= direction.norm()
    eps = 1.e-5
    with torch.no_grad():
        slope = (fn(x + eps * direction) - fn(x - eps * direction)) / (2. * eps)
        err = (mat @ direction - slope).abs().max().item()
        check(err < 1.e-6, 'Derivative drift')
    return mat.detach().cpu().numpy(), values.detach().cpu().tolist(), err
