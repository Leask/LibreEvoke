"""Train on signed finite gains at the last Q64 boundary."""

import numpy as np
from scipy.special import expit
import torch

from l1_encode import check
from l1151_prehead import truncate
from l1153_adapt import BASE, NEW, inputs, project, screen as original

SEED = 115501
EXTRA = ('prior', 'context')
ARMS = (*BASE, *EXTRA, *NEW)


def band(dense):
    cols = np.empty((len(dense), 16), dtype=np.int64)
    for i, row in enumerate(dense):
        ids = np.flatnonzero(row > 0.)
        ids = ids[np.lexsort((ids, -row[ids]))]
        check(len(ids) >= 64, 'Underfull query')
        cols[i] = ids[56:72] if len(ids) >= 72 else ids[:16]
    values = np.take_along_axis(dense, cols, axis=1).astype(float)
    values[(dense > 0.).sum(1) < 72] = 0.
    return cols, values


@torch.no_grad()
def capture(model, data, q, device, cols=None, step=None):
    columns = np.empty((q.shape[0], 16), dtype=np.int64)
    values = np.empty_like(columns, dtype=float)
    for ix, sl, group in inputs(data, q.shape[0]):
        owner = torch.as_tensor(group, device=device)
        src = data['h'][sl]
        if step is not None:
            src = (src + step[sl]).astype('e')
        x = torch.tensor(src, device=device, dtype=torch.float32)
        y, _, _ = project(model, x, owner, len(ix))
        check((truncate(y) != q[ix]).nnz == 0, 'Boundary replay')
        dense = y.cpu().numpy()
        if cols is None:
            columns[ix], values[ix] = band(dense)
        else:
            columns[ix] = cols[ix]
            values[ix] = np.take_along_axis(dense, cols[ix], axis=1)
    return columns, values


def hypothetical(keys, mat, cols, a, semantic, lex, active):
    """Scores of 64 substitutions, in (out, in) order, for training keys."""
    ids = keys[active, 0]
    doc = keys[active, 1]
    gather = mat[np.repeat(doc, 16), cols[ids].ravel()]
    val = np.asarray(gather, dtype=float).reshape(len(ids), 16) * a[ids]
    result = semantic[active, None, None] - val[:, :8, None] + val[:, None, 8:]
    return (result + lex[active, None, None]).reshape(len(ids), 64)


def labels(owner, base, changed, terms, n):
    """Each changed query is scored with the other intent held fixed."""
    gains = np.zeros((n, 64))
    for task, (left, right, weights) in enumerate(terms):
        check(np.array_equal(owner[left], owner[right]), 'Preference pair')
        check(left.shape[1] == (1 if task == 0 else 2), 'Width')
        if task:
            check(np.all(owner[left[:, 0]] != owner[left[:, 1]]), 'Repeated query')
        for side in range(left.shape[1]):
            pos = left[:, side]
            neg = right[:, side]
            prior = np.sign(base[pos] - base[neg]).astype(int)
            factor = np.ones(len(pos))
            if task:
                other = np.sign(base[left[:, 1 - side]] - base[right[:, 1 - side]])
                factor = (other > 0.).astype(float)
            mass = weights.mean(1) / 4.
            win = (1. + int(task == 1)) * mass * factor
            loss = mass * (other < 0.) if task == 1 else np.zeros(len(pos))
            for k in range(64):
                new = np.sign(changed[pos, k] - changed[neg, k])
                delta = win * ((new > 0.).astype(int) - (prior > 0.))
                delta -= loss * ((new < 0.).astype(int) - (prior < 0.))
                gains[:, k] += np.bincount(owner[pos], delta, minlength=n)
    gains[abs(gains) <= 1.e-15] = 0.
    return gains.reshape(n, 8, 8)


def shuffle(values):
    rng = np.random.default_rng(SEED)
    rows, cols = rng.random((2, len(values), 8)).argsort(axis=-1)
    return values[np.arange(len(values))[:, None, None], rows[:, :, None], cols[:, None, :]]


def compare(a, target, current=None):
    tau = np.maximum(.25 * (a[:, 0] - a[:, -1]), .01 * a[:, 7])
    tau = np.where(tau > 0., tau, 1.)[:, None, None]
    x = a if current is None else current
    prob = expit((x[:, None, 8:] - x[:, :8, None]) / tau)
    g = target * (prob * (1. - prob)) / tau
    force = np.column_stack([-g.sum(2), g.sum(1)])
    check(np.allclose(force.sum(1), 0., atol=1.e-10), 'Force conservation')
    return force, float((target * prob).sum())


def best(q, cols, a, utility):
    """Training diagnostic only. No exchange on a tie with no action."""
    flat = utility.reshape(len(cols), 64)
    rows = np.flatnonzero(flat.max(1) > 0.)
    old, new = np.divmod(flat[rows].argmax(1), 8)
    out = q.tolil(copy=True)
    if len(rows):
        out[rows, cols[rows, old]] = 0.
        out[rows, cols[rows, new + 8]] = a[rows, new + 8]
    x = out.tocsr()
    x.eliminate_zeros()
    check((np.diff(x.indptr) == 64).all(), 'Swap budget')
    return x, rows, old * 8 + new


def screen(table, traffic):
    results = original(table, traffic)
    t = table['dual']['arms']
    for key in EXTRA:
        results[key] = bool(np.all(np.array(t['update']) > np.array(t[key]) + 1.e-12))
    return results


def gradient(model, data, q, cols, force, device):
    """Autocast replay; scaling avoids underflow across the FP16 cast."""
    normalizer = abs(force).max() / 256.
    check(normalizer > 0. and np.isfinite(normalizer), 'Force')
    out = np.empty_like(data['h'], dtype=np.float32)
    for ix, sl, group in inputs(data, q.shape[0]):
        x = torch.tensor(data['h'][sl], device=device, dtype=torch.float32, requires_grad=True)
        owner = torch.as_tensor(group, device=device)
        full, _, _ = project(model, x, owner, len(ix))
        check((truncate(full) != q[ix]).nnz == 0, 'Paired zero')
        col = torch.tensor(cols[ix], dtype=torch.long, device=device)
        w = torch.tensor(force[ix] / normalizer, device=device, dtype=torch.float32)
        grad, = torch.autograd.grad((w * full.gather(1, col)).sum(), x)
        out[sl] = grad.cpu().numpy() * normalizer
    check(np.isfinite(out).all(), 'Gradient')
    return out
