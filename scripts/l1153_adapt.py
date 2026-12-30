"""A shared rank-one perturbation before the frozen query SAE head."""

import numpy as np
from scipy import sparse
import torch

from l1_encode import check
from l156_response import hits
from l1151_prehead import pool, truncate

SEED = 115301
STEP = .01
PRIOR = ('soft', 'lexical', 'hard', 'cone', 'shared')
BASE = (*PRIOR, 'live')
NEW = ('update', 'fixed', 'token', 'reverse', 'shuffled')
ARMS = (*BASE, *NEW)


def inputs(data, n):
    h, owner, order, sizes = (data[k] for k in ('h', 'owner', 'order', 'sizes'))
    check(np.array_equal(np.sort(order), np.arange(n)) and len(sizes) == (n + 15) // 16, 'Order')
    check(len(h) == len(owner) == sizes.sum(), 'Tokens')
    cursor = 0
    for j, size in enumerate(sizes):
        ids = order[16 * j:16 * (j + 1)]
        sl = slice(cursor, cursor + size)
        uniq, count = np.unique(owner[sl], return_counts=True)
        check(np.array_equal(uniq, np.sort(ids)), 'Batch')
        group = np.repeat(np.arange(len(ids)), count[np.searchsorted(uniq, ids)])
        check(np.array_equal(ids[group], owner[sl]), 'Owner alignment')
        yield ids, sl, group
        cursor += size


def permute(owner):
    rng = np.random.default_rng(SEED)
    ix = np.arange(len(owner))
    for part in np.split(ix, np.flatnonzero(np.diff(owner)) + 1):
        rng.shuffle(part)
    check(np.array_equal(owner, owner[ix]), 'Permutation leakage')
    return ix


def pullback(q, d, keys, signal):
    """VJP for the score with respect to current query weights."""
    r, atom, _, val = hits(q, d, keys)
    lookup = q.copy()
    lookup.data = np.arange(1, q.nnz + 1, dtype=np.int32)
    slot = np.asarray(lookup[keys[r, 0], atom]).ravel() - 1
    check(slot.min() >= 0 and np.array_equal(q.indices[slot], atom), 'Unmatched slot')
    return np.bincount(slot, val * signal[r], minlength=q.nnz).reshape(q.shape[0], 64)


def project(model, x, owner, n, freeze=None):
    k = model.settings['token_k']
    check(model.settings.get('query_max_active_dims') is None, 'Unexpected query cap')
    check(len(x) <= model.settings['head_chunk_size'], 'Chunk')
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        value = model.head(x)
        best, ids = value.topk(k, dim=1)
        locked = None if freeze is None else value.gather(1, freeze)
    gate = model.head.gate_relu_phi
    frozen = None if locked is None else pool(locked, freeze, owner, n, gate, None)
    return pool(best, ids, owner, n, gate, None), ids, frozen


def gradient(model, data, q, force, device):
    """Autocast replay; scaling avoids underflow across the FP16 cast."""
    normalizer = abs(force).max() / 256.
    check(normalizer > 0. and np.isfinite(normalizer), 'Force')
    out = np.empty_like(data['h'], dtype=np.float32)
    for ix, sl, group in inputs(data, q.shape[0]):
        x = torch.tensor(data['h'][sl], device=device, dtype=torch.float32, requires_grad=True)
        owner = torch.as_tensor(group, device=device)
        full, _, _ = project(model, x, owner, len(ix))
        check((truncate(full) != q[ix]).nnz == 0, 'Paired zero')
        col = torch.tensor(q[ix].indices.reshape(len(ix), 64), dtype=torch.long, device=device)
        w = torch.tensor(force[ix] / normalizer, device=device, dtype=torch.float32)
        grad, = torch.autograd.grad((w * full.gather(1, col)).sum(), x)
        out[sl] = grad.cpu().numpy() * normalizer
    check(np.isfinite(out).all(), 'Gradient')
    return out


def solve(h, z, train, order=None):
    check(not z[~train].any(), 'Target gradient')
    x = h if order is None else h[order]
    a = x[train].astype(float)
    b = z[train].astype(float)
    m = a.T @ b
    left, s, right = np.linalg.svd(m, full_matrices=False)
    u, v = left[:, 0], right[0]
    rms = np.sqrt(np.mean((a @ u) ** 2))
    check(rms > 0. and s[0] > 0. and np.isclose(u @ m @ v, s[0]), 'Direction')
    t = (x.astype(float) @ u) / rms
    delta = (np.clip(t, -3., 3.) * STEP)[:, None] * v
    check(np.linalg.norm(delta, axis=1).max() <= 3. * STEP + 1.e-12, 'Limit')
    info = dict(u=u.tolist(), v=v.tolist(), rms=float(rms), singular=float(s[0]),
                predicted=float((delta[train] * b).sum()), clipped=int((abs(t[train]) > 3.).sum()))
    return delta, info


def pinned(dense, original):
    col = original.indices.reshape(original.shape[0], 64)
    ix = torch.as_tensor(col, device=dense.device, dtype=torch.long)
    x = original.copy()
    x.data = dense.gather(1, ix).cpu().numpy().ravel()
    return x


@torch.no_grad()
def reencode(model, data, q, delta, control, device):
    result = {k: [] for k in NEW}
    for ix, sl, group in inputs(data, q.shape[0]):
        src = data['h'][sl]
        owner = torch.as_tensor(group, device=device)
        x = torch.tensor(src, device=device, dtype=torch.float32)
        _, old, _ = project(model, x, owner, len(ix))
        for name, step in [('update', delta[sl]), ('reverse', -delta[sl]), ('shuffled', control[sl])]:
            shifted = torch.tensor((src + step).astype('e'), device=device, dtype=torch.float32)
            keep = old if name == 'update' else None
            y, _, locked = project(model, shifted, owner, len(ix), keep)
            result[name].append(truncate(y))
            if keep is not None:
                result['fixed'].append(pinned(locked, q[ix]))
                result['token'].append(pinned(y, q[ix]))
    inv = np.argsort(data['order'])
    out = {k: sparse.vstack(v, format='csr')[inv] for k, v in result.items()}
    for r in out.values():
        check((np.diff(r.indptr) == 64).all() and np.isfinite(r.data).all(), 'Q64')
    return out


def cost(q, x, rows, df):
    old = q[rows].indices.reshape(-1, 64)
    new = x[rows].indices.reshape(-1, 64)
    visits = df[new].sum(1)
    before = df[old].sum(1)
    common = sum(len(np.intersect1d(a, b, assume_unique=True)) for a, b in zip(old, new))
    return dict(n=len(old), replaced=int(old.size - common), visits=int(visits.sum()),
                heavier=int((visits > before).sum()), zero=int((x[rows].data == 0.).sum()))


def screen(table, traffic):
    t = table['dual']['arms']
    results = {}
    for name in (*BASE, 'fixed', 'reverse', 'shuffled'):
        results[name] = bool(np.all(np.array(t['update']) > np.array(t[name]) + 1.e-12))
    for task in ('ordinary', 'agree'):
        a = table[task]['arms']
        results[task] = all(np.all(np.array(a['update'][0]) + 1.e-12 >= a[k][0])
                            for k in ('soft', 'live', 'lexical'))
    results['traffic'] = traffic['update']['visits'] <= traffic['live']['visits']
    return results
