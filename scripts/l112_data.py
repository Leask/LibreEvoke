"""L1.12: frozen atom geometry, disjoint splits and one teacher per FIT query."""

from contextlib import chdir
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from l1_encode import check, digest
from l15_slates import receipt
from l19_context import SPEC
from l19_head import bank, features, with_weights
from l111_pairs import lexical, margins, read, weights
from l111_query import PARENT
from l111_train import config

OLD = Path('../cross-v111')
ARMS = ('T', 'B', 'I', 'S', 'G', 'V')
REG = .01


def inputs():
    with chdir(OLD):
        check(digest(Path('results/lock.json')) == PARENT, 'L1.11 lock')
        lock = receipt('lock')
        check(lock['config'] == config(), 'Upstream changed')
        alpha = lock['stats']['calibration']['alpha']
        q, d = bank('cross', 'query'), bank('cross', 'document')[0]
        bm = lexical()
    path = Path('../models') / SPEC['name'] / SPEC['revision'] / 'model.safetensors'
    check(digest(path) == SPEC['sha256'], 'Model')
    with safe_open(str(path), framework='pt') as f:
        v = f.get_tensor('head.W_enc').float().T.contiguous()
    check(v.shape == (q[0].shape[1], 768) and v.norm(dim=1).min() > 0, 'Encoder geometry')
    return q, d, bm, alpha, v


def permutation(freq, norm, rng):
    """Shuffle only within disjoint FIT frequency and column norm strata."""
    band = np.floor(np.log2(np.maximum(1, freq))).astype(int) + (freq > 0)
    bins = band * 4 + np.searchsorted(np.quantile(norm, [.25, .50, .75]), norm)
    idx = np.arange(len(freq))
    for b in np.unique(bins):
        row = rng.permutation(np.flatnonzero(bins == b))
        idx[row] = np.roll(row, 1)
    return idx


def pair_inputs(src, split):
    store, d, bm, alpha, _ = src
    q, origins = store[:2]
    with chdir(OLD):
        e, g = read(split)
    a, b = e[:, [2, 3]].ravel(), e[:, [3, 2]].ravel()
    ids, row = np.unique(e[:, :2].ravel(), return_inverse=True)
    pos = np.stack([np.arange(q.indptr[i], q.indptr[i + 1]) for i in ids])
    check(pos.shape[1] == 64, 'Q64')
    x = np.empty((len(row), 64), dtype='d')
    pad = np.empty(len(row))
    for j, p in enumerate(pos):
        ix = np.flatnonzero(row == j)
        left, right = (d[k[ix]][:, q.indices[p]].astype('d') for k in (a, b))
        x[ix] = (left - right).toarray() * q.data[p]
        pad[ix] = 2.e-6 + 1.25 * ((left + right) @ q.data[p]) / 2048
    sem, lex = margins(q, d, e), margins(*bm, e)
    check(np.allclose(x.sum(1), sem.ravel(), atol=2.e-6), 'Contribution drift')
    pairs = dict(e=e, g=g, pos=pos, ids=ids, row=row, sem=sem, lex=lex, x=x, alpha=alpha,
                 mass=np.abs(x), pad=pad, w=np.repeat(.5 * weights(g), 2))
    pairs['gap'] = x.sum(1) + alpha * lex.ravel()
    pairs['origins'] = origins[pos]
    pairs['atoms'] = q.indices[pos]
    pairs['strength'] = q.data[pos]
    pairs['base'] = features(store, 'query', pos.ravel()).reshape(len(pos), 64, -1)
    return pairs


def device(x, dev):
    return torch.as_tensor(x, dtype=torch.float32, device=dev)


def constraints(data, dev):
    x, gap, pad = (data[k] for k in ('x', 'gap', 'pad'))
    size = np.linalg.norm(x, axis=1)
    size[size == 0.] = 1.
    # A strictly positive cushion makes small finite-precision gains testable.
    target = pad + .02 * size
    feasible = (gap + .25 * np.abs(x).sum(1) > pad).reshape(-1, 2).all(1)
    active = (gap > 0.) | np.repeat(feasible, 2)
    target = np.where(gap > 0., np.minimum(gap, target), target)
    a = np.where(active[:, None], x / size[:, None], 0.)
    b = np.where(active, (target - gap) / size, 0.)
    row = torch.as_tensor(data['row'], device=dev)
    return device(a, dev), device(b, dev), row


def hinge(delta, linear):
    a, b, row = linear
    return (b - (a * delta[row]).sum(1)).relu()


@torch.no_grad()
def teacher(linear, reg=REG, steps=192):
    """Per-query 1+reg smooth objective; box-constrained, strongly convex."""
    a, _, row = linear
    counts = torch.bincount(row)
    check(counts.min() > 0, 'Query positions')
    size = (len(counts), a.shape[1])
    beta = (np.sqrt(1 + reg) - np.sqrt(reg)) ** 2

    def update(y):
        penalty = hinge(y, linear) / counts[row]
        grad = (reg * y).index_add_(0, row, -a * penalty[:, None])
        return (y - grad / (1. + reg)).clamp(-.25, .25)

    x = y = a.new_zeros(size)
    for _ in range(steps):
        new = update(y)
        y = new + beta * (new - x)
        x = new
    residual = float((x - update(x)).abs().max())
    check(residual < 5.e-5, 'Teacher did not converge')
    return x, residual


def apply(q, pairs, delta):
    values = q.data.copy()
    values[pairs['pos']] *= 1. + delta
    result = with_weights(q, values)
    check(np.array_equal(result.indices, q.indices) and np.array_equal(result.indptr, q.indptr),
          'Posting support')
    return result


def oracle(src, pairs, dev):
    q, d = src[0][0], src[1]
    linear = constraints(pairs, dev)
    target, residual = teacher(linear)
    alt, _ = teacher(linear, 2. * REG)
    w = weights(pairs['g'])

    def score(u):
        h = apply(q, pairs, u.cpu().numpy())
        m = margins(h, d, pairs['e']) + pairs['alpha'] * pairs['lex']
        return (m > 0.).all(1)

    base = (pairs['sem'] + pairs['alpha'] * pairs['lex'] > 0.).all(1)
    right, other = score(target), score(alt)
    cosine = torch.nn.functional.cosine_similarity(target.flatten(), alt.flatten(), dim=0)
    info = dict(base=float(w @ base), oracle=float(w @ right), alternative=float(w @ other),
                disagreement=float(w @ (right != other)), lost=float(w @ (base & ~right)),
                cosine=float(cosine), moved=int((target.abs().amax(1) > 1.e-6).sum()),
                residual=residual)
    return target, linear, info
