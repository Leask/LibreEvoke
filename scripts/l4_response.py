"""One-pass, signed query-conditional response per posting. No reranking."""

from hashlib import sha256

import numpy as np
from scipy import sparse

from l4_run import check
from l4_score import semantic


SEEDS = (43001, 43002, 43003)


def ranks(q, arm, seed):
    check(arm in ('E', 'M', 'P', 'H'), 'Unknown arm')
    u = np.zeros(q['keys'].shape)
    if arm == 'M':
        return u
    for i, (keys, weights) in enumerate(zip(q['keys'], q['weights'], strict=True)):
        idx = np.flatnonzero(weights)
        if len(idx) <= 1:
            continue
        if arm == 'P':
            def key(j):
                return sha256(f'{seed}:{keys[j]}'.encode()).digest()

            idx = sorted(idx, key=key)
        else:
            idx = idx[np.lexsort((keys[idx], weights[idx]))]
        u[i, idx] = np.linspace(-1, 1, len(idx))
    return u


def features(d):
    h = d['context']
    w = d['weights'].astype(np.float32)
    mean = (w[:, None, :] @ h) / w.sum(1)[:, None, None]
    avg = w.sum(1, keepdims=True) / (w > 0).sum(1, keepdims=True)
    log = np.log(np.where(w > 0, w / avg, 1))
    out = np.concatenate([h * np.sqrt(128.), np.broadcast_to(mean, h.shape) * np.sqrt(128.),
                          log[..., None], d['spans'][..., :1] >= 0,
                          (d['pos'] == -2)[..., None]], axis=2, dtype=np.float32,
                         casting='unsafe')
    check(np.isfinite(out).all() and out.shape[-1] == 259, 'Document inputs')
    return out


def new_model(seed, device):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(259, 32), nn.SiLU(), nn.Linear(32, 2))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model.to(device)


def quantize(head, weights):
    import torch

    raw = head.tanh()
    a = weights * (1 + .20 * raw[..., 0])
    half = a.half().float()
    half = torch.where(weights > 0, half.clamp_min(2.**-24), half)
    c = 127 * raw[..., 1] * (weights > 0)
    # Parentheses keep the forward value exact, even for subnormals.
    return (half.detach() + (a - a.detach()),
            c.round().detach() + (c - c.detach()), raw)


def blocks(model, x):
    import torch

    # Keep the GEMM shape independent of document order and final block size.
    output = []
    for part in x.split(256):
        padded = torch.nn.functional.pad(part, (0, 0, 0, 0, 0, 256 - len(part)))
        output.append(model(padded)[:len(part)])
    return torch.cat(output)


def compile_docs(model, d, device):
    import torch

    x = features(d)
    with torch.no_grad():
        h = blocks(model, torch.as_tensor(x, device=device))
        w = torch.as_tensor(d['weights'], dtype=torch.float32, device=device)
        a, c, _ = quantize(h, w)
    return a.cpu().numpy().astype(np.float16), c.cpu().numpy().astype(np.int8)


def index(d, a, c):
    check(a.dtype == np.float16 and c.dtype == np.int8 and a.shape == c.shape
          and np.isfinite(a).all() and (a >= 0).all() and (c >= -127).all()
          and np.array_equal(a > 0, d['weights'] > 0)
          and not np.any(c[a == 0]), 'Posting type or support')
    inv = semantic(dict(keys=d['keys'], weights=a)).tocsc()
    i, j = np.nonzero(a)
    order = np.argsort(d['keys'][i, j], kind='stable')
    check(np.array_equal(inv.indices, i[order]) and np.array_equal(inv.data, a[i, j][order]),
          'Posting order')
    return dict(ptr=inv.indptr.astype(np.int32), ids=inv.indices.astype(np.int32),
                a=inv.data.astype(np.float16), c=c[i, j][order])


def walk(q, u, posting, n):
    ptr, ids, a, c = [posting[k] for k in ('ptr', 'ids', 'a', 'c')]
    scores = np.zeros((len(u), n))
    work = np.zeros(len(u), dtype=np.int64)
    for i, keys in enumerate(q['keys']):
        for j in np.flatnonzero(q['weights'][i]):
            k = keys[j]
            sl = slice(ptr[k], ptr[k + 1])
            response = 1 + .20 * u[i, j] * c[sl].astype(float) / 127
            scores[i, ids[sl]] += float(q['weights'][i, j]) * a[sl].astype(float) * response
            work[i] += sl.stop - sl.start
    # Verification only: factorize into two matrix products.
    dok = (n, len(ptr) - 1)
    base = sparse.csc_matrix((a.astype(float), ids, ptr), shape=dok)
    aux = sparse.csc_matrix((a.astype(float) * c, ids, ptr), shape=dok)
    qaux = semantic(dict(keys=q['keys'], weights=q['weights'] * u))
    replay = (semantic(q) @ base.T + (.2 / 127) * (qaux @ aux.T)).toarray()
    check(np.allclose(scores, replay, rtol=3e-14, atol=0), 'Score mismatch')
    return scores, work


def judge_links(rows, q, d):
    """One row per judged document, aligned to Q64. Zero for absent keys."""
    docs, queries = [], []
    for i, item in enumerate(rows):
        judged = item['positive'] + item['negative']
        docs.extend(judged)
        queries.extend([i] * len(judged))
    qi, di = np.array(queries), np.array(docs)
    width = d['keys'].shape[1]
    keys = d['keys'].astype(np.int64) + np.arange(len(d['keys']))[:, None] * 32768
    target = q['keys'][qi] + di[:, None] * 32768
    flat = keys.ravel()
    slots = np.minimum(np.searchsorted(flat, target), len(flat) - 1)
    scale = np.where(flat[slots] == target, q['weights'][qi], 0.).astype(np.float32)
    check(np.all((scale == 0) | (slots // width == di[:, None])), 'Cross match')
    return qi, di, slots, scale


def pairs(rows, scores, teacher=None):
    left, right, weight, temp = [], [], [], []
    start = 0
    for i, item in enumerate(rows):
        pos, neg = np.ix_(item['positive'], item['negative'])
        order = np.argsort(-scores[i], kind='stable')
        div = .1 * scores[i, order[:10]].mean()
        check(div > 0, 'No head')
        dcg = np.zeros(len(order))
        dcg[order[:10]] = 1. / np.log2(2. + np.arange(len(order[:10])))
        w = .1 + np.abs(dcg[pos] - dcg[neg])
        if teacher is not None:
            check(np.isfinite(teacher[:, i, pos]).all()
                  and np.isfinite(teacher[:, i, neg]).all(), 'Teacher coverage')
            wins = teacher[:, i, pos] > teacher[:, i, neg]
            w *= 1. + (wins[0] & ~np.all(wins[1:], axis=0))
        left.append(start + np.repeat(np.arange(pos.size), neg.size))
        right.append(start + pos.size + np.tile(np.arange(neg.size), pos.size))
        weight.append(w.ravel() / w.sum() / len(rows))
        temp.append(np.full(w.size, div))
        start += pos.size + neg.size
    return tuple(np.concatenate(items) for items in (left, right, weight, temp))
