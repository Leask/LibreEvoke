"""Contrastive, independently compiled gates on existing Q64/D192 keys."""

from itertools import product

import numpy as np
import torch
from torch import nn

from l4_ps_judge import triplets
from l4_response import blocks, index, walk
from l4_run import check

SEEDS = (41201, 41202, 41203)
ARMS = ('H', 'X', 'T')


def features(table, centroid=None):
    h = table['context']
    w = table['weights'].astype(np.float32)
    mu = (w[:, None, :] @ h) / w.sum(axis=1)[:, None, None]
    if centroid is not None:
        check(len(h) % 3 == 0 and centroid.shape == (3, 128), 'Template control')
        mu = centroid[np.arange(len(h)) % 3, None, :]
        h = np.broadcast_to(mu, h.shape)
    return np.concatenate((h, np.broadcast_to(mu, h.shape)), axis=2) * np.float32(128 ** .5)


def templates(q):
    w = q['weights'].astype(np.float32)
    mu = (w[:, None, :] @ q['context']) / w.sum(axis=1)[:, None, None]
    return mu.reshape(-1, 3, 128).mean(axis=0)


def model(seed, device):
    torch.manual_seed(seed)

    def head():
        return nn.Sequential(nn.Linear(256, 32), nn.SiLU(), nn.Linear(32, 1), nn.Tanh())

    net = nn.ModuleList([head(), head()])
    nn.init.zeros_(net[1][2].weight)
    nn.init.zeros_(net[1][2].bias)
    return net.to(device)


def code(net, x, y, active):
    u = blocks(net[0], x).squeeze(-1)
    raw = blocks(net[1], y).squeeze(-1) * active * 127
    c = raw.round().detach() + (raw - raw.detach())
    return u, c


def schedule(rows, qi, di, base, arm, seed):
    check(arm in ARMS and all(not r['dev'] for r in rows), 'Fit only')
    ix = {(i, j): pos for pos, (i, j) in enumerate(zip(qi, di, strict=True))}
    check(len(ix) == len(qi), 'Duplicate link')
    groups = len(rows) // 3
    flips = set(np.random.default_rng(seed).permutation(groups)[:groups // 2])
    margin, aux = [], []
    for i, a, b, ids in triplets(rows):
        if arm == 'X' and i // 3 in flips:
            a, b = b, a
        for k, high, low in ((i, a, b), (i + 1, b, a)):
            temp = .1 * np.sort(base[k])[-10:].mean()
            check(temp > 0, 'No score scale')
            weight = .5 / (groups * len(a) * len(b))
            margin.extend((ix[k, j], ix[k, t], weight, temp) for j, t in product(high, low))
        for j in ids:
            sign, count = (1., len(a)) if j in a else (-1., len(b))
            aux.append((ix[i, j], ix[i + 1, j], ix[i + 2, j], sign, .5 / (groups * count)))
    return tuple(map(np.asarray, zip(*margin))), tuple(map(np.asarray, zip(*aux)))


def objective(scores, links, labels, d, device):
    qi, di, slots, scale = links

    def tensor(a):
        return torch.as_tensor(a, device=device)

    key, weight, query = tensor(slots), tensor(scale).double(), tensor(qi)
    weight = weight * tensor(d['weights']).double().flatten()[key]
    sae = tensor(scores['sae'][qi, di])
    base = tensor(scores['F'][qi, di])
    high, low, weight_pair, temp = map(tensor, labels[0])
    a, b, neutral, sign, weight_doc = map(tensor, labels[1])

    def compute(u, c):
        response = (weight * u.double()[query] * c.double().flatten()[key]).sum(1) / 127.
        change = response / torch.where(sae > 0, sae, 1.)
        score = base + .2 * response
        gap = (score[high] - score[low]) / temp
        rank = (weight_pair * nn.functional.softplus(-gap)).sum()
        error = (change[a] - change[b]) * .5 - sign
        align = (weight_doc * (error.square() + change[neutral].square())).sum()
        return rank + .5 * align, score

    return compute


def inputs(q, d, centroid, device):
    x = torch.as_tensor(features(q, centroid), device=device)
    y = torch.as_tensor(features(d), device=device)
    active = torch.as_tensor(d['weights'] > 0, device=device)
    return x, y, active


@torch.no_grad()
def read(net, tensors, q, d, scores, work):
    u, c = code(net, *tensors)
    check(torch.isfinite(u).all() and torch.isfinite(c).all(), 'Gate collapse')
    u = u.double().cpu().numpy()
    c = c.cpu().numpy().astype(np.int8)
    posting = index(d, d['weights'], c)
    sae, visits = walk(q, u, posting, len(c))
    check(np.array_equal(work, visits), 'Changed visit budget')
    return scores['F'] + (sae - scores['sae']), u, c
