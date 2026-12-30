"""One-view query head and paired competition. No inference-time donor."""

import math

import numpy as np
import torch
from torch import nn

from l1_encode import check

ARMS = ('Independent', 'Sham', 'Paired')
CAP = 64
WIDTH = 128
K = 16


class ViewHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(772, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, base, df, keep):
        change = self.net(features).squeeze(-1).tanh()
        return budget(base, df, keep, base * torch.exp(math.log(2.) * change))


def top(weight):
    # Input columns are in increasing key order, with zero padding last.
    return weight.argsort(dim=1, descending=True, stable=True)[:, :CAP]


def budget(base, df, keep, proposed):
    with torch.no_grad():
        choice = top(proposed)
        fallback = df.gather(1, choice).sum(1) > df.gather(1, keep).sum(1)
        ids = torch.where(fallback[:, None], keep, choice)
        m = base.gather(1, keep).double().sum(1, keepdim=True)
        h = torch.zeros_like(base).scatter(1, ids, proposed.gather(1, ids))
        hard = h * (m / h.double().sum(1, keepdim=True)).float()
    # Discrete support on the forward pass; dense, normalized surrogate on the backward pass.
    soft = proposed * (m.float() / proposed.sum(1, keepdim=True))
    return hard + (soft - soft.detach()), ids, fallback


def batch_data(q, owners, states, offsets, df, device):
    check(q.has_canonical_format and (q.data > 0.).all(), 'Canonical positive entries')
    n, vocab = q.shape
    check(np.array_equal(q.indptr, owners.indptr) and np.array_equal(q.indices, owners.indices), 'Token keys')
    lens = np.diff(q.indptr)
    check(lens.min() > 0 and lens.max() <= WIDTH, 'Q width')
    rows = np.repeat(np.arange(n), lens)
    index = owners.data.astype(np.int64)
    check(np.array_equal(index, owners.data) and index.min() > 0
          and (index <= np.diff(offsets)[rows]).all(), 'Token range')
    token = offsets[rows] + index - 1
    check(offsets[0] == 0 and states.shape == (offsets[-1], 768), 'Hidden')
    base = np.zeros((n, WIDTH), dtype=np.float32)
    keys = np.zeros_like(base, dtype=np.int64)
    which = keys.copy()
    active = np.arange(WIDTH) < lens[:, None]
    base[active], keys[active], which[active] = q.data, q.indices, token
    check(df.shape == (vocab,), 'Document costs')
    freq = np.where(active, df[keys], 0).astype(np.int64)

    def put(v):
        return torch.as_tensor(v, device=device)

    base, freq = put(base), put(freq)
    order = base.argsort(dim=1, descending=True, stable=True)
    rank = order.argsort(dim=1)
    feature = torch.stack([base / base.amax(1, keepdim=True), rank.float() / WIDTH,
                           freq.float().log1p() / 10., (rank < CAP).float()], dim=-1)
    return dict(features=feature, keys=keys, base=base, df=freq, keep=order[:, :CAP],
                states=put(states), token=put(which))


def predict(model, data, rows):
    context = data['states'][data['token'][rows]].float() * math.sqrt(768.)
    feature = torch.cat([context, data['features'][rows]], dim=-1)
    return model(feature, data['base'][rows], data['df'][rows], data['keep'][rows])


def emphasize(score, arm, permutation=None):
    check(arm in ARMS, 'Unknown arm')
    if arm == 'Independent':
        return torch.ones_like(score)
    diff = score[:, :, None] - score[:, None, :]
    weight = 1. + .5 * diff.sign().sum(2) / (score.size(1) - 1)
    if arm == 'Sham':
        return weight.gather(1, permutation)
    return weight


def objective(values, temp, weight, valid):
    opp = values[:, :K] / temp[:, None]
    pos = values[:, K:] / temp[:, None]
    logz = (opp + weight.log()).logsumexp(1)
    loss = torch.nn.functional.softplus(logz[:, None] - pos)
    return ((loss * valid).sum(1) / valid.sum(1)).mean()


def top_background(score, exclude):
    for column in exclude.unbind(1):
        score.scatter_(1, column[:, None], -torch.inf)
    values, ids = score.topk(K + 1, dim=1)
    tie = values[:, K - 1] == values[:, K]
    result = ids[:, :K].clone()
    if tie.any():
        result[tie] = score[tie].argsort(dim=1, descending=True, stable=True)[:, :K]
    return result.sort(1).values


def label_rows(gold):
    def padded(items):
        size = max(map(len, items))
        ids = np.array([list(v) + [v[0]] * (size - len(v)) for v in items], dtype=np.int64)
        valid = np.arange(size) < np.array(list(map(len, items)))[:, None]
        return ids, valid

    check(len(gold) % 2 == 0 and all(gold), 'Pair targets')
    own, valid = padded(gold)
    excluded, _ = padded([sorted(set(v + gold[i ^ 1])) for i, v in enumerate(gold)])
    return own, valid, excluded
