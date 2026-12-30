"""Train independent additive postings. No dev data, teacher, or negative mining."""

from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from l4_axis import calibration, panel, routes
from l4_kp_eval import frozen
from l4_ps_eval import measures
from l4_ps_judge import triplets
from l4_response import blocks, judge_links
from l4_response_fit import enable
from l4_run import ROOT, check, save
from l4_score import array_digest, semantic

SEEDS = (41301, 41302, 41303)
ARMS = ('H', 'X', 'T')


def features(source, route, template=None):
    # A reserve can use the same token as another winner; never borrow by key rank.
    h = source['context']
    w = source['weights'].astype(np.float32)
    mu = (w[:, None] @ h) / w.sum(1)[:, None, None]
    shape = (*route['keys'].shape, h.shape[-1])
    if template is not None:
        local = mu = np.broadcast_to(template, shape)
    else:
        pos = route['pos']
        same = (source['pos'][:, None, :] == pos[:, :, None]) & (pos >= 0)[:, :, None]
        local = h[np.arange(len(h))[:, None], same.argmax(axis=2)]
        local[~same.any(axis=2)] = 0.
    return np.concatenate((local, np.broadcast_to(mu, shape)), axis=-1) * np.float32(128 ** .5)


def mean_context(q):
    w = q['weights'].astype(np.float32)
    return ((w[:, None] @ q['context']) / w.sum(1)[:, None, None]).mean((0, 1))


def network(seed, device):
    torch.manual_seed(seed)

    def head():
        return nn.Sequential(nn.Linear(256, 32), nn.SiLU(), nn.Linear(32, 1), nn.Tanh())

    net = nn.ModuleList([head(), head()])
    nn.init.constant_(net[0][2].bias, .7)
    nn.init.zeros_(net[1][2].weight)
    nn.init.zeros_(net[1][2].bias)
    return net.to(device)


def inputs(q, d, x, y, sign, template, device):
    return [torch.as_tensor(a, device=device) for a in
            (features(q, x, template), features(d, y), x['weights'] * sign[:, None], y['weights'])]


def codes(net, tensors):
    q, d, gate, active = tensors
    u = blocks(net[0], q).squeeze(-1) * gate
    raw = blocks(net[1], d).squeeze(-1) * active * 127.
    return u, raw.round().detach() + (raw - raw.detach())


def posting(y, c):
    check(c.dtype == np.int8 and (c >= -127).all() and c.shape == y['weights'].shape
          and not c[y['weights'] == 0].any(), 'Posting codes')
    inv = semantic(y).tocsc()
    i, j = np.nonzero(y['weights'])
    order = np.argsort(y['keys'][i, j], kind='stable')
    check(np.array_equal(i[order], inv.indices), 'Posting order')
    return inv.indptr.astype(np.int32), inv.indices.astype(np.int32), c[i, j][order]


def walk(x, y, u, c, unit, work):
    ptr, ids, payload = posting(y, c)
    matrix = np.zeros((len(u), len(c)))
    visits = np.zeros(len(u), np.int64)
    for i, j in zip(*np.nonzero(x['weights']), strict=True):
        k = x['keys'][i, j]
        sl = slice(ptr[k], ptr[k + 1])
        matrix[i, ids[sl]] += float(u[i, j]) * payload[sl].astype(float)
        visits[i] += sl.stop - sl.start
    ref = semantic(dict(keys=x['keys'], weights=u)) @ semantic(dict(keys=y['keys'], weights=c)).T
    check(np.array_equal(visits, work) and np.allclose(matrix, ref.toarray(), rtol=1e-13,
                                                       atol=1e-13), 'Signed walk')
    return matrix * (unit / 127.)


def schedule(rows, qi, di, arm, seed):
    check(arm in ARMS and not any(r['dev'] for r in rows), 'Fit only')
    ix = {(i, j): k for k, (i, j) in enumerate(zip(qi, di, strict=True))}
    n = len(rows) // 3
    flip = set(np.random.default_rng(seed).permutation(n)[:n // 2])
    pairs = []
    for i, a, b, _ in triplets(rows):
        if arm == 'X' and i // 3 in flip:
            a, b = b, a
        for p, r in product(a, b):
            pairs.append((ix[i, p], ix[i, r], ix[i + 1, p], ix[i + 1, r],
                          1. / (n * len(a) * len(b))))
    return tuple(map(np.asarray, zip(*pairs)))


def objective(g, delta, indices, temp):
    a, b, c, d, weights = indices
    ties = torch.zeros_like(weights)
    logits = torch.stack([ties, (g[b] - g[a]) / temp, (g[c] - g[d]) / temp])
    common = (delta[a] + delta[c]).square() + (delta[b] + delta[d]).square()
    return (weights * (torch.logsumexp(logits, dim=0) + common / (32 * temp ** 2))).sum()


def train(net, tensors, rows, x, y, arm, seed, base, unit, temp, steps=80):
    device = tensors[0].device

    def tensor(a):
        return torch.as_tensor(a, device=device)

    qi, di, slots, scale = judge_links(rows, x, y)
    indices = tuple(map(tensor, schedule(rows, qi, di, arm, seed)))
    fixed = tensor(base[qi, di])
    lookup, slots, mask = tensor(qi), tensor(slots), tensor(scale).double()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        u, c = codes(net, tensors)
        terms = u.double()[lookup] * c.double().flatten()[slots] * mask
        delta = terms.sum(1) * (unit / 127.)
        g = fixed + delta
        loss = objective(g, delta, indices, temp)
        if step == 0:
            check(torch.equal(g, fixed) and not torch.count_nonzero(c), 'Cold identity')
        if step in (0, steps):
            trace.append(float(loss.detach()))
        if step < steps:
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return trace, (qi, di, g.detach().cpu().numpy())


@torch.no_grad()
def compile_codes(net, tensors):
    u, c = codes(net, tensors)
    check(torch.isfinite(u).all() and torch.isfinite(c).all(), 'Nonfinite codes')
    return u.cpu().numpy(), c.cpu().numpy().astype(np.int8)


def main(out, name, pin):
    enable()
    idf, unit = calibration(name, pin)
    temp = .1 * json.loads((ROOT / 'runs' / name / 'done/summary.json').read_text())['scale']
    docs, rows, q, d = panel(False)
    scores, _, _ = frozen(docs, rows, q, d)
    x, y, sign, _, work = routes(q, d, rows, idf)
    base = scores['F']
    centroid = mean_context(q)
    np.save(out / 'template.npy', centroid, allow_pickle=False)
    heads = {}
    for arm in ARMS:
        tensors = inputs(q, d, x, y, sign, centroid if arm == 'T' else None, 'cuda')
        for seed in SEEDS:
            net = network(seed, 'cuda')
            trace, (i, j, judged) = train(net, tensors, rows, x, y, arm, seed, base, unit, temp)
            u, c = compile_codes(net, tensors)
            pred = base + walk(x, y, u, c, unit, work)
            check(np.allclose(pred[i, j], judged, atol=1e-14, rtol=1e-13), 'Training mismatch')
            key = f'{arm}{seed}'
            heads[key] = dict(loss=trace, metrics=measures(pred, rows).mean(0).tolist(),
                              signature=array_digest(u, c))
            np.savez(out / f'{key}.npz', **{k: a.detach().cpu().numpy()
                                            for k, a in net.state_dict().items()})
            print(key, trace)
    save(out / 'summary.json', dict(heads=heads, calibration=pin, F=measures(base, rows).mean(0).tolist(),
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
