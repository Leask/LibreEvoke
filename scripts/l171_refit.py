"""Train a contextual document head inside calibrated band constraints."""

import numpy as np
from scipy.sparse import csr_matrix
import torch

from l1_encode import check
from l123_bias import balance
from l168_gate import contributions

ARMS = ('learned', 'shuffle', 'joint', 'independent')


def compile_scores(d, pos, keys, hit, band, coef):
    ix = np.arange(d.nnz, dtype=np.int32)
    row, slot, impact = contributions(d, ix, keys, hit)
    c = coef[band]
    base = np.bincount(row, impact * c[slot], minlength=len(keys))
    spare = .5 * np.minimum(c - .5, 1.5 - c)
    ok = (pos >= 0) & (spare > 0.)
    n = int(pos.max()) + 1
    groups = d.shape[0] * 9
    group = np.repeat(np.arange(d.shape[0], dtype=np.int32), np.diff(d.indptr)) * 9 + band
    mass = d.data[ok].astype(float)
    total = np.bincount(group[ok], mass, minlength=groups)
    avg = csr_matrix((mass / total[group[ok]], (group[ok], pos[ok])), shape=(groups, n))
    use = ok[slot]
    rows, values = row[use], (impact * spare[slot])[use]
    dest = slot[use]
    direct = csr_matrix((values, (rows, pos[dest])), shape=(len(keys), n))
    center = csr_matrix((values, (rows, group[dest])), shape=(len(keys), groups))
    delta = direct - center @ avg
    check(abs(delta @ np.ones(n)).max() < 1.e-9, 'Mean shift')
    return base, delta


def training(db, held, paired, base, delta, device):
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    def indices(x):
        return torch.as_tensor(x, device=device, dtype=torch.long)

    tasks = {}
    for key, (ix, group) in dict(paired, ordinary=(db['ordinary'], None)).items():
        mask = ~held[ix[:, 0]]
        x = ix[mask]
        check(len(x) and not held[x].any(), 'Fold overlap')
        w = balance(db['group'][x[:, 0]] if group is None else group[mask])
        if key == 'ordinary':
            rms = np.sqrt(w @ np.square(base[x[:, 0]] - base[x[:, 1]]))
            check(np.isfinite(rms) and rms > 0., 'Training RMS')
        tasks[key] = (indices(x), tensor(w))
    ids = np.flatnonzero(~held)
    mat = delta[ids].tocoo()
    return (tensor(np.where(held, 0., base) / rms), indices(ids[mat.row]),
            indices(mat.col), tensor(mat.data / rms), tasks, float(rms))


def loss(scores, tasks, arm):
    def term(key):
        ix, wt = tasks[key]
        neg = scores[ix[:, 1::2]] - scores[ix[:, ::2]]
        if key == 'ordinary':
            value = torch.nn.functional.softplus(neg[:, 0])
        elif arm == 'independent':
            value = torch.nn.functional.softplus(neg).sum(1) * (2. / 3.)
        else:
            value = torch.logsumexp(torch.cat([torch.zeros_like(neg[:, :1]), neg], 1), 1)
        return wt @ value

    risk = term('ordinary')
    if arm in ('joint', 'independent'):
        risk = .5 * risk + .25 * (term('agree') + term('reverse'))
    return risk


def fit(h, perm, train, arm, steps=64):
    check(arm in ARMS, 'Unknown method')
    alpha, row, token, coeff, tasks, rms = train
    params = h.new_zeros(h.shape[1], requires_grad=True)
    gain = h.new_ones((), requires_grad=True)
    optimizer = torch.optim.Adam([params, gain], lr=.003)
    losses = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        t = torch.tanh(h @ params)
        if arm == 'shuffle':
            t = t[perm]
        scores = alpha.index_add(0, row, coeff * t[token])
        objective = loss(gain * scores, tasks, arm) + .001 * params.square().sum()
        if step in (0, steps):
            losses.append(objective.item())
        if step == steps:
            break
        objective.backward()
        optimizer.step()
    check(np.isfinite(losses).all() and gain.item() > 0., 'Unstable fit')
    return t.detach().cpu().numpy(), dict(loss=losses, scale=rms, gain=gain.item(),
                                        coef=params.detach().cpu().tolist())


def audit(db, paired, scores, held):
    counts = {}
    for key, ix in [('dual', db['dual']), ('ordinary', db['ordinary']), ('agree', paired['agree'][0])]:
        x = ix[held[ix[:, 0]]]
        record = counts[key] = {'n': len(x)}
        for name, values in scores.items():
            m = values[x[:, ::2]] - values[x[:, 1::2]]
            record[name] = [int((m > 0.).all(1).sum()), int((m < 0.).all(1).sum())]
    return counts
