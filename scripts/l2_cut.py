"""Training-only query exchange surrogate. The ranking forward is always hard."""

import numpy as np
import torch
from torch.nn import functional as F

from l2_pool import _posting_ids

ARMS = ('Exchange', 'Shuffled')
SEED = 25001
K = 64
BAND = 16


def plan():
    return np.random.default_rng(SEED).random((199, BAND))


def permute(values, keys):
    if len(values) > BAND or keys.shape != (BAND,):
        raise ValueError('Exchange band')
    n = len(values)
    order = [i + j for i in range(0, n, 4)
             for j in np.argsort(keys[i:min(i + 4, n)], kind='stable')]
    return values[order]


@torch.no_grad()
def corrections(weights, ids, docs, scale, logits, hi, lo):
    # All inputs to the counterfactual are held fixed, including lexical offsets.
    m = int((weights[K:] > 0).sum().item())
    x = weights.double()
    ins, outs = slice(K, K + m), slice(K - m, K)
    change = (docs[:, ids[ins]].T.double() * x[ins, None]
              - (docs[:, ids[outs]].T.double() * x[outs, None]).flip(0))
    z = logits.double()
    scores = torch.cat((z[None], z[None] + change / scale))
    losses = F.softplus(scores[:, lo] - scores[:, hi]).mean(1)
    delta = losses[1:] - losses[0]
    if not m:
        return delta, delta
    top = x[K - m]
    tau = torch.maximum(top - x[K + m - 1], top * (2. ** -10)).clamp_min(2. ** -24)
    gate = ((x[ins] - x[outs].flip(0)) / tau).sigmoid()
    return delta, delta * gate * (1 - gate) / (m * tau)


def objective(wide, docs, scale, offset, grades, keys, arm):
    if (wide.ndim != 2 or wide.shape[0] != 1 or wide.shape[1] < K + BAND
            or docs.shape != (len(grades), wide.shape[1]) or grades.shape != offset.shape
            or grades.ndim != 1 or not scale > 0 or arm not in (*ARMS, 'C')):
        raise ValueError('Exchange inputs')
    hi, lo = torch.where(grades[:, None] > grades)
    if not len(hi):
        raise ValueError('Expected a strict list')
    ids = _posting_ids(wide.detach(), K + BAND)[0]
    x = wide[0].gather(0, ids)
    q = torch.zeros_like(wide).scatter(1, ids[None, :K], x[None, :K])
    logits = (q @ docs.T).flatten() / scale + offset
    loss = F.softplus(logits[lo] - logits[hi]).mean()
    if arm == 'C':
        return q, loss, None
    delta, a = corrections(x, ids, docs, scale, logits, hi, lo)
    a = a.to(x.dtype)
    shuffled = permute(a, keys)
    m = len(a)
    with torch.no_grad():
        # Reference gradient at active hard query coordinates, not parameter space.
        active = docs[:, ids[:K]]
        factor = (logits[lo] - logits[hi]).sigmoid()[:, None]
        human = ((active[lo] - active[hi]) * factor).mean(0) / scale
        stat = torch.stack((
            (delta < 0).sum(), (delta > 0).sum(), (a != 0).sum(), (a != shuffled).sum(),
            2 * a.double().square().sum(), human.double().square().sum(),
            delta.sum(), delta.clamp_max(0).sum(), delta.clamp_min(0).sum(),
        )).cpu().numpy()
    if m:
        applied = a if arm == 'Exchange' else shuffled
        gap = x[K:K + m] - x[K - m:K].flip(0)
        loss = loss + ((gap - gap.detach()) * applied).sum()
    return q, loss, [m, *stat.tolist()]


def summarize(rows):
    data = np.asarray(rows, dtype=np.float64)
    if data.shape != (199, 10) or not np.isfinite(data).all():
        raise ValueError('Incomplete or invalid exchange trace')
    m, good, bad, signal, different, aux, main, delta, gain, harm = data.T
    live = int(sum(signal > 0))
    changed = int(sum(different > 0))
    return dict(lists=len(m), candidates=int(m.sum()), masked=int(sum(m == 0)),
                improved=int(sum(good > 0)), better=int(good.sum()), worse=int(bad.sum()),
                neutral=int((m - good - bad).sum()), mixed=int(sum((good > 0) & (bad > 0))),
                live=live, distinguishable=changed, eligible=live >= 64 and changed >= 64,
                delta=float(delta.sum()), gain=float(gain.sum()), harm=float(harm.sum()),
                aux_l2=float(np.sqrt(aux.sum())), main_l2=float(np.sqrt(main.sum())))
