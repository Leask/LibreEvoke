"""Training-only signed token moments for a quadratic retrieval basis."""

import numpy as np
from scipy.special import expit
import torch

from l1_encode import check

ARMS = ('learned', 'linear', 'permute', 'human', 'shuffle')
RANK = 16
SEED = 18201


def response(f, terms, base, held, aux, target):
    _, _, owner, mass, _, n = f
    i, j, weight, labels, _ = aux
    check(not (held[i] | held[j]).any(), 'Training leak')
    m = base[i] - base[j]
    scale = np.sqrt(weight @ np.square(m))
    check(np.isfinite(scale) and scale > 0., 'Scale')
    score = weight * (labels[target] - expit(m / scale)) / scale
    g = np.bincount(i, score, minlength=len(base)) - np.bincount(j, score, minlength=len(base))
    row, index, impact = terms
    ok = (index >= 0) & ~held[row]
    raw = np.bincount(index[ok], .25 * g[row[ok]] * impact[ok], minlength=len(owner))
    d = owner.cpu().numpy()
    total = np.bincount(d, raw, minlength=n)
    return raw - mass.cpu().numpy() * total[d]


def modes(x, e, rank=RANK):
    """Extremal raw signed moments. Form only training blocks in memory."""
    ix = np.flatnonzero(e)
    check(len(ix) and 0 < rank <= x.shape[1], 'Empty basis')
    a = torch.as_tensor(e / np.abs(e).sum(), dtype=x.dtype, device=x.device)
    center = a.abs() @ x
    k = x.new_zeros((x.shape[1], x.shape[1]))
    for batch in np.array_split(ix, (len(ix) + 16383) // 16384):
        z = x[batch] - center
        k.addmm_(z.T, z * a[batch, None])
    k = k.double().cpu().numpy()
    k = (k + k.T) / 2.
    val, vec = np.linalg.eigh(k)
    order = np.argsort(-np.abs(val))[:rank]
    v = vec[:, order]
    val = val[order]
    check(np.allclose(k @ v, v * val), 'Eigen residual')
    v *= np.sign(v[np.argmax(abs(v), axis=0), np.arange(rank)])
    return center, x.new_tensor(v), a.abs(), val


def expand(x, center, v, w, arm, seed):
    check(arm in ARMS, 'Unknown mode')
    if arm == 'permute':
        v = v[np.random.default_rng(seed).permutation(len(v))]
    z = (x @ v) - (center @ v)
    if arm != 'linear':
        z.square_()
    loc = w @ z
    z.sub_(loc)
    scale = (w @ z.square()).sqrt()
    check(torch.isfinite(scale).all().item() and scale.min().item() > 0., 'Feature scale')
    z.div_(scale)
    check(torch.isfinite(z).all().item(), 'Nonfinite basis')
    return torch.cat([x, z], dim=1), dict(location=loc.tolist(), scale=scale.tolist())
