"""Human preference relation as an event, without specifying a winner."""

import numpy as np
from scipy.special import expit
import torch
from torch.nn.functional import softplus

from l1_encode import check
from l123_bias import balance
from l168_gate import gate

ARMS = ('learned', 'soft', 'shuffle', 'sides')
SEED = 18601


def strict(rect, grade):
    level = grade[rect]
    return rect[(level >= 0).all(1) & (level[:, ::2] != level[:, 1::2]).all(1)]


def relation(rect, grade):
    g = grade[rect]
    check(len(g) and (g >= 0).all(), 'Incomplete ratings')
    check((g[:, ::2] != g[:, 1::2]).all(), 'Tied ratings')
    sides = g[:, ::2] > g[:, 1::2]
    return (sides[:, 0] == sides[:, 1]).astype(float), sides.astype(float)


def inputs(rect, group, held, teacher, grade, seed):
    check(not held[rect].any() and len(rect), 'Training rectangle')
    check((group[rect] == group[rect[:, :1]]).all(), 'Group split')
    rect = strict(rect, grade)
    event, sides = relation(rect, grade)
    m = teacher[rect[:, ::2]] - teacher[rect[:, 1::2]]
    check(np.isfinite(m).all(), 'Missing teacher')
    x, y = m.T
    soft = expit(np.logaddexp(0., x + y) - np.logaddexp(x, y))
    clusters = group[rect[:, 0]]
    rng = np.random.default_rng(seed)
    perm = event.copy()
    for key in np.unique(clusters):
        mask = clusters == key
        perm[mask] = rng.permutation(event[mask])
    w = balance(clusters)
    check(np.isclose(w @ perm, w @ event), 'Class mass')
    targets = dict(learned=event, soft=soft, shuffle=perm, sides=sides)
    meta = dict(n=len(rect), same=int(event.sum()), groups=len(np.unique(clusters)),
                changed=int((perm != event).sum()), rate=float(w @ event))
    return (rect, w, targets), meta


def risk(m, t, arm):
    if arm == 'sides':
        return (softplus(m) - t * m).mean(1)
    a, b = m.T
    z = softplus(a + b) - torch.logaddexp(a, b)
    return softplus(z) - t * z


def evaluate(rows, grade, group, scores):
    rect = strict(rows, grade)
    same, _ = relation(rect, grade)
    out = {}
    for tag, flag in [('same', True), ('opposite', False)]:
        ix = rect[same == flag]
        w = balance(group[ix[:, 0]])
        data = out[tag] = dict(n=len(ix))
        for k, v in scores.items():
            m = v[ix[:, ::2]] - v[ix[:, 1::2]]
            check(np.isfinite(m).all(), 'Missing margins')
            z = np.sign(m).prod(1)
            ok = z == (1 if flag else -1)
            data[k] = [float(ok.mean()), float(w @ ok), int(ok.sum()), int((z == 0).sum())]
    return out


def fit(design, terms, base, held, aux, extra, arm, steps=64):
    check(arm in ARMS, 'Unknown mode')
    rect, mass_r, y = extra
    check(not held[rect].any(), 'Held rectangle')
    device = design[0].device
    ids = torch.as_tensor(rect, device=device, dtype=torch.long)
    wr, yr = [torch.as_tensor(z, device=device, dtype=torch.float32)
              for z in (mass_r, y[arm])]
    i, j, mass, targets, _ = aux
    rms = np.sqrt(mass @ np.square(base[i] - base[j]))
    check(np.isfinite(rms) and rms > 0., 'Baseline')
    check(not held[i].any() and not held[j].any(), 'Training overlap')
    row, index, impact = terms
    used = ~held[row]
    row, index, i, j = [torch.as_tensor(v, device=device, dtype=torch.long)
                        for v in (row[used], index[used], i, j)]
    alpha, beta, wt, target = [torch.as_tensor(v, device=device, dtype=torch.float32)
                               for v in (base / rms, impact[used] / rms, mass, targets['learned'])]
    params = torch.zeros(design[0].shape[1], device=device, requires_grad=True)
    gain = torch.ones((), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([params, gain], lr=.003)
    losses = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        adjustment = gate(design, params, 'learned')
        values = alpha.index_add(0, row, beta * adjustment[index])
        z = gain * (values[i] - values[j])
        cost = softplus(z) - target * z
        margins = gain * (values[ids[:, ::2]] - values[ids[:, 1::2]])
        primary = wt @ cost
        secondary = wr @ risk(margins, yr, arm)
        objective = .5 * (primary + secondary) + .001 * params.square().sum()
        if step in (0, steps):
            losses.append([objective.item(), primary.item(), secondary.item()])
        if step == steps:
            break
        objective.backward()
        optimizer.step()
    check(np.isfinite(losses).all() and gain.item() > 0., 'Unstable fit')
    return params.detach(), dict(loss=losses, gain=gain.item(), scale=float(rms),
                                 coef=params.detach().cpu().tolist())
