"""Training-only step size for an initial contextual direction."""

import torch
from torch.nn.functional import softplus

from l1_encode import check
from l176_geometry import risks

ARMS = ('learned', 'shuffle', 'sign', 'terminal', 'joint')


def scalar(m, a, w):
    descent = w @ (torch.sigmoid(-m) * a)
    bound = .25 * (w @ a.square()) + .002
    step = descent.clamp(min=0.) / bound
    return step, descent, bound


def direction(z):
    check(z.norm().item() > 0., 'Empty direction')
    return z / z.norm()


def solve(f, terms, base, train, scale, final, shuffled=False):
    h, _, owner, wt, perm, n = f
    row, index, impact = terms
    x = h.double()
    device = x.device
    wt = wt.double()
    row, ix = [torch.as_tensor(v, dtype=torch.long, device=device) for v in (row, index)]
    impact = torch.as_tensor(impact, device=device, dtype=torch.float64) * .25
    start = torch.as_tensor(base, device=device, dtype=torch.float64) / scale

    def delta(vec, linear):
        t = x @ vec
        if not linear:
            t = t.tanh()
        if shuffled:
            t = t[perm]
        mean = t.new_zeros(n).index_add(0, owner, wt * t)
        y = torch.cat([t - mean[owner], t.new_zeros(1)])
        return torch.zeros_like(start).index_add(0, row, y[ix] * impact) / scale

    origin = x.new_zeros(x.shape[1], requires_grad=True)
    objective = risks(start + delta(origin, False), train)
    g = -torch.autograd.grad(objective[0], origin, retain_graph=not shuffled)[0]
    if shuffled:
        candidates = dict(shuffle=direction(g))
    else:
        r = -torch.autograd.grad(objective[1], origin)[0]
        candidates = dict(learned=direction(g), sign=direction(g.sign()),
                          terminal=direction(final.double()),
                          joint=direction(direction(g) + direction(r)))
    pairs, w = train['ordinary']
    i, j = pairs.T
    m = start[i] - start[j]
    output = {}
    for key, v in candidates.items():
        dot = delta(v, True)
        s, amount, bound = scalar(m, dot[i] - dot[j], w)
        check(abs((amount - g @ v).item()) < 1.e-8, 'Derivative mismatch')
        coef = (v * s).float()
        z = start + delta(coef.double(), False)
        actual = w @ softplus(z[j] - z[i]) + .001 * coef.double().square().sum()
        output[key] = dict(step=s.item(), amount=amount.item(), upper=bound.item(),
                           loss=[objective[0].item(), actual.item()], coef=coef.cpu().tolist())
    return output
