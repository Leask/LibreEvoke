"""Only query information enters the bounded token and atom branches."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from l112_data import REG, device, hinge, permutation


def table(v, freq, arm, seed):
    norm = v.norm(dim=1)
    rng = np.random.default_rng(11200 + seed)
    if arm == 'S':
        v = v[permutation(freq, norm.cpu().numpy(), rng)]
    elif arm == 'I':
        v = device(rng.standard_normal(v.shape, dtype='f'), v.device)
    return F.normalize(v, dim=1)


def similarities(z, source, strength):
    """Mean affinity to other postings, never include the posting itself."""
    gram = z @ z.transpose(1, 2)
    same = source[:, :, None] == source[:, None, :]
    eye = torch.eye(z.shape[1], device=z.device, dtype=torch.bool)
    result = []
    for mask in (same & ~eye, ~same):
        for scale in (1., strength[:, None, :]):
            w = mask.float() * scale
            result.append((gram * w).sum(2) / w.sum(2).clamp_min(1.e-8))
    return torch.stack(result, dim=2)


def channels(pairs, v, freq, arm, seed):
    ids = torch.as_tensor(pairs['atoms'], dtype=torch.long, device=v.device)
    source = torch.as_tensor(pairs['origins'], device=v.device)
    strength = device(pairs['strength'], v.device)
    base = device(pairs['base'], v.device)
    extra = base.new_zeros((*ids.shape, 52))
    if arm not in ('T', 'B'):
        z = table(v, freq, arm, seed)
        rng = np.random.default_rng(11210)
        sketch = device(rng.standard_normal((v.shape[1], 48), dtype='f'), v.device)
        extra[:, :, :48] = (z @ sketch)[ids]
        if arm != 'V':
            for i in range(0, len(ids), 256):
                part = slice(i, i + 256)
                sims = similarities(z[ids[part]], source[part], strength[part])
                extra[part, :, 48:] = sims * 10.
    # Source positions are global in the upstream bank. Use local query IDs too.
    query = torch.arange(len(ids), device=v.device)[:, None]
    groups = source.long() + query * (source.max() + 1).long()
    _, index, count = torch.unique(groups.ravel(), return_inverse=True, return_counts=True)
    return base.flatten(0, 1), torch.cat((base, extra), dim=2).flatten(0, 1), index, count


def centered(x, index, count):
    pooled = x.new_zeros(len(count)).index_add_(0, index, x)
    share = (pooled / count)[index]
    return share, x - share


def branch(width):
    model = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1, bias=False))
    nn.init.zeros_(model[-1].weight)
    return model


class QueryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = branch(102)
        self.atom = branch(154)

    def forward(self, pack, arm):
        base, full, idx, count = pack
        shared = centered(self.token(base).flatten(), idx, count)[0]
        if arm != 'T':
            shared = shared + centered(self.atom(full).flatten(), idx, count)[1]
        return .25 * shared.reshape(-1, 64).tanh()


def optimize(pack, pairs, linear, target, objective, arm, seed, steps):
    torch.manual_seed(seed)
    model = QueryHead().to(target.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    a, _, row = linear
    w = device(pairs['w'], a.device)
    diagonal = F.normalize(device(pairs['mass'], a.device), p=1., dim=1)
    influence = torch.zeros_like(target).index_add_(0, row, diagonal * w[:, None])
    trace = []
    for _ in range(steps):
        change = model(pack, arm)
        if objective == 'M':
            loss = (influence * (change - target).square()).sum()
        else:
            cost = change.square().sum(1)[row]
            loss = w @ (hinge(change, linear).square() + REG * cost)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        trace.append(loss.detach())
    return model.eval(), torch.stack(trace).cpu().tolist()
