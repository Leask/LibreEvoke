"""L4.21: independent credit and damage regressions, no work in labels."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from l4_axis import calibration, support
from l4_choice import archive, dictionary
from l4_decide import ROUTE
from l4_ladder import load
from l4_prior_bank import walk
from l4_prior_fit import design, geometry
from l4_repair import verified
from l4_response_fit import enable
from l4_run import check, save
from l4_swap import EPS, SEEDS, inputs, legal, panel
from l4_swap_fit import FOLDS, features
from l4_swap_verify import displacement
from l4_switch_fresh import documents
from l4_transfer import net


def targets(parts):
    gains, risks = [], []
    for m in parts:
        value = net(m)
        loss = (m['loss'] > 0) | (m['exits'] > 0)
        gains.append(np.maximum(0., np.minimum(m['own'], value)))
        risks.append(np.maximum(.1 * loss, np.maximum(-m['own'], -value)))
    credit = .5 * (np.mean(gains, axis=0) + np.minimum(*gains))
    damage = np.maximum(*risks)
    return np.where(credit > EPS, credit, 0.), np.where(damage > EPS, damage, 0.)


def aggregate(folder, labels, seed):
    parts = [{}, {}]
    for label in labels:
        for i, m in enumerate(parts):
            for k, v in load(folder, f'{label}{seed}_{i}').items():
                m[k] = m.get(k, 0) + v
    return parts


def shortlist(mask, order, width=10):
    scores = np.full(mask.shape, -np.inf)
    scores[mask] = order
    flat = scores.reshape(len(mask), -1)
    top = np.argsort(-flat, kind='stable')[:, :width]
    keep = np.zeros_like(flat, bool)
    np.put_along_axis(keep, top, True, 1)
    return keep.reshape(mask.shape) & mask


def model(dim, seed, device):
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, 1))
    nn.init.zeros_(head[-1].bias)
    nn.init.zeros_(head[-1].weight)
    return head.to(device)


def regress(out, key, z, index, y, seed):
    head = model(z.shape[1], seed, z.device)
    opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
    x = z[index]
    mean = float(y.mean())
    check(mean > 0 and len(y) == len(x), 'Missing supervision')
    weight = torch.as_tensor(y/mean, device=z.device, dtype=z.dtype)
    trace = []
    for i in range(121):
        eta = head(x).squeeze(-1)
        loss = (eta.exp() - weight * eta).mean()
        if i in (0, 60, 120):
            trace.append(float(loss.detach()))
        if i < 120:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    archive(out, key, head)
    with torch.no_grad():
        value = head(z).squeeze(-1).exp() * mean
        check(bool(torch.isfinite(value).all() and (value > 0).all()), 'Rate')
        restored = model(z.shape[1], seed, z.device)
        restored.load_state_dict({k: torch.as_tensor(v)
                                  for k, v in load(out, key).items()})
        repeat = restored(z.flip(0)).squeeze(-1).flip(0).exp() * mean
        check(torch.equal(value, repeat), 'Restored rates drift')
    return value.cpu().numpy(), dict(mean=mean, count=int((y > 0).sum()), trace=trace)


def train(out, held, seed, x, mask, src, bank, latest, slate):
    labels, _ = FOLDS[held]
    docs = set()
    for label in labels:
        rows, _ = panel(bank, latest, label)
        docs.update(i for row in rows for i in row['positive'])
    index = np.flatnonzero(np.isin(np.nonzero(mask)[0], sorted(docs)))
    pos = torch.as_tensor(index, device=x.device)
    mu, std = x[pos].mean(0), x[pos].std(0).clamp_min(1e-4)
    z = (x - mu) / std
    tag = f'{held}{seed}'
    params = dict(mu=mu.cpu().numpy(), std=std.cpu().numpy(), slate=slate[mask])
    stats = dict(labels=labels, docs=len(docs), actions=len(index), slate=int(slate.sum()))
    truth = targets(aggregate(src, labels, seed))
    for i, key in enumerate(('credit', 'risk')):
        y = truth[i][mask][index]
        pred, record = regress(out, tag + '_' + key, z, pos, y, seed + 421*i)
        params[key], stats[key] = pred, record
    np.savez(out / f'{tag}.npz', **params)
    print(tag, stats, flush=True)
    return stats


def main(out, name, pin):
    enable()
    _, meta = verified(name, pin)
    check(meta['ready'], 'No cross-frame evidence')
    src, info = verified(*meta['source'])
    prior, _ = walk(*info['source'], 'j64')
    t, unit, bank, latest = inputs(*info['source'])
    idf, ref = calibration('j18', ROUTE)
    _, d, _ = documents()
    y = support(d, idf, 96)
    check(unit == ref and np.array_equal(y['keys'], t['keys']), 'Basis')
    common = geometry(d, y, idf, dictionary(), 'cuda')
    results = {}
    for seed in SEEDS:
        batch = design(common, t, seed, 'cuda')
        mask = legal(t[str(seed)], t[f'S{seed}'])
        x = features(batch, t[f'S{seed}'], np.nonzero(mask))
        nearest = shortlist(mask, displacement(t, seed, mask))
        for held in FOLDS:
            key = f'{held}{seed}'
            slate = nearest | shortlist(mask, load(prior, key)['odds'])
            results[key] = train(out, held, seed, x, mask, src, bank, latest, slate)
    save(out / 'summary.json', dict(source=[name, pin], results=results,
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
