"""L4.15: distill a feasible action, its local support, and its required gap."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus

from l4_abstain import backbone, read, split
from l4_abstain_eval import actions
from l4_axis import WIDTH, calibration, panel, routes
from l4_axis_eval import overlap
from l4_axis_fit import SEEDS, features, mean_context
from l4_decide import HEADS, ROUTE, fit_heads
from l4_kp_eval import frozen
from l4_ps_eval import measures
from l4_response import blocks
from l4_response_fit import enable
from l4_run import ROOT, check, save, sha, verify
from l4_score import array_digest
from l4_witness import PAD, TEACHER

CERT = '1d867d3a8111c34231ee7c9165fcf14671193acc21c77084de055541da25b370'
ARMS = ('E', 'W', 'P', 'T')


def inputs(d, y, idf, c, arm):
    # Document-local properties only; no query, fit rank or target slot in this vector.
    wide, keys = d['wide'], y['keys']
    index = np.arange(len(wide))[:, None]
    positions = np.stack([np.searchsorted(a, b) for a, b in zip(wide, keys, strict=True)])
    check(np.array_equal(wide[index, positions], keys), 'Missing source')
    weight = d['impact'][index, positions].astype(np.float32)
    relative = np.log1p(weight / weight.mean(1, keepdims=True).clip(min=1e-9))
    side = np.stack((relative, idf[keys], overlap(d, y), c / 127., np.abs(c) / 127.,
                     y['pos'] >= 0), axis=-1)
    h = features(d, y)
    if arm == 'T':
        h.fill(0)
    values = np.concatenate((h, side), axis=-1, dtype=np.float32)
    check(np.isfinite(values).all(), 'Nonfinite features')
    return values


def permute(values, valid, seed):
    result = values.copy()
    rng = np.random.default_rng(seed)
    for i, mask in enumerate(valid):
        j = np.flatnonzero(mask)
        result[i, j] = values[i, rng.permutation(j)]
    return result


def problem(rows, f, x, y, u, c, oracle, claims):
    check(not any(r['dev'] for r in rows), 'Fit only')
    check(oracle.dtype == c.dtype == np.int8 and np.all(np.abs(oracle) <= np.abs(c))
          and np.all(oracle.astype(int) * c >= 0), 'Invalid code')
    active = (oracle != 0).any(1)
    check(np.array_equal(claims.sum(0), active.astype(int)), 'Invalid owner')
    coef, gaps = np.zeros_like(c, dtype=float), np.zeros(len(c))
    index = split(x, u)
    for i, p in zip(*np.nonzero(claims), strict=True):
        check(i % 3 != 2 and p in rows[i]['positive'], 'Not a positive')
        keys = y['keys'][p].astype(np.int64) + WIDTH * (c[p] < 0)
        coef[p] = index[i, keys].toarray().ravel() / 127.
        gaps[p] = f[i, rows[i]['negative']].max() - f[i, p] + PAD
    check(((coef * np.abs(oracle)).sum(1) >= gaps - 1e-6).all()
          and (gaps[active] >= PAD).all(), 'Gap not certified')
    return coef, gaps


def network(seed, device):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(262, 32), nn.SiLU(), nn.Linear(32, 3))
    return net.to(device)


def outputs(model, batch, valid):
    h = blocks(model, batch)
    document = (h[..., 0] * valid).sum(1) / valid.sum(1).clamp_min(1)
    return document, h[..., 1], h[..., 2].sigmoid()


def balanced(score, yes, valid):
    positive, negative = yes & valid, ~yes & valid
    return .5 * (softplus(-score[positive]).mean() + softplus(score[negative]).mean())


def objective(outputs_, cap, target, coef, gap):
    doc, key, share = outputs_
    use = target > 0
    active = use.any(1)
    decision = balanced(doc, active, (cap > 0).any(1))
    support = balanced(key, use, active[:, None] & (cap > 0))
    size = (share[use] - target[use] / cap[use]).square().mean()
    # Conditional on the witness support, opponents never receive a bonus.
    raw = share * cap * use
    code = raw.round().detach() + (raw - raw.detach())
    actual = (coef * code).sum(1)
    deficit = ((gap - actual).relu() / (1. + gap))[active].square().mean()
    return torch.stack((decision, support, size, deficit))


def fit(values, c, oracle, coef, gap, seed, steps=80):
    model = network(seed, 'cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    batch, cap, target, coef, gap = [torch.as_tensor(a, device='cuda')
                                     for a in (values, np.abs(c).astype(np.float32),
                                               np.abs(oracle), coef, gap)]
    trace = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        pred = outputs(model, batch, cap > 0)
        losses = objective(pred, cap, target, coef, gap)
        if step in (0, steps):
            trace.append(losses.detach().tolist())
        if step < steps:
            losses.sum().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return model.eval(), trace


@torch.no_grad()
def infer(model, values, c, device='cuda'):
    args = [torch.as_tensor(a, device=device) for a in (values, c != 0)]
    tensors = outputs(model, *args)
    check(all(torch.isfinite(t).all() for t in tensors), 'Invalid head')
    return tuple(t.cpu().numpy() for t in tensors)


def cuts(pred, c, oracle):
    doc, key, _ = pred
    active = int((oracle != 0).any(1).sum())
    postings = np.count_nonzero(oracle)
    valid = c != 0
    check(active > 0 and valid.any(1).sum() >= active, 'Invalid document count')
    first = np.sort(doc[valid.any(1)])[-active]
    selected = key[valid & (doc >= first)[:, None]]
    check(len(selected) >= postings, 'Insufficient slots')
    return [float(first), float(np.sort(selected)[-postings])]


def compile_codes(pred, c, thresholds):
    doc, key, ratio = pred
    allow = (doc >= thresholds[0])[:, None] & (key >= thresholds[1])
    values = np.rint(ratio * c * allow).astype(np.int8)
    check(np.all(np.abs(values) <= np.abs(c)) and np.all(values.astype(int) * c >= 0),
          'Outside posting envelope')
    return values


def verified(name, pin):
    path = verify(ROOT / 'runs' / name, pin)
    for p in (path.parent / 'src').iterdir():
        check(sha(p) == sha(Path(__file__).with_name(p.name)), 'Parent source drift')
    return path, json.loads((path / 'summary.json').read_text())


def main(out):
    enable()
    path, info = verified('j30', CERT)
    check(info['admitted'] and info['teacher'] == TEACHER and info['origin'] == HEADS,
          'No certified supervision')
    docs, rows, q, d = panel(False)
    base = frozen(docs, rows, q, d)[0]['F']
    check(info['base'] == array_digest(base), 'Fit drift')
    src, records = fit_heads()
    idf, unit = calibration('j18', ROUTE)
    x, y, signs, _, work = routes(q, d, rows, idf)
    data = q, d, x, y, signs, mean_context(q)
    heads = {}
    for seed in SEEDS:
        _, _, u, c = backbone(src, records, seed, data, False, True)
        full = read(x, y, u, c, unit)[0]
        with np.load(path / f'{seed}.npz', allow_pickle=False) as z:
            for arm in ARMS:
                name = 'W' if arm == 'W' else 'E'
                oracle = z[name]
                coef, gaps = problem(rows, base / unit, x, y, u, c, oracle, z[name + '_repairs'])
                values = inputs(d, y, idf, c, arm)
                train = permute(values, c != 0, seed) if arm == 'P' else values
                model, loss = fit(train, c, oracle, coef, gaps, seed)
                pred = infer(model, values, c)
                thresholds = cuts(pred, c, oracle)
                codes = compile_codes(pred, c, thresholds)
                subset = np.arange(len(c) - 1, 0, -3)
                replay = infer(model, values[subset], c[subset])
                check(np.array_equal(compile_codes(replay, c[subset], thresholds), codes[subset]),
                      'Batch dependency')
                change, visits, size = read(x, y, u, codes, unit)
                check(np.all(visits <= work) and np.all(change <= full + 1e-12),
                      'Unexpected posting')
                hit = int(((codes != 0) & (oracle != 0)).sum())
                stats = actions(rows, base, full, change)
                key = f'{arm}{seed}'
                heads[key] = dict(loss=loss, cuts=thresholds, size=size, hits=hit, actions=stats,
                                  slot_recall=float(hit / np.count_nonzero(oracle)),
                                  docs=int((codes != 0).any(1).sum()), signature=array_digest(codes),
                                  metrics=measures(base + change, rows).mean(0).tolist())
                np.savez(out / f'{key}.npz', **{k: t.detach().cpu().numpy()
                                                for k, t in model.state_dict().items()})
                print(key, size, hit, stats['repair_correct'], stats['keep_correct'])
    admitted = all(heads[f'E{s}']['slot_recall'] >= .1 and
                   heads[f'E{s}']['actions']['repair_correct'] > 0 for s in SEEDS)
    save(out / 'summary.json', dict(admitted=admitted, heads=heads, oracle=CERT,
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
