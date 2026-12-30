"""Fit-only structured choice over all legal, unordered sets of three slots."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from l4_axis import calibration, panel
from l4_axis_fit import SEEDS
from l4_choice import (DOCS, K, archive, choose, dictionary, features, network,
                       predict, restore, scores, survey)
from l4_decide import ROUTE
from l4_joint import matrix, requirements, view
from l4_prefix import feasible_sets
from l4_repair import inputs, permute, verified
from l4_response_fit import enable
from l4_run import check, save
from l4_score import array_digest


def log_partition(z):
    """Sum each i < j < k once, grouped by middle index j."""
    middle = z[:, 1:-1]
    left = torch.logcumsumexp(z[:, :-2], 1)
    right = torch.logcumsumexp(z[:, 2:].flip(1), 1).flip(1)
    return torch.logsumexp(left + middle + right, 1)


def legal_mass(z, choices):
    """Exact first derivative via sparse inclusion rates; no padded cube."""
    values = z.detach().cpu().numpy()
    total = np.zeros(len(values))
    marginal = np.zeros_like(values)
    for i, options in enumerate(choices):
        x = values[i]
        a, b, c = options.T
        logits = x[a] + x[b] + x[c]
        bias = logits.max()
        weights = np.exp(logits - bias)
        norm = weights.sum()
        total[i] = bias + np.log(norm)
        for ids in (a, b, c):
            marginal[i] += np.bincount(ids, weights=weights, minlength=len(x))
        marginal[i] /= norm
    grad = torch.as_tensor(marginal, device=z.device)
    return torch.as_tensor(total, device=z.device) + ((z - z.detach()) * grad).sum(1)


def objective(logits, choices):
    z = logits.double()
    return (log_partition(z) - legal_mass(z, choices)).mean()


def solutions(views, queries, c, wanted, problems):
    matrices = [matrix(*v[2][2:4], u, c) for v, u in zip(views, queries, strict=True)]
    limits, gaps = zip(*problems, strict=True)
    limit, target = np.vstack(limits), np.vstack(gaps)
    triples = np.array(list(combinations(range(c.shape[1]), K)))
    docs, options, best = [], [], []
    for p in np.flatnonzero(wanted):
        effect = np.vstack([m[p] for m in matrices]) * np.abs(c[p])
        legal, _ = feasible_sets(effect, c[p] != 0, limit[:, p], target[:, p], triples)
        if len(legal):
            costs = effect.sum(0)[legal].sum(1)
            options.append(legal)
            best.append(legal[[costs.argmin()]])
            docs.append(p)
    dual = (gaps[0].any(0) & gaps[1].any(0))[docs]
    return np.array(docs), dual, options, best


def fit(batch, c, choices, seed, steps=80):
    x = torch.as_tensor(batch, device='cuda')
    valid = torch.as_tensor(c != 0, device='cuda')
    model = network(x.shape[-1], seed, 'cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    trace = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = objective(predict(model, x, valid, False), choices)
        if step in (0, steps):
            trace.append(loss.item())
        if step < steps:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    return model.eval(), trace


def analyze(seed, path, src, out, views, unit, idf, atoms, meta, diagnostic):
    with np.load(src / f'{seed}.npz', allow_pickle=False) as z:
        c, wanted, queries = z['c'], z['J'].any(1), (z['ua'], z['ub'])
    targets = [requirements(r, b / unit) for r, b, _ in views]
    ids, dual, options, best = solutions(views, queries, c, wanted, targets)
    check(dual.sum() == diagnostic['safe'], 'Coverage drift')
    _, d, _, y, _, _ = views[0][2]
    values = inputs(d, y, idf, c, 'E')
    gate = restore(path, f'gate{seed}', values.shape[-1], seed)
    opened = scores(gate, values, c, True) >= meta['cut']
    with np.load(path / f'readJ{seed}.npz', allow_pickle=False) as z:
        check(opened.sum() == DOCS and np.array_equal(opened, z['code'].any(1)), 'Gate drift')
    features_ = features(values, atoms, y['keys'], seed, 'J')
    stats, picks, hits = {}, {}, {}
    for arm in 'GMP':
        batch = features_[ids]
        if arm == 'P':
            batch = permute(batch, c[ids] != 0, seed)
        net, trace = fit(batch, c[ids], best if arm == 'M' else options, seed)
        name = f'{arm}{seed}'
        archive(out, name, net)
        logits = scores(net, features_, c)
        code = choose(c, logits, opened)
        copy = restore(out, name, features_.shape[-1], seed)
        other = scores(copy, features_[::-1].copy(), c[::-1].copy())
        check(np.array_equal(logits, other[::-1]), 'Round trip')
        order = np.argsort(-np.where(c != 0, logits, -np.inf), axis=1, kind='stable')
        picks[arm] = np.sort(order[ids, :K], 1)
        good = np.array([(t == s).all(1).any()
                         for t, s in zip(options, picks[arm], strict=True)])
        hits[arm] = good & dual
        report, metrics = survey(views, unit, queries, code, targets)
        stats[arm] = dict(all=int(good.sum()), safe=int(hits[arm].sum()),
                          opened=int((hits[arm] & opened[ids]).sum()), loss=trace,
                          actual=report, signature=array_digest(code))
        np.savez(out / f'read{name}.npz', code=code, metrics=metrics, chosen=picks[arm])
        print(seed, arm, stats[arm]['safe'], report['dual'], trace)
    shared = hits['G'] & hits['M']
    different = (picks['G'] != picks['M']).any(1)
    return dict(stats=stats, joint=int(wanted.sum()), train=len(ids), dual=int(dual.sum()),
                shared=int(shared.sum()), different=int((shared & different).sum()))


def main(out, name, pin):
    enable()
    _, audit = verified(name, pin)
    path, info = verified(*audit['source'])
    src, origin = verified(*info['source'])
    idf, unit = calibration('j18', ROUTE)
    docs, rows, q, d = panel(False)
    views = [view(docs, d, rows, q, idf),
             view(docs, d, rows, q, idf, origin['view'], 'B')]
    atoms = dictionary()
    results = {str(s): analyze(s, path, src, out, views, unit, idf, atoms,
                               info['results'][str(s)], audit['results'][str(s)]) for s in SEEDS}
    save(out / 'summary.json', dict(results=results, diagnosis=[name, pin],
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
