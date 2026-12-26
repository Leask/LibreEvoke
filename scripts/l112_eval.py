"""Paired FIT/CAL diagnostics. No access to HOLD outcomes."""

from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_scores import SEEDS
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l19_head import STATES
from l111_eval import extract, interval
from l111_pairs import diagnostic, margins, radial
from l112_data import ARMS, apply, inputs, pair_inputs
from l112_head import QueryHead, channels
from l112_train import OBJECTIVES, exposure, identity


def component_mean(v, g, mask=None):
    mask = np.ones(len(g), bool) if mask is None else mask
    _, ix = np.unique(g[mask], return_inverse=True)
    return np.bincount(ix, weights=v[mask]) / np.bincount(ix)


def exposure_groups(data, freq):
    m = data['mass']
    f = freq[data['atoms'][data['row']]]
    total = m.reshape(-1, 128).sum(1)
    rare = (m * (f <= 12)).reshape(-1, 128).sum(1)
    mask = (rare * 2 >= total) & (total > 0.)
    stats = dict(low=int(mask.sum()), groups=int(len(np.unique(data['g'][mask]))),
                 unseen=float(m[f == 0].sum() / m.sum()), n=len(mask))
    return mask, stats


@torch.no_grad()
def evaluate(src, data, freq, lock, split):
    q, d, alpha = src[0][0], src[1], src[3]
    g, e = data['g'], data['e']
    base = data['sem']
    word = data['lex']
    gap = base + alpha * word
    joint = (gap > 0.).all(1)
    rare, stats = exposure_groups(data, freq)
    records, scores, net, changes = {}, {}, {}, {}
    records['base'] = joint.astype('d')
    v = src[-1].cuda()

    def score(key, vec):
        s = margins(vec, d, e)
        out = diagnostic(base, word, s, alpha)
        arr, net[key] = extract(out, g)
        records[key] = out['joint'].astype('d')
        scores[key] = float(arr[:, 0].mean())
        changes[key] = s - base

    for seed in SEEDS:
        for arm in ARMS:
            pack = channels(data, v, freq, arm, seed)
            for obj in OBJECTIVES:
                key = obj + arm + '-' + str(seed)
                path = STATES / (key + '.pt')
                check(lock['states'][key] == digest(path), key)
                model = QueryHead()
                model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
                change = model.cuda().eval()(pack, arm).cpu().numpy()
                check(np.isfinite(change).all() and np.abs(change).max() <= .25, 'Out of bounds')
                encoded = apply(q, data, change)
                score(key, encoded)
                if arm == 'G':
                    score(obj + 'R-' + str(seed), radial(q, encoded))

    def avg(values, name):
        return np.mean([values[name + '-' + str(s)] for s in SEEDS], axis=0)

    base_rate = float(component_mean(joint, g).mean())
    summary = {}
    for obj in OBJECTIVES:
        arms = {a: avg(records, obj + a) for a in (*ARMS, 'R')}
        comp = {a: interval(component_mean(arms['G'] - value, g))
                for a, value in dict(arms, base=joint).items() if a != 'G'}
        details = {}
        for arm, value in arms.items():
            delta = value - joint
            sides = np.mean([changes[obj + arm + '-' + str(s)] > 0. for s in SEEDS], axis=0)
            miss = gap <= 0.
            helpful = component_mean((sides * miss).mean(1), g).mean()
            details[arm] = dict(
                joint=float(component_mean(value, g).mean()),
                net=interval(avg(net, obj + arm)),
                gain=float(component_mean(value * ~joint, g).mean()),
                loss=float(component_mean((1. - value) * joint, g).mean()),
                helpful=float(helpful / component_mean(miss.mean(1), g).mean()),
                low=interval(component_mean(delta, g, rare)),
                high=interval(component_mean(delta, g, ~rare)))
        summary[obj] = dict(details=details, vs=comp)
        print(split, obj, base_rate, {k: round(r['joint'], 6) for k, r in details.items()})
    path = OUT / (split + '-scores.npz')
    check(not path.exists(), 'Existing evaluation')
    np.savez_compressed(path, groups=g, base=base, lexical=word, rare=rare, **changes)
    return dict(base=base_rate, stats=stats, scores=scores, summary=summary, sha=digest(path))


def gates(primary):
    vs = primary['vs']
    return dict(gain=vs['base']['mean'] >= .005, net=primary['details']['G']['net']['mean'] > 0.,
                positive=all(vs[k]['ci'][0] > 0. for k in ('base', 'B', 'I', 'S', 'R')))


def main():
    torch.set_num_threads(1)
    idle()
    lock = receipt('lock')
    check(lock['config'] == receipt('config') == identity(), 'Config drift')
    check(not (OUT / 'report.json').exists(), 'Already evaluated')
    trace = verify_trace(lock)
    src = inputs()
    check(src[3] == lock['alpha'], 'Coefficient drift')
    fit = pair_inputs(src, 'fit')
    freq, fixed = exposure(fit, src[-1])
    check(fixed == lock['unchanged'], 'Shuffle drift')
    report = dict(lock=digest(OUT / 'lock.json'), trace=trace)
    for split in ('fit', 'cal'):
        data = fit if split == 'fit' else pair_inputs(src, split)
        report[split] = evaluate(src, data, freq, lock, split)
    checks = gates(report['cal']['summary']['M'])
    report.update(checks=checks, advance=all(checks.values()))
    bind(OUT / 'report.json', report)
    print(checks)


if __name__ == '__main__':
    main()
