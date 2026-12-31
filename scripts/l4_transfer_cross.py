"""L4.21: choose edits on one frame, score them jointly on the other."""

from pathlib import Path
import sys

import numpy as np

from l4_kp_eval import measure
from l4_ladder import load
from l4_prior_audit import interval
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, SEEDS, inputs, legal, panel, replay
from l4_swap_attribution import by_prior
from l4_swap_joint import choose, conflicts, protection, replace, subset
from l4_transfer import frames, harmful, net, useful


def controls(table, seed, src, rng):
    ok = legal(table[str(seed)], table[f'S{seed}'])
    best = choose(net(src), ok & useful(src), src['visits'])
    capped = choose(net(src), ok & useful(src) & (src['visits'] <= 0),
                    src['visits'])
    d, k, a = best
    score = rng.random(ok[d].shape)
    j = np.where(ok[d], score, -1).reshape(len(d), -1).argmax(1)
    drop, add = np.divmod(j, ok.shape[2])
    # A conditional null, allowing the original edit when it is the sole
    # feasible alternative. Report the number of such forced matches.
    same = ok[d, k] & (src['visits'][d, k] == src['visits'][best][:, None])
    new = np.where(same, rng.random(same.shape), -1).argmax(1)
    choices = dict(best=best, capped=capped, prior=subset(by_prior(table, seed), d),
                   random=(d, drop, add), matched=(d, k, new))
    return choices, int((same.sum(1) == 1).sum())


def summarize(rows, q, t, seed, unit, m, choices):
    slots = t[f'S{seed}']
    s, work = replay(q, t, seed, unit, slots)
    base = measure(s, rows)[:, :2]
    stats, pairs = {}, {}
    safe, harm, value = useful(m), harmful(m), net(m)
    for arm, moves in choices.items():
        alt = replace(slots, moves)
        z, w = replay(q, t, seed, unit, alt)
        delta = measure(z, rows)[:, :2] - base
        pairs[arm] = delta.reshape(-1, 2, 2).mean(1)
        check((w-work).sum() == m['visits'][moves].sum(), 'Work mismatch')
        hot = conflicts(q, t, seed, moves).any(1)
        stats[arm] = dict(
            moved=len(moves[0]), safe=int(safe[moves].sum()),
            harm=int(harm[moves].sum()), silent=int((~hot).sum()),
            neutral=int((hot & ~safe[moves] & ~harm[moves]).sum()),
            positive=int((value[moves] > EPS).sum()),
            negative=int((value[moves] < -EPS).sum()),
            isolated=float(value[moves].sum()/len(rows)),
            extra=int((w-work).sum()), gain=float(delta[:, 0].mean()),
            recall=float(delta[:, 1].mean()), **protection(rows, s, z))
    return stats, pairs


def main(out, name, pin):
    src, meta = verified(name, pin)
    t, unit, bank, latest = inputs(*meta['source'])
    rng = np.random.default_rng(421)
    stats, family = {}, {}
    for label in 'abc':
        batch = frames(*panel(bank, latest, label))
        for seed in SEEDS:
            key = f'{label}{seed}'
            parts = [load(src, f'{key}_{i}') for i in range(2)]
            for i in (0, 1):
                arms, forced = controls(t, seed, parts[i], rng)
                ref, _ = summarize(*batch[i], t, seed, unit, parts[i],
                                   {'source': arms['best']})
                result, pairs = summarize(*batch[1-i], t, seed, unit,
                                          parts[1-i], arms)
                stats[f'{key}_{i}'] = dict(**result, **ref, singleton=forced)
                for k, v in pairs.items():
                    family.setdefault(k, []).append(v)
            print(key, flush=True)
    pooled, report = {}, {}
    draws = np.random.default_rng(421).integers(96, size=(10000, 96))
    for k, blocks in family.items():
        x = np.array(blocks).reshape(3, 3, 2, 32, 2)
        pooled[k] = x.mean((1, 2)).reshape(96, 2)
        report[k] = dict(directions=x[..., 0].mean((0, 1, 3)).tolist(),
                         groups=x[..., 0].mean((1, 2, 3)).tolist(),
                         gain=interval(pooled[k][:, 0], draws),
                         recall=interval(pooled[k][:, 1], draws))
    diff = {k: interval((pooled['best']-v)[:, 0], draws)
            for k, v in pooled.items() if k != 'best'}
    ready = (min(report['best']['directions']) > EPS and
             report['best']['gain'][1] > EPS and diff['random'][1] > EPS)
    np.savez(out / 'family.npz', **pooled)
    save(out / 'summary.json', dict(source=[name, pin], stats=stats,
                                    paired=diff, report=report, ready=ready))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
