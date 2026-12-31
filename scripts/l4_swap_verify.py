"""L4.20 post hoc: verify frozen odds and localize missed opportunities."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from l4_axis import calibration, support
from l4_choice import dictionary
from l4_decide import ROUTE
from l4_ladder import load
from l4_prior_fit import design, geometry
from l4_repair import verified
from l4_response_fit import enable
from l4_run import check, save
from l4_swap import EPS, ROLES, SEEDS, inputs, legal, panel, replay
from l4_swap_audit import opportunities
from l4_swap_fit import FOLDS, features
from l4_swap_joint import guard, replace
from l4_switch_fresh import documents


def losses(rows, base, new):
    counts = dict(single=0, coupled=0, both=0, rescued=0, demoted=0, elevated=0)
    for row, x, y in zip(rows, base, new, strict=True):
        p, n = (np.array(row[k], int) for k in ('positive', 'negative'))
        won = x[p, None] > x[n]
        broke = won & (y[p, None] <= y[n])
        fall = won & (y[p, None] <= x[n])
        rise = won & (x[p, None] <= y[n])
        counts['single'] += int((broke & (fall | rise)).sum())
        counts['coupled'] += int((broke & ~(fall | rise)).sum())
        counts['both'] += int((broke & fall & rise).sum())
        counts['rescued'] += int((~broke & (fall | rise)).sum())
        counts['demoted'] += int((broke & fall).sum())
        counts['elevated'] += int((broke & rise).sum())
    return counts


def verify_odds(folder, tag, x, saved):
    def tensor(arr):
        return torch.as_tensor(arr, device=x.device)

    model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 3))
    weights = load(folder, tag + '_net')
    model.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
    model.to(x.device).eval()
    z = (x.flip(0) - tensor(saved['mu'])) / tensor(saved['scale'])
    raw = model(z).flip(0) + tensor(saved['mass']).log()
    check(np.array_equal((raw[:, 0]-raw[:, 1]).cpu().numpy(), saved['odds']),
          'Restored student order drift')


def displacement(t, seed, mask):
    """Prior-only comparator: least relative merit sacrificed first."""
    d, k, a = np.nonzero(mask)
    b = t[f'S{seed}'][d, k]
    return np.log(t['merit'][d, a]) - np.log(t['merit'][d, b])


def rank_fit(src, seed, labels, mask, odds, bank, latest):
    pooled, docs = {}, set()
    for label in labels:
        rows, _ = panel(bank, latest, label)
        docs.update(i for r in rows for i in r['positive'])
        for k, v in load(src, f'{label}{seed}').items():
            pooled[k] = pooled.get(k, 0) + v
    good = guard(pooled) & (sum(pooled[k] for k in ROLES) > EPS)
    check(set(np.nonzero(good)[0]) <= docs, 'Training example drift')
    return opportunities(pooled, mask, odds)


@torch.inference_mode()
def main(out, name, pin):
    enable()
    _, last = verified(name, pin)
    _, readout = verified(*last['source'])
    locked, log = verified(*readout['source'])
    fit, info = verified(*log['source'])
    _, oracle = verified(*info['source'])
    src, meta = verified(*oracle['source'])
    t, unit, bank, latest = inputs(*meta['source'])
    idf, ref = calibration('j18', ROUTE)
    _, d, _ = documents()
    y = support(d, idf, 96)
    check(unit == ref and np.array_equal(y['keys'], t['keys']), 'Basis')
    common = geometry(d, y, idf, dictionary(), 'cuda')
    stats = {}
    for seed in SEEDS:
        slots = t[f'S{seed}']
        mask = legal(t[str(seed)], slots)
        batch = design(common, t, seed, 'cuda')
        x = features(batch, slots, np.nonzero(mask))
        prior = displacement(t, seed, mask)
        for held, (labels, _) in FOLDS.items():
            tag = f'{held}{seed}'
            student = load(fit, tag)
            verify_odds(fit, tag, x, student)
            grid = np.full(mask.shape, -np.inf)
            grid[mask] = student['odds']
            chosen = np.arange(len(slots)), student['drop'], student['add']
            check(np.array_equal(grid[chosen], grid.max((1, 2))), 'Wrong proposal')
            rows, q = panel(bank, latest, held)
            base, _ = replay(q, t, seed, unit, slots)
            actions = load(locked, tag)
            record = dict(prior=opportunities(load(src, tag), mask, prior),
                          train=rank_fit(src, seed, labels, mask, student['odds'],
                                         bank, latest))
            for arm in ('positive', 'eligible', 'control', 'policy'):
                alt = replace(slots, tuple(actions[arm]))
                new, _ = replay(q, t, seed, unit, alt)
                r = losses(rows, base, new)
                check(r['single'] + r['coupled'] == readout['stats'][tag][arm]['loss'],
                      'Broken pair mismatch')
                record[arm] = r
            stats[tag] = record
            print(tag, flush=True)
    save(out / 'summary.json', dict(source=[name, pin], stats=stats))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
