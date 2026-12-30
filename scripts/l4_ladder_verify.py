"""Post hoc cross-check using L4.16's exhaustive solver and fixed prefixes."""

from itertools import combinations
from math import comb
from pathlib import Path
import sys

import numpy as np

from l4_abstain import split
from l4_axis import WIDTH
from l4_axis_fit import SEEDS
from l4_joint import requirements
from l4_ladder import load, prefix
from l4_ladder_bank import panels
from l4_prefix import feasible_sets, prefixes
from l4_repair import verified
from l4_run import check, save


def bucket(data, mask):
    safe = mask & (data['choices'] > 0)
    return dict(rows=int(mask.sum()), safe=int(safe.sum()),
                uniform=float(data['chance'][safe].sum()),
                **{k: data[k][safe].sum(0).tolist() for k in 'GMPS'})


def verify_panel(out, i, run, orders, observed, routes, unit, rows):
    panel = load(run, f'panel{i}')
    controls = load(observed, f'contrast{i}')
    d = load(routes, 'docs')
    q = [load(routes, f'q{j}') for j in (i, i + 1)]
    problems = [requirements(r, t['base'] / unit)
                for r, t in zip(rows, q, strict=True)]
    cap, needs = [np.vstack(a) for a in zip(*problems, strict=True)]
    check(np.array_equal(panel['docs'], np.flatnonzero(
        problems[0][1].any(0) & problems[1][1].any(0))), 'Denominator')
    triples = np.array(list(combinations(range(96), 3)), np.int32)
    output = []
    for seed in SEEDS:
        k = f'n{seed}_'
        order = load(orders, str(seed))
        lookup = [split(prefix(t, 32), t[str(seed)][:, :32]).tocsc() for t in q]
        for j, p in enumerate(panel['docs']):
            c = d[str(seed)][p, :96]
            keys = d['keys'][p, :96] + WIDTH * (c < 0)
            effect = np.vstack([v[:, keys].toarray() for v in lookup]) / 127. * np.abs(c)
            valid = c != 0
            sets, n = feasible_sets(effect, valid, cap[:, p], needs[:, p], triples)
            check(bool(n) == panel[k + 'joint'][j] and
                  bool(len(sets)) == panel[k + 'safe'][j], 'Solver disagreement')
            row = dict(choices=len(sets), chance=len(sets) / comb(int(valid.sum()), 3),
                       gap=needs[:, p].max())
            for model, priority in order.items():
                row[model] = prefixes(sets, priority[p, :3])
                if len(sets):
                    rank = np.argsort(priority[p])
                    best = rank[sets].max(1).min() + 1
                    depth = controls[k + model][j]
                    check(best <= depth and (depth == 3 or best > depth // 2),
                          'Shortlist disagreement')
            output.append(row)
    data = {k: np.asarray([r[k] for r in output]) for k in output[0]}
    np.savez(out / f'checks{i}.npz', **data)
    gap = data['gap']
    z = data['choices']
    groups = dict(all=gap > 0, small=gap <= 1, medium=(gap > 1) & (gap <= 2),
                  large=(gap > 2) & (gap <= 3), beyond=gap > 3,
                  rare=(z > 0) & (z <= 100), common=z > 100)
    return {k: bucket(data, mask) for k, mask in groups.items()}


def main(out, name, pin):
    _, r51 = verified(name, pin)
    observed, r50 = verified(*r51['source'])
    orders, r49 = verified(*r50['source'])
    run, r48 = verified(*r49['source'])
    routes, r47 = verified(*r48['source'])
    _, r46 = verified(*r47['source'])
    _, _, rows, _, _, unit, _, _, groups = panels(*r46['source'])
    check(groups == r47['groups'] and unit == r47['unit'], 'Source')
    results = {label: verify_panel(out, i, run, orders, observed, routes,
                                   unit, rows[i:i + 2])
               for label, i in [('seen', 0), ('unseen', 2)]}
    save(out / 'summary.json', dict(source=[name, pin], results=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
