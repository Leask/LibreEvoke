"""Offline diagnostic: silence open documents without changing any retained code."""

from pathlib import Path
import sys

import numpy as np

from l4_axis import calibration, panel
from l4_axis_fit import SEEDS
from l4_choice_eval import losses
from l4_decide import ROUTE
from l4_joint import evaluate, requirements, view
from l4_repair import verified
from l4_run import check, save
from l4_score import array_digest


def replay(code, views, queries, unit):
    valid = code.any(1)
    pairs, lost = 0, 0
    for (rows, base, data), u in zip(views, queries, strict=True):
        record, _, hits, inc = evaluate(rows, base, unit, *data[2:4], u, code)
        valid &= hits
        lost += record['lost'][0]
        pairs += losses(rows, base, base + unit * inc)
    return valid, dict(dual=int(valid.sum()), docs=int(code.any(1).sum()), lost=lost, pairs=pairs)


def permitted(changes, targets):
    ok = []
    for inc, (limit, gap) in zip(changes, targets, strict=True):
        ok.append(((inc <= limit + 1e-6) & (inc >= gap - 1e-6)).all(0))
    return np.logical_and.reduce(ok)


def audit(views, queries, unit, code, wanted, expected):
    targets = [requirements(r, b / unit) for r, b, _ in views]
    changes = [evaluate(r, b, unit, *data[2:4], u, code)[3]
               for (r, b, data), u in zip(views, queries, strict=True)]
    safe = wanted & permitted(changes, targets)
    masks = dict(original=code.any(1), certified=wanted, safe=safe)
    results = {}
    for key, mask in masks.items():
        hits, result = replay(code * mask[:, None], views, queries, unit)
        if key == 'original':
            original = hits
            check(result['dual'] == expected['actual']['dual'], 'Readback')
        result.update(recovered=int((hits & ~original).sum()), dropped=int((original & ~hits).sum()))
        results[key] = result
    check(results['safe']['dual'] == expected['opened'] and not results['safe']['pairs']
          and not results['safe']['lost'], 'Bad protected replay')
    return results


def main(out, name, pin):
    src, info = verified(name, pin)
    _, diag = verified(*info['diagnosis'])
    _, fit = verified(*diag['source'])
    bank, origin = verified(*fit['source'])
    idf, unit = calibration('j18', ROUTE)
    docs, rows, q, d = panel(False)
    views = [view(docs, d, rows, q, idf),
             view(docs, d, rows, q, idf, origin['view'], 'B')]
    results = {}
    for seed in SEEDS:
        with np.load(bank / f'{seed}.npz', allow_pickle=False) as z:
            wanted, queries = z['J'].any(1), (z['ua'], z['ub'])
        result = {}
        for arm in 'GM':
            expected = info['results'][str(seed)]['stats'][arm]
            with np.load(src / f'read{arm}{seed}.npz', allow_pickle=False) as z:
                code = z['code']
            check(array_digest(code) == expected['signature'], 'Index drift')
            result[arm] = audit(views, queries, unit, code, wanted, expected)
        results[str(seed)] = result
    save(out / 'summary.json', dict(results=results, source=[name, pin]))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
