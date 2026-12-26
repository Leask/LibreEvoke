"""Exploratory: consistency of the same decisions under four refits."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT
from l114_complete import REPS, RUN, identity
from l114_score import js, read


def recurrence(base, changed):
    """Counts of distinct reversals rescued or damaged in 0..n repetitions."""
    check((base == base[0]).all(), 'Baseline drift')
    check(base.shape == changed.shape, 'Panel shape')
    wins = changed.sum(0)
    n = len(changed)
    return dict(rescued=np.bincount(wins[~base[0]], minlength=n + 1).tolist(),
                damaged=np.bincount(n - wins[base[0]], minlength=n + 1).tolist())


def consistency(rows):
    count = len(REPS)
    ids = rows['ix'].reshape(count, -1)
    check((ids == np.arange(ids.shape[1])).all(), 'Unpaired observations')
    g = rows['G'].reshape(ids.shape)
    result = recurrence(rows['base'].reshape(ids.shape), g)
    result['changed'] = {}
    for name in ('ordered', 'strength', 'direct'):
        other = rows[name].reshape(ids.shape)
        result['changed'][name] = dict(better=int((g & ~other).sum()), worse=int((other & ~g).sum()),
                                       distinct=int((g != other).any(0).sum()))
    return result


def main():
    run = json.loads((RUN / 'fit.json').read_text())
    report = json.loads((RUN / 'report.json').read_text())
    check(digest(RUN / 'fit.json') == report['fit'], 'Receipt')
    check(digest(RUN / 'lock.json') == run['lock'], 'Lock')
    check(identity() == json.loads((RUN / 'lock.json').read_text()), 'Source')
    check(digest(RUN / 'scored.npz') == report['sha'], 'Outcomes')
    data = read(RUN / 'scored.npz')
    results = consistency(data)
    runs = []
    for i in range(len(REPS)):
        path = RUN / f'r{i}.npz'
        check(digest(path) == run['files'][path.name], 'Predictions')
        runs.append(read(path))
    stats = []
    for a, b in combinations(runs, 2):
        p, q = a['G_share'], b['G_share']
        # Weigh a sign match by the mean predicted importance, not slot count.
        same = a['G_sign'] == b['G_sign']
        stats.append(dict(js=float(js(p, q).mean()),
                          orientation=float(((p + q) * .5 * same).sum(1).mean()),
                          budget_mae=float(abs(a['G_budget'] - b['G_budget']).mean())))
    bind(OUT / 'stability.json', dict(report=digest(RUN / 'report.json'),
                                      code=digest(Path(__file__)), pairs=stats, **results))
    print(results)


if __name__ == '__main__':
    main()
