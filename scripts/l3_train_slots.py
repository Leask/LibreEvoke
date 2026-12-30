"""L3.17. Sharp count-only witnesses, not reconstructions of FIT scores."""

from collections import Counter
from hashlib import sha256
import json
from math import fsum
from statistics import mean

from l3_graded import D
from l3_supply import require
from l3_train_conditional import PINS, TASK, load
from l3_train_pairs import SEEDS


N = 256
IDEAL = fsum(g * d for g, d in zip((3, 3, 2, 2, 0), D))
ARMS = ('both', 'blind', 'noise')
# For each endpoint: an adjacent 2/3 correction and an adjacent 0/useful one.
CASES = {'low': ('32023', '33202', 3), 'high': ('23032', '03232', 0)}


def wins(grade):
    """Document identities are their initial list offsets, not their grades."""
    return [[(i, j) for i, x in enumerate(grade) for j, y in enumerate(grade)
             if (x, y) in allowed]
            for allowed in ({(3, 2)}, {(2, 0), (3, 0)})]


def panel(frozen, width):
    # Reserve disjoint lists for every type of swap. The rest can
    # realize any pair of counts independently by inserting the zero.
    rows = [s for f, c, _ in CASES.values() for s in (f, c) for _ in range(width)]
    left = [int(frozen[k]['rate'] * 4 * N) for k in ('fine', 'coarse')]
    for s in rows:
        for k, pairs in enumerate(wins(list(map(int, s)))):
            left[k] -= sum(i < j for i, j in pairs)
    require(all(0 <= n <= (N - len(rows)) * 4 for n in left), 'Witness capacity')
    while len(rows) < N:
        a, b = (min(x, 4) for x in left)
        s = ('2233', '2323', '2332', '3232', '3322')[a]
        rows.append(s[:b] + '0' + s[b:])
        left[0] -= a
        left[1] -= b
    return rows


def endpoint(rows, frozen, record, side):
    fine, coarse, j = CASES[side]
    goals = [record[k]['gain'] for k in ('fine', 'coarse')]
    due = dict(zip((fine, coarse), goals, strict=True))
    counts = [Counter(), Counter()]
    actual = []
    for s in rows:
        grade = list(map(int, s))
        require(sorted(s) == list('02233'), 'Witness labels')
        # pos maps identity to final offset. No other document crosses.
        pos = list(range(5))
        if due.get(s, 0) > 0:
            pos[j], pos[j + 1] = pos[j + 1], pos[j]
            due[s] -= 1
        for table, pairs in zip(counts, wins(grade), strict=True):
            for x, y in pairs:
                table[x < y, pos[x] < pos[y]] += 1
        actual.append(fsum(g * (D[pos[i]] - D[i]) for i, g in enumerate(grade)))
    require(not any(due.values()) and len(rows) == N, 'Missing witness')
    for k, t in zip(('fine', 'coarse'), counts, strict=True):
        require(sum(t.values()) == N * 4 and
                t[True, True] + t[True, False] == frozen[k]['rate'] * N * 4 and
                t[True, True] + t[False, True] == record[k]['rate'] * N * 4 and
                t[False, True] == record[k]['gain'] and
                t[True, False] == record[k]['harm'] == 0, 'Pair totals')
    bound = (goals[0] + (2 if j else 3) * goals[1]) * (D[j] - D[j + 1])
    require(abs(fsum(actual) - bound) < 1.e-12, 'Discount envelope')
    return bound / (N * IDEAL)


def witness():
    fit, _ = load()
    base = fit['baseline']
    require(fit['scope'] == 'T2 TRAIN fit only', 'Unexpected scope')
    records = [fit['fits'][f'{s}-1-{a}'] for s in SEEDS for a in ARMS]
    width = max(r[k]['gain'] for r in records for k in ('fine', 'coarse'))
    require(int(width) == width, 'Need fractional construction')
    rows = panel(base, int(width))
    groups = []
    for seed in SEEDS:
        arms = {}
        for a in ARMS:
            r = fit['fits'][f'{seed}-1-{a}']
            require(r['protect'] and r['arm'] == a and r['seed'] == seed, 'Identity')
            arms[a] = [endpoint(rows, base, r, side) for side in ('low', 'high')]
        for a, b in (('both', 'blind'), ('noise', 'blind'), ('both', 'noise')):
            arms[f'{a}-{b}'] = [arms[a][0] - arms[b][1], arms[a][1] - arms[b][0]]
        groups.append(arms)
    pooled = {k: [mean(a[k][i] for a in groups) for i in range(2)] for k in groups[0]}
    return dict(scope='Five ranked FIT documents, counts alone; not corpus estimates or CIs',
                inputs=PINS, fit=TASK, ideal=IDEAL, frozen_histogram=dict(Counter(rows)),
                frozen_sha=sha256(''.join(rows).encode()).hexdigest(),
                seeds=list(SEEDS), per_seed=groups, mean=pooled)


if __name__ == '__main__':
    print(json.dumps(witness(), allow_nan=False, sort_keys=True))
