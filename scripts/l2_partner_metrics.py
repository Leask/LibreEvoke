"""L2.52: stratified paired inference on out-of-fold score matrices."""

import numpy as np

from l1_encode import check

DRAWS = 4096
SEED = 25201
DOMAINS = ('fever', 'nq', 'hotpotqa')


def strata(roles):
    n = roles['paired']
    domains = np.array(roles['sources'])
    comp = np.array(roles['groups'])
    check(n % 2 == 0 and len(comp) == len(domains)
          and np.array_equal(comp[:n:2], comp[1:n:2])
          and np.array_equal(domains[:n:2], domains[1:n:2])
          and len(np.unique(comp)) == len(comp) - n // 2, 'Pair identities')
    check(set(domains[:n]) == set(DOMAINS[:2]) and set(domains[n:]) == set(DOMAINS), 'Source mismatch')
    return {'pairs': [np.flatnonzero(domains[:n:2] == d) for d in DOMAINS[:2]],
            'ordinary': [n + np.flatnonzero(domains[n:] == d) for d in DOMAINS]}


def summary(x, dist):
    return dict(mean=float(x), ci=np.percentile(dist, [2.5, 97.5]).tolist())


def compare(roles, scores):
    domains = strata(roles)
    keys = ['Hybrid', 'Semantic', 'Independent', 'Sham']
    models = ['Paired', *keys]
    data = np.stack([scores[name] for name in models], axis=1)
    check(data.shape == (len(roles['groups']), len(models), 2) and np.isfinite(data).all(), 'Score count')
    n = roles['paired']
    pairs = data[:n].reshape(n // 2, 2, len(models), 2)
    buckets = dict(pairs=pairs.mean(1), ordinary=data, weaker=pairs.min(1))
    report, tables = {}, {}
    for label, values in buckets.items():
        # A single resampling distribution per population; never draw views independently.
        rng = np.random.default_rng(SEED)
        groups = domains['pairs' if label == 'weaker' else label]
        macro = np.mean([values[g].mean(0) for g in groups], axis=0)
        tables[label] = {name: v.tolist() for name, v in zip(models, macro, strict=True)}
        boot = np.zeros((DRAWS, len(models), 2))
        for g in groups:
            for start in range(0, DRAWS, 128):
                idx = rng.integers(len(g), size=(128, len(g)))
                boot[start:start + 128] += values[g][idx].mean(1) / len(groups)
        report[label] = {}
        for i, key in enumerate(keys, start=1):
            delta = macro[0] - macro[i]
            dist = boot[:, 0] - boot[:, i]
            entry = {k: summary(delta[j], dist[:, j]) for j, k in enumerate(['ndcg', 'recall'])}
            for name, g in zip(DOMAINS[:len(groups)], groups, strict=True):
                x = values[g, 0, 0] - values[g, i, 0]
                entry[name] = dict(mean=float(x.mean()), improved=int((x > 1.e-8).sum()),
                                   worse=int((x < -1.e-8).sum()), units=len(g))
            report[label][key] = entry
    return tables, report


def decide(report, work):
    pairs = report['pairs']

    def gain(k, minimum):
        x = pairs[k]['ndcg']
        return x['mean'] >= minimum and x['ci'][0] > 0.

    transfer = all(gain(k, .002) for k in ('Independent', 'Sham'))
    source = all(pairs['Independent'][k]['mean'] >= 0 for k in DOMAINS[:2])
    frozen = all(gain(k, .005) for k in ('Hybrid', 'Semantic'))
    recall = all(pairs[k]['recall']['ci'][0] >= -.002 for k in ('Hybrid', 'Semantic'))
    ordinary = all(report['ordinary']['Hybrid'][k]['ci'][0] >= -.002 for k in ('ndcg', 'recall'))
    cost = all(a <= b for a, b in zip(work['Paired'], work['Hybrid'], strict=True))
    return dict(transfer=transfer, source=source, frozen=frozen, recall=recall, ordinary=ordinary,
                cost=cost, replicate=source and transfer and frozen and recall and ordinary and cost)
