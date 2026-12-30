"""Paired source-stratified analysis of fixed impact learners."""

import numpy as np

from l1_encode import check
from l2_disjoint import ORDER
from l2_impact import ARMS
from l2_partner_metrics import DRAWS, summary
from l2_view_anchor import DOMAINS

NAMES = ('Hybrid', 'Semantic', 'Lexical', *ARMS)


def compare(roles, scores, solved):
    sources = np.asarray(roles['sources'])
    n = len(sources)
    groups = [np.flatnonzero(sources == name) for name in DOMAINS]
    check(len(set(roles['groups'])) == n and set(sources) == set(DOMAINS), 'Identities')
    values = np.stack([scores[k] for k in NAMES], axis=1)
    check(values.shape == (n, len(NAMES), 2) and np.isfinite(values).all(), 'Scores')
    source = np.array([values[ids].mean(0) for ids in groups])
    avg = source.mean(0)
    table = {k: dict(zip(NAMES, v.tolist(), strict=True))
             for k, v in zip((*DOMAINS, 'macro'), [*source, avg], strict=True)}
    boot = np.zeros((DRAWS, len(NAMES), 2))
    rng = np.random.default_rng(ORDER)
    for ids in groups:
        for i in range(0, DRAWS, 128):
            block = rng.choice(ids, size=(128, len(ids)))
            boot[i:i + 128] += values[block].mean(1) / len(groups)
    diag = {}
    for key, ids in [('solved', solved), ('conflict', ~solved)]:
        diag[key] = dict(n=int(ids.sum()))
        for arm in ARMS:
            change = (scores[arm] - scores['Hybrid'])[ids]
            x = change[:, 0]
            diag[key][arm] = dict(net=change.sum(0).tolist(), improved=int((x > 1.e-8).sum()),
                                  worse=int((x < -1.e-8).sum()), gain=float(x[x > 0.].sum()),
                                  loss=float(-x[x < 0.].sum()))
    delta = {}
    repair = NAMES.index('Repair')
    for i, k in enumerate(NAMES):
        if k == 'Repair':
            continue
        point = avg[repair] - avg[i]
        draws = boot[:, repair] - boot[:, i]
        delta[k] = {m: summary(point[j], draws[:, j]) for j, m in enumerate(('ndcg', 'recall'))}
    return table, delta, diag


def decide(table, delta, cost):
    def above(k, level):
        v = delta[k]['ndcg']
        return v['mean'] >= level and v['ci'][0] > 0.

    control = all(above(k, .002) for k in ('Compete', 'Sham'))
    frozen = all(above(k, .005) for k in ('Hybrid', 'Semantic'))
    recall = all(delta[k]['recall']['ci'][0] >= -.002 for k in ('Hybrid', 'Semantic'))
    retain = all(table[k]['Repair'][0] - table[k]['Hybrid'][0] >= -.005 for k in DOMAINS)
    work = cost['Hybrid'] == cost['Repair']
    return dict(control=control, frozen=frozen, recall=recall, retain=retain, work=work,
                replicate=control and frozen and recall and retain and work)
