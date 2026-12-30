"""Read-only supplement to reviewed j3002 witnesses, never a new solve.

The caller holds the CPU guard and authenticates the two parent receipts.
No alternative ranking or hypothetical removal is a deployable system.
"""

import numpy as np

from l3_attribution import clustered, interval
from l3_challenges import credit
from l3_frontier import FAMILIES, Topic, same_box


EPS = 1.e-12
COLUMNS = ('opportunity', 'measured', 'topic_gain_mass', 'recovered', 'target_extra',
           'target_harm', 'sibling_gain', 'sibling_harm', 'net', 'strict_cost', 'tie_cost')
CASES = tuple((k, system, family) for k in (10, 100)
              for system in ('judged', 'all') for family in FAMILIES)


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=EPS, equal_nan=False)


def arrivals(old, new, pos, k):
    def eligible(s):
        return (s > 0.) & (s >= np.partition(s, -k)[-k])

    changed = eligible(new) & ~eligible(old)
    changed[pos] = False
    return changed


def displacement(scores, pos, k, entrants):
    """Credit lost to cutoff arrivals. Average both orders of removal.

    Strict and tied are relative to ONE target, not permanent categories.
    Keep the original number of positives, including absent ones.
    """
    weights = 1. / np.log2(np.arange(2., 12.)) if k == 10 else np.ones(100)
    norm = weights[:len(pos)].sum() if k == 10 else len(pos)
    sums = np.r_[0., weights.cumsum()]
    crowd = scores[entrants]
    costs = np.zeros((2, len(pos)))
    for i, p in enumerate(pos):
        v = scores[p]
        if v <= 0.:
            continue
        above, ties = np.count_nonzero(scores > v), np.count_nonzero(scores == v)
        strict, equal = np.count_nonzero(crowd > v), np.count_nonzero(crowd == v)
        if not (strict or equal):
            continue

        def value(a, n):
            return (sums[min(a + n, k)] - sums[min(a, k)]) / (n * norm)

        actual = value(above, ties)
        both = value(above - strict, ties - equal)
        only_strict = value(above - strict, ties)
        only_ties = value(above, ties - equal)
        costs[0, i] = .5 * ((only_strict - actual) + (both - only_ties))
        costs[1, i] = .5 * ((only_ties - actual) + (both - only_strict))
    if np.any(costs < -EPS):
        raise ArithmeticError('Removing competitors decreased credit')
    return costs


def row(topic, record, k, system, family):
    col = 0 if k == 10 else 1
    pos = topic.ids[topic.grades == 3]
    np.testing.assert_array_equal(record['positives'], pos)
    ledger = record[str(k)]['Token']
    gap = np.maximum(np.asarray(ledger['change'], dtype=float), 0.)
    case = ledger['systems'][system]
    w = case['cases'][family]
    active = np.isin(pos, case['active'])
    if (gap.shape != pos.shape or not np.isfinite(gap).all()
            or active.sum() != len(case['active']) or np.any(gap[active] <= EPS)):
        raise ValueError('Target identity')
    out = dict.fromkeys(COLUMNS, 0.)
    out['opportunity'] = float(gap.sum())
    if not active.any() or w['status'] != 'feasible':
        return out
    old = credit(topic.old, pos, k, sparse=True)
    same(old.sum(), record['token'][col])
    weights = np.asarray(w['weights'])
    if family == 'Box':
        same_box(topic.base, weights)
    elif (weights.shape != topic.base.shape or weights.min() < 0.
          or abs(weights.sum() - topic.base.sum()) > 1.e-10 * topic.base.sum()):
        raise ValueError('Outside simplex')
    new = topic.scores(weights)
    if not np.isfinite(new).all() or np.any(new < 0.):
        raise ValueError('Bad replay')
    current = credit(new, pos, k, sparse=True)
    saved = w['rescan'][str(k)]
    same(current, saved['credits'])
    same(current.sum(), w['rescan']['metrics'][col])
    arrived = arrivals(topic.old, new, pos, k)
    np.testing.assert_equal(int(arrived.sum()), saved['new_rivals'])
    np.testing.assert_array_equal([np.count_nonzero(new[arrived] > new[p]) for p in pos], saved['above'])
    delta = current - old
    rise, drop = np.maximum(delta, 0.), np.maximum(-delta, 0.)
    strict, tied = displacement(new, pos, k, arrived)
    recovered = np.minimum(rise, gap)[active].sum()
    out.update(measured=gap[active].sum(), recovered=recovered,
               topic_gain_mass=gap[active].sum() if delta.sum() > EPS else 0.,
               target_extra=rise[active].sum() - recovered, target_harm=drop[active].sum(),
               sibling_gain=rise[~active].sum(), sibling_harm=drop[~active].sum(),
               net=delta.sum(), strict_cost=strict[active].sum(), tie_cost=tied[active].sum())
    same(out['net'], recovered + out['target_extra'] - out['target_harm']
         + out['sibling_gain'] - out['sibling_harm'])
    return {key: float(value) for key, value in out.items()}


def summary(rows, groups, draws):
    panel = np.array([[x[key] for key in COLUMNS] for x in rows])
    samples = clustered(panel, groups, draws)
    valid = samples[:, 0] > 0.
    recovered = COLUMNS.index('recovered')
    result = {key: dict(mean=float(panel[:, i].mean()), ci=interval(samples[:, i]))
              for i, key in enumerate(COLUMNS)}
    result['fraction'] = dict(
        value=float(panel[:, recovered].sum() / panel[:, 0].sum()) if panel[:, 0].sum() else None,
        ci=interval(samples[valid, recovered] / samples[valid, 0]),
        excluded=int((~valid).sum()))
    result['improved_without_recovery'] = sum(x['net'] > EPS and x['recovered'] <= EPS for x in rows)
    result['recovered_without_improvement'] = sum(x['net'] <= EPS and x['recovered'] > EPS for x in rows)
    return result


def replay(prepared, records):
    """Consume j3002.prepare(score_pin) and verified topics.jsonl in order."""
    q, token, post, truth, cosines, slots, _, _, tables, visits, _, groups, draws = prepared
    rows = {key: [] for key in CASES}
    for i, (record, (ids, labels, _)) in enumerate(zip(records, truth, strict=True)):
        if record['topic'] != i or record['group'] != groups[i] or record['visits'] != visits[i]:
            raise ValueError('Topic lineage')
        a, b = q.indptr[i:i + 2]
        topic = Topic(post[q.indices[a:b]], q.data[a:b], token.data[a:a + 64], ids, labels)
        if topic.postings.nnz != visits[i]:
            raise ValueError('Posting work')
        same(record['token'], tables['Token'][i, [0, 1, 3]])
        dense, pos = cosines[i, slots], ids[labels == 3]
        for k, col in ((10, 0), (100, 1)):
            gap = credit(dense, pos, k, sparse=False) - credit(topic.old, pos, k, sparse=True)
            same(gap, record[str(k)]['Token']['change'])
            same(gap.sum(), tables['WeMM'][i, col] - tables['Token'][i, col])
        for key in CASES:
            rows[key].append(row(topic, record, *key))
    return {f'{k}_{s}_{f}': summary(data, groups, draws) for (k, s, f), data in rows.items()}
