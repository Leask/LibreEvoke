"""Keep opportunity mass, signed change and topic-level feasibility separate."""

import numpy as np

from l3_frontier import FAMILIES

CATEGORIES = ('no_rival', 'single', 'within', 'between', 'other_conflict', 'unresolved',
              'gain', 'flat', 'harm')
SUPPORT = ('neither', 'semantic', 'lexical', 'both')


def cause(system, family, pos, baseline, index):
    if pos not in system['active']:
        return 'no_rival'
    group = system['cases'][family]
    own = system['children'][str(pos)][family]
    if group['status'] == 'feasible':
        if own['status'] in ('joint', 'single', 'blocked_unknown'):
            raise ArithmeticError('Inconsistent subset')
        diff = group['rescan']['metrics'][index] - baseline
        return 'gain' if diff > 1.e-12 else 'harm' if diff < -1.e-12 else 'flat'
    if own['status'] == 'single':
        return 'single'
    if own['status'] == 'joint':
        return 'within'
    if group['status'] in ('joint', 'single', 'blocked_unknown') and own['status'] == 'feasible':
        if all(s[family]['status'] == 'feasible' for s in system['children'].values()):
            return 'between'
        return 'other_conflict'
    return 'unresolved'


def interval(values):
    if not len(values):
        return None
    return np.quantile(values, [.025, .975]).tolist()


def clustered(matrix, group, draws):
    """Topics are the observational units; shares are ratios of pooled sums."""
    if (matrix.ndim != 2 or matrix.shape[0] != len(group) or len(group) == 0
            or draws.ndim != 2 or draws.dtype.kind not in 'iu' or not draws.size
            or set(group) != set(range(draws.shape[1])) or draws.min() < 0
            or draws.max() >= draws.shape[1] or not np.isfinite(matrix).all()):
        raise ValueError('Bad paired sample')
    sizes = np.bincount(group)[draws].sum(1)
    pooled = np.stack([np.bincount(group, weights=x)[draws].sum(1) for x in matrix.T], axis=1)
    return pooled / sizes[:, None]


def shares(rows, group, draws, names):
    a = np.array(rows)
    if not np.isfinite(a).all() or np.any(a < 0.):
        raise ValueError('Non-finite or negative attribution')
    mass = a.sum()
    sample = clustered(a, group, draws)
    valid = sample.sum(1) > 0.
    frac = sample[valid] / sample[valid].sum(1, keepdims=True)
    categories = {}
    for j, name in enumerate(names):
        categories[name] = dict(topics=int((a[:, j] > 0.).sum()), mean=float(a[:, j].mean()),
                                share=float(a[:, j].sum() / mass) if mass else None,
                                ci=interval(frac[:, j]))
    contrasts = {f'{names[i]}_minus_{names[j]}': interval(frac[:, i] - frac[:, j])
                 for i in range(len(names)) for j in range(i + 1, len(names))}
    return dict(categories=categories, draws=int(valid.sum()), excluded=int((~valid).sum()),
                share_difference_ci=contrasts)


def report(rows, group, draws, k, student):
    """Each point of lost credit belongs to exactly one bin per partition."""
    item = [row[str(k)][student] for row in rows]
    changes = [np.asarray(z['change']) for z in item]
    net = np.array([x.sum() for x in changes])
    opportunity = np.array([np.maximum(x, 0.).sum() for x in changes])
    damage = np.array([np.minimum(x, 0.).sum() for x in changes])
    totals = np.column_stack((opportunity, damage, net))
    np.testing.assert_allclose(opportunity + damage, net, atol=1.e-12, rtol=0.)
    paired = clustered(totals, group, draws)
    columns = ('opportunity', 'damage', 'net')
    result = {name: dict(mean=float(totals[:, i].mean()), ci=interval(paired[:, i]))
              for i, name in enumerate(columns)}
    result['ties'] = int(sum(np.count_nonzero(np.abs(x) <= 1.e-12) for x in changes))
    result['unchanged_topics'] = int((abs(net) <= 1.e-12).sum())
    result['pairs'] = {name: sum(len(z[name]) for z in item) for name in ('judged', 'unjudged')}

    def partition(labels, names):
        tab = []
        for choices, x in zip(labels, changes, strict=True):
            if len(choices) != len(x) or not set(choices) <= set(names):
                raise ValueError('Bad attribution')
            tab.append([sum(max(0., gap) for label, gap in zip(choices, x, strict=True) if label == name)
                        for name in names])
        np.testing.assert_allclose(np.sum(tab, axis=1), opportunity, rtol=0., atol=1.e-12)
        return shares(tab, group, draws, names)

    result['support'] = partition([[SUPPORT[i] for i in row['support']] for row in rows], SUPPORT)
    for attr in ('clipped', 'repeated'):
        result[attr] = partition([['yes' if flag else 'no' for flag in row[attr]] for row in rows],
                                 ('no', 'yes'))
    if student != 'Token':
        return result
    i = 0 if k == 10 else 1
    for system in ('judged', 'all'):
        for family in FAMILIES:
            labels, rescans = [], []
            for row, z in zip(rows, item, strict=True):
                cell = z['systems'][system]
                case = cell['cases'][family]
                labels.append([cause(cell, family, p, row['token'][i], i) for p in row['positives']])
                if cell['active'] and case['status'] == 'feasible':
                    scans = case['rescan']
                    rescans.append([*(np.asarray(scans['metrics']) - row['token']),
                                    scans[str(k)]['new_rivals'], sum(scans[str(k)]['above'])])
            summary = partition(labels, CATEGORIES)
            summary['feasible_topics'] = len(rescans)
            if rescans:
                keys = ('ndcg', 'recall', 'strict', 'arrivals', 'new_rival_pairs')
                summary['conditional_mean'] = dict(zip(keys, np.mean(rescans, axis=0).tolist(), strict=True))
            result[system + '_' + family] = summary
    return result
