"""Paired overlap audit of the reviewed j3002 ledger, not a training gate."""

import numpy as np

from l3_attribution import shares

# All categories within a partition have the same positive-credit denominator.
OVERLAP = ('miss_blocked', 'miss_other', 'hit_blocked', 'hit_other')
ROUTE = ('miss', 'hit_blocked', 'box_only', 'box_union', 'joint_open', 'shared_conflict',
         'sibling_or_unclear', 'no_judged_rival', 'unresolved')
PRESSURE = ('unpaired', 'already_blocked', 'no_extension', 'added_block',
            'stays_open', 'unresolved')
BLOCKED = ('single', 'joint', 'blocked_unknown')


def state(case):
    status = case['status']
    if status in BLOCKED:
        return 'blocked'
    if status not in ('feasible', 'unresolved'):
        raise ValueError('Unexpected nonempty case')
    return status


def personal(cell, pos, family):
    return state(cell['children'][str(pos)][family])


def comparable(weaker, stronger):
    """Feasibility of the stronger system implies feasibility of the weaker."""
    if weaker == 'blocked' and stronger == 'feasible':
        raise ArithmeticError('Contradictory nested certificates')


def classify(pos, support, systems):
    """Return labels, not votes: each target contributes its credit once."""
    human, stress = systems['judged'], systems['all']
    miss = support == 0
    if pos not in human['active']:
        return (('miss_other', 'miss', 'unpaired') if miss else
                ('hit_other', 'no_judged_rival', 'unpaired'))

    own = personal(human, pos, 'Simplex')
    box = personal(human, pos, 'Box')
    union = state(human['cases']['Simplex'])
    tight = state(human['cases']['Box'])
    added = personal(stress, pos, 'Simplex')
    for weak, strong in ((own, box), (own, union), (box, tight), (union, tight), (own, added)):
        comparable(weak, strong)
    extension = any(p == pos for p, _ in stress['pairs'][len(human['pairs']):])
    if not extension and added != own:
        raise ArithmeticError('Changed target without new rivals')
    if own == 'blocked':
        pressure = 'already_blocked'
    elif own == 'feasible' and not extension:
        pressure = 'no_extension'
    elif own == 'feasible' and added != 'unresolved':
        pressure = 'added_block' if added == 'blocked' else 'stays_open'
    else:
        pressure = 'unresolved'

    overlap = ('miss_' if miss else 'hit_') + ('blocked' if own == 'blocked' else 'other')
    if miss:
        route = 'miss'
    elif own == 'blocked':
        route = 'hit_blocked'
    elif union == 'blocked':
        viable = all(state(x['Simplex']) == 'feasible' for x in human['children'].values())
        route = 'shared_conflict' if viable else 'sibling_or_unclear'
    elif union == 'feasible' and box == 'blocked':
        route = 'box_only'
    elif union == 'feasible' and box == 'feasible' and tight == 'blocked':
        route = 'box_union'
    elif tight == 'feasible' and union == 'feasible':
        route = 'joint_open'
    else:
        route = 'unresolved'
    return overlap, route, pressure


def validate(cell, challenges, protected):
    ids = sorted({p for p, _ in challenges})
    if (cell['pairs'] != protected + challenges or cell['active'] != ids
            or set(cell['children']) != set(map(str, ids))):
        raise ValueError('Misaligned rival or positive')


def panel(record, k):
    ids, codes = record['positives'], record['support']
    ledger = record[str(k)]['Token']
    delta, systems = ledger['change'], ledger['systems']
    if (not ids or len(set(ids)) != len(ids) or not set(codes) <= {0, 1, 2, 3}
            or not np.isfinite(delta).all()):
        raise ValueError('Unusable credit or support')
    human, other = ledger['judged'], ledger['unjudged']
    protected = systems['protect']['pairs']
    validate(systems['judged'], human, protected)
    validate(systems['all'], human + other, protected)
    active = set(systems['all']['active'])
    if not active <= set(ids):
        raise ValueError('Unexpected target')

    views = [dict.fromkeys(names, 0.) for names in (OVERLAP, ROUTE, PRESSURE)]
    for pos, code, value in zip(ids, codes, delta, strict=True):
        if pos in active and value <= 1.e-12:
            raise ValueError('No opportunity for active target')
        if value > 0.:
            for view, name in zip(views, classify(pos, code, systems), strict=True):
                view[name] += value
    mass = np.maximum(delta, 0.).sum()
    totals = [sum(v.values()) for v in views]
    np.testing.assert_allclose(totals, mass, rtol=0., atol=1.e-12)
    return views


def paired(records, groups, draws, k):
    """Use the same group resamples; never difference interval endpoints."""
    if k not in (10, 100):
        raise ValueError('Unknown cutoff')
    matrices = [[], [], []]
    for i, (record, group) in enumerate(zip(records, groups, strict=True)):
        if record['topic'] != i or record['group'] != group:
            raise ValueError('Topic or group order')
        for rows, view in zip(matrices, panel(record, k), strict=True):
            rows.append(list(view.values()))
    result = {}
    for key, rows, names in zip(('overlap', 'route', 'pressure'), matrices,
                                (OVERLAP, ROUTE, PRESSURE), strict=True):
        result[key] = shares(rows, groups, draws, names)
    return result
