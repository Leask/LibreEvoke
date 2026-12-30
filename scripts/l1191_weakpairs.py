"""Measure ordinal contrast supply without inventing negative labels."""

import numpy as np

from l1_encode import check
from l183_conditional import rectangles

FIELDS = ('total', 'both_tied', 'one', 'opposed', 'same', 'no_products', 'no_dyad',
          'no_keys', 'no_queries', 'no_family', 'groups', 'packed', 'packed_groups')


def catalog(keys, family, component, train, grade):
    used = np.flatnonzero(train & (grade >= 0))
    used = used[np.argsort(keys[used, 0], kind='stable')]
    parts = np.split(used, np.flatnonzero(np.diff(keys[used, 0])) + 1)
    pairs = [ix[np.stack(np.triu_indices(len(ix), 1), axis=1)] for ix in parts if len(ix) > 1]
    left, right = np.concatenate(pairs).T
    valid = family[keys[left, 1]] != family[keys[right, 1]]
    rows = rectangles(keys, family, component, train, left[valid], right[valid])
    check(train[rows].all() and (grade[rows] >= 0).all(), 'Unjudged or held corner')
    return rows


def classify(rows, grade):
    y = grade[rows].astype(int)
    check((y >= 0).all(), 'Missing grade')
    gaps = np.sign(y[:, ::2] - y[:, 1::2])
    product = gaps.prod(1)
    strict = (gaps != 0).sum(1)
    weak = rows[strict == 1].copy()
    switch = gaps[strict == 1, 0] == 0
    weak[switch] = weak[switch][:, [2, 3, 0, 1]]
    reverse = grade[weak[:, 0]] < grade[weak[:, 1]]
    weak[reverse] = weak[reverse][:, [1, 0, 3, 2]]
    a, b, c, d = grade[weak].T
    check(((a > b) & (c == d)).all(), 'Weak orientation')
    return weak, dict(total=len(rows), both_tied=int((strict == 0).sum()), one=len(weak),
                      opposed=int((product < 0).sum()), same=int((product > 0).sum()))


def pack(queries, families, group, order_keys):
    unique, g, counts = np.unique(group, return_inverse=True, return_counts=True)
    order = np.lexsort((*order_keys[:, ::-1].T, g, counts[g]))
    seen_q, seen_d, seen_g, keep = set(), set(), set(), []
    for first in (True, False):
        for i in order:
            if first and g[i] in seen_g:
                continue
            if not seen_q.isdisjoint(queries[i]) or not seen_d.isdisjoint(families[i]):
                continue
            keep.append(i)
            seen_q.update(queries[i])
            seen_d.update(families[i])
            seen_g.add(g[i])
    check(2 * len(keep) == len(seen_q) == len(seen_d), 'Reuse')
    check(len(seen_g) <= len(unique), 'Links')
    return np.array(keep, dtype=int)


def measure(keys, family, links, weak, dual):
    q, d = keys.T
    query, product = q[weak[:, ::2]], d[weak[:, :2]]
    check(np.array_equal(product, d[weak[:, 2:]]), 'Changed pair')
    check((links[weak] == links[weak[:, :1]]).all(), 'Crossing')
    old_q, old_d = q[dual[:, ::2]], d[dual[:, :2]]
    old = np.zeros(len(keys), bool)
    old[dual] = True
    fresh = ~old[weak].any(1)
    fam = family[product]
    group = links[weak[:, 0]]
    sel = pack(query[fresh], fam[fresh], group[fresh], np.sort(weak[fresh], axis=1))

    def unseen(x, ref):
        return int((~np.isin(x, ref).any(1)).sum())

    def pairs(x, ref):
        known = set(map(tuple, np.sort(ref, axis=1)))
        return sum(tuple(v) not in known for v in np.sort(x, axis=1))

    stats = dict(no_products=pairs(product, old_d), no_dyad=pairs(query, old_q),
                 no_keys=int(fresh.sum()), no_queries=unseen(query, old_q),
                 no_family=unseen(fam, family[old_d]), groups=len(np.unique(group[fresh])),
                 packed=len(sel), packed_groups=len(np.unique(group[fresh][sel])))
    return stats, weak[fresh][sel]


def supply(keys, family, db, grade, take):
    rect = catalog(keys, family, db['group'], ~take, grade)
    weak, result = classify(rect, grade)
    dual = db['dual']
    dual = dual[~take[dual[:, 0]]]
    check(not take[dual].any(), 'Held dual')
    links = db['links'][db['group']]
    stats, packed = measure(keys, family, links, weak, dual)
    check(not take[packed].any() and not np.isin(packed, dual).any(), 'Reused corner')
    result.update(stats)
    result['passed'] = result['packed'] >= 20 and result['packed_groups'] >= 10
    return result, packed
