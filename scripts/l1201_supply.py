"""Use only observed grades for complete pairs of two-query preferences."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations

from l1_encode import check
from l13_data import GAINS

SEED = 120101
MINIMUM = 32
CAP = 256


def unique_cases(data):
    family = data['family']
    for a, b, common in data['rows']:
        for x, y in combinations(common, 2):
            if family[x] != family[y]:
                yield a, b, x, y


def keys(rows):
    return {(q, d) for a, b, x, y in rows for q in (a, b) for d in (x, y)}


def contrasts(labels, row):
    a, b, x, y = row
    values = tuple(labels[q, d] for q in (a, b) for d in (x, y))
    u, v, s, t = [GAINS[x] for x in values]
    sign = (u - v) * (s - t)
    if sign < 0.:
        return 'reverse', values.count('E') == 2, sorted(values) == ['E', 'E', 'I', 'I']
    if sign > 0.:
        return 'same', False, False
    return ('both_tie' if u == v and s == t else 'one_tie'), False, False


def double_witness(edges):
    # For any first edge, subtract its incident union by inclusion/exclusion.
    pairs = set(tuple(sorted(x)) for x in edges)
    degree = Counter(v for e in pairs for v in e)
    return any(degree[i] + degree[j] - 1 < len(pairs) for i, j in pairs)


def priority(row):
    return sha256(repr((SEED, *row)).encode()).digest()


def pack(rows, family):
    used, taken, accepted = set(), set(), []
    for a, b, x, y in sorted(rows, key=priority):
        if a in used or b in used or family[x] in taken or family[y] in taken:
            continue
        check(a != b and family[x] != family[y], 'Invalid unit')
        used.update([a, b])
        taken.update([family[x], family[y]])
        accepted.append([a, b, x, y])
    check(len(used) == len(taken) == 2 * len(accepted), 'Repeated identity')
    return accepted


def statistics(rows, labels, family):
    counts = dict.fromkeys(('reverse', 'same', 'one_tie', 'both_tie', 'exact', 'extreme'), 0)
    positive, exact = [], []
    by = defaultdict(list)
    for r in rows:
        kind, strong, extreme = contrasts(labels, r)
        counts[kind] += 1
        if kind == 'reverse':
            a, b, x, y = r
            by[a, b].append((family[x], family[y]))
            positive.append(r)
            if strong:
                exact.append(r)
                counts['exact'] += 1
            counts['extreme'] += int(extreme)
    selected = pack(positive, family)
    strict = pack(exact, family)
    info = dict(**counts, pairs=len(by), repeated=sum(map(double_witness, by.values())),
                packed=len(selected), packed_exact=len(strict))
    return info, dict(selected=selected, exact=strict)
