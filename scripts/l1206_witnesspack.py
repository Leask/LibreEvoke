"""Greedy matching of two disjoint reversals to the same two intents."""

from collections import defaultdict
from hashlib import sha256

from l1_encode import check
from l1201_supply import contrasts, unique_cases

SEED = 120601
CHUNK = 256
MINIMUM = 32


def priority(x):
    return sha256(repr((SEED, *x)).encode()).digest()


def endpoints(rows, family):
    q, f = set(), set()
    for a, b, *items in rows:
        q.update((a, b))
        f.update(family[d] for d in items)
    return q, f


def pick(edges, family, banned):
    valid = [(x, y) for x, y in edges if family[x] not in banned and family[y] not in banned]
    for i, (x, y) in enumerate(valid):
        for u, v in valid[i + 1:]:
            if len({family[k] for k in (x, y, u, v)}) == 4:
                return x, y, u, v
    return None


def pack(groups, family, exclude=()):
    used, taken = endpoints(exclude, family)
    result = []
    for a, b in sorted(groups, key=priority):
        if a in used or b in used:
            continue
        pair = pick(groups[a, b], family, taken)
        if pair is None:
            continue
        used.update((a, b))
        taken.update(family[d] for d in pair)
        result.append([a, b, *pair])
    q, f = endpoints(result, family)
    check(len(q) == 2 * len(result) and len(f) == 4 * len(result), 'Overlap')
    return result


def inventory(catalog, grades, earlier):
    family = catalog['family']
    raw = defaultdict(list)
    for a, b, x, y in unique_cases(catalog):
        if contrasts(grades, (a, b, x, y))[0] == 'reverse':
            raw[a, b].append((x, y))
    groups = {}
    for key, v in raw.items():
        edges = sorted(v, key=lambda pair: priority((*key, *pair)))
        if pick(edges, family, set()) is not None:
            groups[key] = edges
    primary = pack(groups, family)
    excluded = pack(groups, family, earlier)
    oldq, oldf = endpoints(earlier, family)
    both = query = product = 0
    for r in primary:
        q, f = endpoints([r], family)
        query += int(bool(q & oldq))
        product += int(bool(f & oldf))
        both += int(bool(q & oldq) and bool(f & oldf))
    q, f = endpoints(excluded, family)
    check(not (q & oldq or f & oldf), 'Prior identities in sensitivity pack')
    info = dict(repeated=len(groups), n=len(primary), clean=len(excluded),
                query=query, family=product, both=both, neither=len(primary) - query - product + both)
    return info, dict(primary=primary, excluded=excluded)
