"""Exact three-edge feasibility inside one pair, greedy across pairs."""

from collections import defaultdict

from l1_encode import check
from l1201_supply import contrasts, unique_cases
from l1206_witnesspack import endpoints, pick, priority


def triple(edges, family, banned):
    seen = set()
    valid = []
    for x, y in edges:
        pair = frozenset((family[x], family[y]))
        if len(pair) == 2 and not pair & banned and pair not in seen:
            valid.append((x, y))
            seen.add(pair)
    if len(seen) < 3 or len(set().union(*seen)) < 6:
        return None
    for i, (x, y) in enumerate(valid):
        rest = pick(valid[i + 1:], family, {family[x], family[y]})
        if rest is not None:
            return x, y, *rest
    return None


def pack(groups, family, prior=()):
    used, taken = endpoints(prior, family)
    result = []
    for a, b in sorted(groups, key=priority):
        if a in used or b in used:
            continue
        docs = triple(groups[a, b], family, taken)
        if docs:
            used.update((a, b))
            taken.update(family[d] for d in docs)
            result.append([a, b, *docs])
    q, f = endpoints(result, family)
    check(len(q) == 2 * len(result) and len(f) == 6 * len(result), 'Reuse')
    return result


def overlap(rows, family, prior):
    oq, of = endpoints(prior, family)
    query = product = either = 0
    for row in rows:
        q, f = endpoints([row], family)
        query += int(bool(q & oq))
        product += int(bool(f & of))
        either += int(bool(q & oq or f & of))
    return dict(query=query, family=product, either=either, neither=len(rows) - either)


def inventory(catalog, grades, first, second):
    family = catalog['family']
    raw = defaultdict(list)
    for a, b, x, y in unique_cases(catalog):
        if contrasts(grades, (a, b, x, y))[0] == 'reverse':
            raw[a, b].append((x, y))
    groups = {}
    double = 0
    for k, edges in raw.items():
        ordered = sorted(edges, key=lambda item: priority((*k, *item)))
        double += int(pick(ordered, family, set()) is not None)
        if triple(ordered, family, set()):
            groups[k] = ordered
    primary = pack(groups, family)
    prior = [*first, *second]
    excluded = pack(groups, family, prior)
    check(not overlap(excluded, family, prior)['either'], 'Prior reuse')
    info = dict(double=double, triple=len(groups), n=len(primary), clean=len(excluded),
                prefix=overlap(primary, family, first), paired=overlap(primary, family, second),
                union=overlap(primary, family, prior))
    return info, dict(primary=primary, excluded=excluded)
