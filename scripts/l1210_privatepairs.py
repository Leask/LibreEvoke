"""Reserve joint targets; sources are strictly rated for one intent."""

from itertools import combinations

from l1_encode import check
from l1206_witnesspack import endpoints, pick, priority

CHUNK = 32


def private(targets, by, family, reserved):
    result = {}
    for a, b, _, _ in targets:
        for q, other in ((a, b), (b, a)):
            blocked = reserved | {family[p] for p in by[other] if p in family}
            check(q not in result, 'Repeated question')
            result[q] = sorted(p for p in by[q] if p in family and family[p] not in blocked)
    return result


def edges(q, products, family, grades):
    strict = [(u, v) for u, v in combinations(products, 2)
              if family[u] != family[v] and grades[q, u] != grades[q, v]]
    return sorted(strict, key=lambda p: priority((q, *p)))


def pack(targets, pool, family, grades):
    counts = dict(n=len(targets), width=0, strict=0, packed=0)
    used, result = set(), []
    for a, b, x, y in targets:
        sides = [{family[i] for i in pool[q]} for q in (a, b)]
        check(sides[0].isdisjoint(sides[1]), 'Shared source family')
        if min(map(len, sides)) < 4:
            continue
        counts['width'] += 1
        choices = [edges(q, pool[q], family, grades) for q in (a, b)]
        if not all(pick(v, family, set()) for v in choices):
            continue
        counts['strict'] += 1
        first, second = [pick(v, family, used) for v in choices]
        if first and second:
            row = [a, b, x, y, *first, *second]
            used.update(family[d] for d in row[2:])
            result.append(row)
    q, f = endpoints(result, family)
    check(len(q) == 2 * len(result) and len(f) == 10 * len(result), 'Identity reuse')
    counts['packed'] = len(result)
    return counts, result
