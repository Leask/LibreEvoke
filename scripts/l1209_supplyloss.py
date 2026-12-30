"""Upper bounds for repeated strict supervision, no score access."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations

from l1_encode import check
from l1201_supply import contrasts
from l1206_witnesspack import endpoints


def maximum(pairs):
    """Exact cardinality only. Branch on a least-degree endpoint."""
    neighbors = defaultdict(set)
    for i, j in pairs:
        check(i != j, 'Loop')
        neighbors[i].add(j)
        neighbors[j].add(i)

    @lru_cache(None)
    def solve(nodes):
        if not nodes:
            return 0
        best = min(nodes, key=lambda i: (len(neighbors[i] & nodes), i))
        rest = nodes - {best}
        choices = neighbors[best] & rest
        if not choices:
            return solve(rest)
        take = 1 + max(solve(rest - {j}) for j in choices)
        if len(choices) == 1:
            return take
        return max(take, solve(rest))

    result = 0
    todo = set(neighbors)
    while todo:
        frontier = {min(todo)}
        group = set()
        while frontier:
            group.update(frontier)
            frontier = set().union(*(neighbors[i] for i in frontier)) - group
        result += solve(frozenset(group))
        todo -= group
    return result


def reversals(edges):
    """Largest number of reversals in a three-edge strict matching."""
    order = sorted(edges, key=edges.get, reverse=True)
    best = -1
    for i, left in enumerate(order):
        for j in range(i + 1, len(order)):
            right = order[j]
            if not left.isdisjoint(right):
                continue
            used = left | right
            for k in range(j + 1, len(order)):
                last = order[k]
                if used.isdisjoint(last):
                    best = max(best, edges[left] + edges[right] + edges[last])
                    if best == 3:
                        return 3
                    break
    return best


def census(catalog, grades, prior, units):
    family = catalog['family']
    oq, of = endpoints(prior, family)
    rows = {}
    for a, b, docs in catalog['rows']:
        width = len({family[d] for d in docs})
        edges = {}
        for x, y in combinations(docs, 2):
            pair = frozenset((family[x], family[y]))
            if len(pair) == 1:
                continue
            label = contrasts(grades, (a, b, x, y))[0]
            if label in ('reverse', 'same'):
                edges[pair] = max(edges.get(pair, 0), int(label == 'reverse'))
        one = int(any(edges.values()))
        depth = reversals(edges) if one and width >= 6 else -1
        fresh = int(a not in oq and b not in oq)
        left = {p: v for p, v in edges.items() if p.isdisjoint(of)}
        fresh_docs = int(depth == 3 and reversals(left) == 3)
        rows[a, b] = (len(docs), width, one, depth, fresh, fresh_docs)
    check(len(rows) == len(catalog['rows']), 'Duplicate query pair')
    groups = {k: v for k, v in rows.items() if v[3] == 3}
    choices = list(rows.values())
    ix = [(a, b) for a, b, *_ in units if (a, b) in rows]
    info = dict(total=len(rows), six=sum(t[0] >= 6 for t in choices),
                width=sum(t[1] >= 6 for t in choices),
                one=sum(t[2] for t in choices),
                available=sum(t[1] >= 6 and t[2] for t in choices),
                depth=[sum(t[3] >= i for t in choices) for i in (1, 2, 3)],
                ceiling=maximum(groups), fresh=sum(t[4] for t in groups.values()),
                fresh_docs=sum(t[5] for t in groups.values()),
                fresh_both=sum(t[4] * t[5] for t in groups.values()),
                units=len(ix), narrow=sum(rows[k][1] < 6 for k in ix))
    return info, [[*k, *v] for k, v in rows.items()]
