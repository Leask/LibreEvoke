"""How much graded direction cannot be absorbed by a document-only offset?"""

from collections import Counter, defaultdict
from itertools import product
from math import fsum
import os

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from l3_supply import require


VIEWS = {'coarse': ((2, 0), (3, 0)), 'fine': ((3, 2),),
         'joint': ((2, 0), (3, 0), (3, 2))}


def partitions(edges):
    """Check SCCs by SciPy and an independent iterative two-pass DFS."""
    nodes = sorted({v for pair in edges for v in pair})
    if not nodes:
        return {}
    index = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    left, right = zip(*[(index[a], index[b]) for a, b in edges])
    graph = coo_matrix((np.ones(len(edges)), (left, right)), shape=(n, n))
    count, labels = connected_components(graph, directed=True, connection='strong')
    adj, back = [[] for _ in nodes], [[] for _ in nodes]
    for i, j in zip(left, right, strict=True):
        adj[i].append(j)
        back[j].append(i)
    seen, finish = set(), []
    for start in range(n):
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(adj[start]))]
        while stack:
            i, it = stack[-1]
            j = next(it, None)
            if j is None:
                finish.append(i)
                stack.pop()
            elif j not in seen:
                seen.add(j)
                stack.append((j, iter(adj[j])))
    groups = 0
    for start in reversed(finish):
        if start not in seen:
            continue
        groups += 1
        pending = [start]
        seen.remove(start)
        while pending:
            i = pending.pop()
            require(labels[i] == labels[start], 'Component mismatch')
            for j in back[i]:
                if j in seen:
                    seen.remove(j)
                    pending.append(j)
    require(not seen and groups == count, 'Components')
    return dict(zip(nodes, labels.tolist(), strict=True))


def _thread_options():
    # HiGHS shares a scheduler across solvers. Only pin its dedicated single-core worker.
    if hasattr(os, 'sched_getaffinity') and len(os.sched_getaffinity(0)) == 1:
        return {'threads': 1}
    return {}


def solve(capacity):
    """Max circulation on SCC-internal arcs; dual uses unrestricted document offsets."""
    require(all(a != b and 0 < weight < float('inf') for (a, b), weight in capacity.items()), 'Arc')
    if not capacity:
        return {}, dict(balance=0., bounds=0., primal=0., dual=0.)
    edges = sorted(capacity)
    index = {v: i for i, v in enumerate(sorted({v for edge in edges for v in edge}))}
    left = np.array([index[a] for a, _ in edges])
    right = np.array([index[b] for _, b in edges])
    cap = np.array([capacity[e] for e in edges], dtype=float)
    cols = np.arange(len(edges))
    matrix = coo_matrix((np.repeat([1., -1.], len(edges)), (np.r_[left, right], np.r_[cols, cols])),
                        shape=(len(index), len(edges))).tocsr()
    result = linprog(-np.ones(len(edges)), A_eq=matrix, b_eq=np.zeros(len(index)),
                     bounds=np.column_stack((np.zeros(len(edges)), cap)), method='highs-ds',
                     options={**_thread_options(), 'time_limit': 40., 'primal_feasibility_tolerance': 1.e-10,
                              'dual_feasibility_tolerance': 1.e-10})
    require(result.success, 'No optimum: ' + result.message)
    x = result.x
    bound = float(max(0., -x.min(), (x - cap).max()))
    flow = np.clip(x, 0., cap)
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for (a, b), f in zip(edges, flow, strict=True):
        outgoing[a].append(f)
        incoming[b].append(f)
    residual = max(abs(fsum(outgoing[i]) - fsum(incoming[i])) for i in index)
    y = -result.eqlin.marginals
    primal = fsum(flow)
    upper = fsum(cap * np.maximum(0., 1. - (y[left] - y[right])))
    require(np.isfinite([flow.sum(), upper, primal, bound, residual]).all()
            and max(bound, residual) <= 1.e-8 and abs(upper - primal) <= 1.e-7 * max(1., primal),
            'Primal/dual mismatch')
    return dict(zip(edges, flow.tolist(), strict=True)), dict(
        balance=residual, bounds=bound, primal=primal, dual=upper)


def profile(links, topics):
    """One unit per topic before removing any arcs; never renormalize on a subset."""
    components = partitions(links)
    cyclic = {e: rows for e, rows in links.items() if components[e[0]] == components[e[1]]}
    capacities = {e: fsum(1. / count for _, count in rows) for e, rows in cyclic.items()}
    flow, certificate = solve(capacities)
    members = {i for rows in cyclic.values() for i, _ in rows}
    by_root = Counter()
    for edge, rows in cyclic.items():
        root = topics[rows[0][0]]
        require(all(topics[i] == root for i, _ in rows), 'Split edge')
        by_root[root] += flow[edge]
    mass = certificate['primal']
    size, peak = len(by_root), max(by_root.values(), default=0.)
    weight = fsum(capacities.values())
    require(-1.e-8 <= mass <= weight + 1.e-8 and weight <= len(members) + 1.e-8, 'Coverage')
    ratio = mass / max(1, len(topics))
    dominant = max(by_root, key=by_root.get, default=None)
    outer = [e for e, pairs in cyclic.items() if topics[pairs[0][0]] != dominant]
    outside = dict(arcs=len(outer), pairs=sum(len(cyclic[e]) for e in outer),
                   questions=sum(topics[i] != dominant for i in members),
                   groups=max(0, size - 1), weight=fsum(capacities[e] for e in outer),
                   total=sum(root != dominant for root in topics.values()))
    return dict(outside=outside, arcs=len(cyclic), pairs=sum(map(len, cyclic.values())),
                questions=len(members), groups=size, weight=weight,
                max_component=max(Counter(components[u] for u in {a for a, _ in cyclic}).values(), default=0),
                certificate=certificate, ratio=ratio, largest_mass=peak, outside_mass=mass - peak,
                primary_candidate=bool(size >= 256 and ratio >= .01 and peak <= mass * .25))


def analyze(rows, roots, view):
    """Only documents eligible to win AND lose can lie on a directed cycle."""
    require(len(rows) == len(roots), 'Rows')
    rules = VIEWS[view]
    winners, losers = {x for x, _ in rules}, {y for _, y in rules}
    seen = {}
    for row in rows:
        for pid, grade in row.items():
            require(grade in (0, 1, 2, 3), 'Grade')
            if grade in winners or grade in losers:
                seen[pid] = seen.get(pid, 0) | (1 if grade in winners else 0) | (2 if grade in losers else 0)
    both = {pid for pid in seen if seen[pid] == 3}
    del seen
    links, topics, owner = defaultdict(list), {}, {}
    total = 0
    for i, row in enumerate(rows):
        levels = [[], [], [], []]
        for pid, grade in row.items():
            levels[grade].append(pid)
        count = sum(len(levels[h]) * len(levels[l]) for h, l in rules)
        if not count:
            continue
        total += count
        topics[i] = roots[i]
        for h, l in rules:
            for a, b in product(levels[h], levels[l]):
                if a in both and b in both:
                    require(owner.setdefault(a, roots[i]) == owner.setdefault(b, roots[i]) == roots[i],
                            'Split document')
                    links[a, b].append((i, count))
    opposed = {e for e in links if e[::-1] in links}
    direct = {e: fsum(1. / n for _, n in links[e]) for e in opposed}
    lower = fsum(min(v, direct[e[::-1]]) for e, v in direct.items())
    participants = {i for e in opposed for i, _ in links[e]}
    full = profile(links, topics)
    longer = profile({e: pairs for e, pairs in links.items() if e not in opposed}, topics)
    require(lower + longer['certificate']['primal'] <= full['certificate']['primal'] + 1.e-7,
            'Disjoint lower bound')
    return dict(questions=len(topics), groups=len(set(topics.values())), pairs=total,
                direct=dict(pairs=len(opposed) // 2, questions=len(participants),
                            groups=len({roots[i] for i in participants}), mass=lower),
                full=full, longer=longer)
