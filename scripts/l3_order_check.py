"""Discrete in-sample consistency of TRAIN preferences, not a retriever."""

from array import array
from collections import Counter, defaultdict, deque
from fractions import Fraction
import hashlib
from itertools import product
from math import isclose, lcm

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from l3_supply import require


def minimum(weights):
    """Least violated weight, using integers and a common denominator per component."""
    ids = sorted({pid for edge in weights for pid in edge})
    n = len(ids)
    require(1 < n <= 10 and all(a != b and v > 0 for (a, b), v in weights.items()), 'Component')
    scale = lcm(*(v.denominator for v in weights.values()))
    costs = [[int(weights.get((a, b), 0) * scale) for b in ids] for a in ids]
    dp = [0]
    for mask in range(1, 1 << n):
        items = [k for k in range(n) if mask & (1 << k)]
        # Placing i last violates exactly its outgoing edges to the other members.
        dp.append(min(dp[mask ^ (1 << i)] + sum(costs[i][j] for j in items) for i in items))
    return Fraction(dp[-1], scale)


def components(n, left, right):
    """SCC on an expanded graph. Independently peel its quotient as a multigraph."""
    a, b = np.asarray(left), np.asarray(right)
    g = csr_matrix((np.ones(len(a), dtype='i1'), (a, b)), shape=(n, n))
    size, label = connected_components(g, directed=True, connection='strong')
    keep = label[a] != label[b]
    src, dst = label[a[keep]], label[b[keep]]
    degree = np.bincount(dst, minlength=size).tolist()
    pending = deque(i for i, d in enumerate(degree) if d == 0)
    idx = src.argsort()
    offsets = np.r_[0, np.bincount(src, minlength=size).cumsum()].tolist()
    targets = dst[idx].tolist()
    visited = 0
    while pending:
        u = pending.popleft()
        visited += 1
        for i in range(offsets[u], offsets[u + 1]):
            v = targets[i]
            degree[v] -= 1
            if not degree[v]:
                pending.append(v)
    require(visited == size and not any(degree), 'Cyclic quotient')
    return label


def stars(row, name):
    low, mid, high = ([p for p, v in row if v == g] for g in (0, 2, 3))
    if name == 'coarse':
        return [(high + mid, low)]
    if name == 'fine':
        return [(high, mid)]
    require(name == 'joint', 'View')
    return [(high, mid + low), (mid, low)]


def discrete(rows, groups, docs, name):
    require(len(rows) == len(groups), 'Groups')
    left, right = array('i'), array('i')
    n = docs
    for row in rows:
        for wins, losses in stars(row, name):
            if wins and losses:
                left.extend(wins)
                right.extend([n] * len(wins))
                left.extend([n] * len(losses))
                right.extend(losses)
                n += 1
    labels = components(n, left, right)[:docs].tolist()
    weights, questions, related = defaultdict(Counter), set(), set()
    total = pairs = participants = 0
    for i, row in enumerate(rows):
        items = stars(row, name)
        count = sum(len(w) * len(l) for w, l in items)
        if not count:
            continue
        total += 1
        pairs += count
        for wins, losses in items:
            for a, b in product(wins, losses):
                if labels[a] == labels[b]:
                    weights[labels[a]][a, b] += Fraction(1, count)
                    participants += 1
                    questions.add(i)
                    related.add(groups[i])
    direct = loss = mass = Fraction(0)
    cycle_edges = two = 0
    sizes = Counter()
    for edges in weights.values():
        sizes[len({p for edge in edges for p in edge})] += 1
        cycle_edges += len(edges)
        mass += sum(edges.values())
        two += sum(a < b and (b, a) in edges for a, b in edges)
        lower = sum(min(v, edges[b, a]) for (a, b), v in edges.items() if a < b)
        best = minimum(edges)
        require(lower <= best <= sum(edges.values()) / 2, 'Weight bound')
        loss += best
        direct += lower
    require(total > 0, 'No human preferences')
    return dict(questions=total, pairs=pairs, histogram=dict(sorted(sizes.items())), opposed=two,
                arcs=cycle_edges, occurrences=participants, covered=len(questions), groups=len(related),
                weight=float(mass), lower=float(direct), minimum=str(loss), fraction=float(loss / total),
                extra=float(loss - direct))


def check(out, prior):
    for field in ('questions', 'pairs'):
        require(out[field] == prior[field], 'Totals')
    c = prior['full']
    fields = dict(arcs='arcs', occurrences='pairs', covered='questions', groups='groups')
    require(all(out[k] == c[v] for k, v in fields.items()), 'Cycles')
    require(max(out['histogram'], default=0) == c['max_component'] and out['opposed'] == prior['direct']['pairs'],
            'Internal graph')
    require(isclose(out['lower'] * 2, prior['direct']['mass'], rel_tol=1.e-10)
            and isclose(out['weight'], c['weight'], rel_tol=1.e-10), 'Weights')
    require(float(Fraction(out['minimum'])) <= c['certificate']['dual'] + 1.e-8, 'Hinge bound')


def replay(pin):
    from l3_isolation import load_roots, order_sha
    from l3_supply import norm
    from l3_supply_run import ROOT
    from l3_t2_graph_run import guard
    from l3_t2_text import COLLECTION, LENGTH, source
    from l3_visibility_pilot import receipt

    parent = receipt(ROOT / 'results/flow3001', pin)
    ref = receipt(ROOT / 'results/f3001', parent['parent'])
    table, origin = source()
    n, m = 258042, 2303643
    require(len(table) == n and order_sha(table) == ref['order']['queries'], 'TRAIN')
    require({**{k: v['sha256'] for k, v in origin['origins'].items()}, 'collection.tsv': COLLECTION}
            == parent['inputs'] == ref['input_sha256'], 'Sources')
    roots = load_roots(ROOT / 'results/f3001/roots.bin', ref['roots'], n + m)
    data, ids = hashlib.sha256(), hashlib.sha256()
    used = {p for row in table.values() for p in row}
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.resolve() == path and path.stat().st_size == LENGTH, 'Collection')
    identity, count = {}, 0
    with path.open('rb') as f:
        data.update(f.readline())
        for j, line in enumerate(f, n):
            data.update(line)
            p, text = line.decode().strip('\r\n').split('\t')
            ids.update(p.encode() + b'\0')
            count += 1
            if p in used:
                raw = text.strip()
                require(p not in identity and raw, 'Judged document')
                full = hashlib.blake2s(norm(raw).encode()).digest()
                cut = hashlib.blake2s(norm(raw[:768]).encode()).digest() if len(raw) > 768 else full
                identity[p] = (j, full, cut)
            if not count % 100000:
                guard()
    require(count == m and data.hexdigest() == COLLECTION and ids.hexdigest() == ref['order']['documents']
            and len(identity) == len(used) == 1554600, 'Coverage')
    del used
    rows, groups = [], []
    for i, row in enumerate(table.values()):
        seen = ({}, {})
        clean = True
        prepared = []
        for p, g in row.items():
            j, full, cut = identity[p]
            require(roots[j] == roots[i], 'Membership')
            for key, known in zip((full, cut), seen, strict=True):
                if known.setdefault(key, g) != g:
                    clean = False
            prepared.append((j - n, g))
        if clean:
            rows.append(prepared)
            groups.append(roots[i])
    del identity, table
    require(len(rows) == parent['eligible_input'] == 258036, 'Alias exclusions')
    result = {}
    for name in ('fine', 'coarse', 'joint'):
        guard()
        out = discrete(rows, groups, m, name)
        check(out, parent['results'][name])
        result[name] = out
    return result
