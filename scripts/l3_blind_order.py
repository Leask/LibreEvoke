"""TRAIN-only exposure to fixed administrative order. No model or text features."""

from collections import Counter
from itertools import permutations
from math import fsum
from typing import NamedTuple

from l3_supply import require


PIN = '2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62'
CODE = 'f5b7fe5d423eea90f3d3d688f6f8e7b09f56c05c4f0ba8e2e78da3f58132ad8a'
RULES = ('judgment', 'numeric', 'collection')
PREFIX = (32, 256, 4096)


class Counts(NamedTuple):
    first: int
    pairs: int
    same: int
    disjoint: int


def tally(high, low):
    h, l = len(high), len(low)
    require(h and l and len(set(high + low)) == h + l, 'Distinct ranks required')
    cols = [0] * l
    total = row_sq = 0
    for a in high:
        row = 0
        for j, b in enumerate(low):
            sign = 1 if a < b else -1
            row += sign
            cols[j] += sign
        total += row
        row_sq += row * row

    # Remove repeated endpoints, adding back the doubly removed diagonal.
    prod = total * total - row_sq - sum(v * v for v in cols) + h * l
    size = h * (h - 1) * l * (l - 1)
    require(abs(prod) <= size and (prod + size) % 2 == 0, 'Bad product')
    return Counts((h * l + total) // 2, h * l, (size + prod) // 2, size)


def brute(high, low):
    first = sum(a < b for a in high for b in low)
    same = size = 0
    for a, c in permutations(high, 2):
        for b, d in permutations(low, 2):
            size += 1
            same += (a < b) == (c < d)
    return Counts(first, len(high) * len(low), same, size)


def summarize(items, double):
    roots = Counter(root for root, _ in items)
    require(len(roots) > 1, 'Cannot exclude the largest root')
    largest = min(roots, key=lambda r: (-roots[r], r))

    def stats(group):
        rows = [counts for root, counts in items if root != group]
        n = len(rows)
        out = {'questions': n, 'pairs': sum(c[0].pairs for c in rows),
               'disjoint': sum(c[0].disjoint for c in rows)}
        for j, name in enumerate(RULES):
            cell = {'first': fsum(c[j].first / c[j].pairs for c in rows) / n}
            if double:
                cell['same'] = fsum(c[j].same / c[j].disjoint for c in rows) / n
            out[name] = cell
        return out

    return {'components': len(roots), 'excluded': roots[largest],
            'all': stats(None), 'without_largest': stats(largest)}


def measure(rows, roots, positions, coarse, guard):
    single, double = [], []
    checks = {}
    for i, row in enumerate(rows.values()):
        if not i % 16384:
            guard()
        high = [p for p, g in row.items() if g >= (2 if coarse else 3)]
        low = [p for p, g in row.items() if g == (0 if coarse else 2)]
        if not high or not low:
            continue
        twice = min(len(high), len(low)) >= 2
        check = len(single) < PREFIX[-1] or (twice and len(double) < PREFIX[-1])
        order = {p: k for k, p in enumerate(row)}
        cells = []
        for rank in (order.__getitem__, int, positions.__getitem__):
            a, b = list(map(rank, high)), list(map(rank, low))
            counts = tally(a, b)
            if check:
                require(counts == brute(a, b), 'Direct enumeration mismatch')
            cells.append(counts)
        for name, bucket in [('single', single), ('double', double)]:
            if name == 'double' and not twice:
                continue
            bucket.append((roots[i], cells))
            if len(bucket) in PREFIX:
                checks[name + str(len(bucket))] = {
                    'pairs': sum(c[0].pairs for _, c in bucket),
                    'disjoint': sum(c[0].disjoint for _, c in bucket)}
    require(len(checks) == 2 * len(PREFIX), 'Incomplete prefixes')
    return {'single': summarize(single, False), 'double': summarize(double, True),
            'exact_checks': checks}


def audit():
    from l3_isolation import load_roots, order_sha
    from l3_isolation_verify import corpus_ids
    from l3_supply_run import ROOT, encode, sha
    from l3_t2_graph_run import guard
    from l3_t2_text import COLLECTION, LENGTH, source
    from l3_visibility_pilot import package, receipt
    from l3_visibility_run import PREVIOUS

    guard()
    folder = ROOT / 'results/f3001'
    producer = receipt(folder, PIN)
    graph = receipt(ROOT / 'results/i3002', PREVIOUS)
    code = package(ROOT / 'code/f3001')
    require(producer['code'] == code and sha(encode(code)) == producer['package'] == CODE, 'Package')
    rows, sources = source()
    n, m = len(rows), graph['corpus']['count']
    require((n, m) == (258042, 2303643) and graph['order'] == producer['order']
            and order_sha(rows) == producer['order']['queries'], 'Source order')
    expected = {k: v['sha256'] for k, v in sources['origins'].items()}
    require(producer['input_sha256'] == graph['input_sha256']
            == {**expected, 'collection.tsv': COLLECTION}, 'Sources')
    roots = load_roots(folder / 'roots.bin', producer['roots'], n + m)
    require(len(set(roots[:n])) == 206299, 'Components')
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.resolve() == path and path.stat().st_size == LENGTH, 'Collection')
    pids = corpus_ids(path, graph)
    require(len(set(map(int, pids))) == m, 'Numeric ID alias')
    increasing = all(int(a) < int(b) for a, b in zip(pids, pids[1:]))
    positions = {p: i for i, p in enumerate(pids)}
    seen, grades = set(), Counter()
    for i, row in enumerate(rows.values()):
        if not i % 16384:
            guard()
        require(all(roots[n + positions[p]] == roots[i] for p in row), 'Endpoint bridge')
        seen.update(row)
        grades.update(row.values())
    require(len(seen) == 1554600 and grades == {0: 699080, 1: 169679, 2: 415994, 3: 328668},
            'Judged population')
    out = {'strictly_increasing': increasing, 'topics': n, 'corpus': m, 'judgments': sum(grades.values())}
    for name, questions, pairs in [('fine', 71781, 432425), ('coarse', 140058, 1606580)]:
        out[name] = measure(rows, roots, positions, name == 'coarse', guard)
        values = out[name]['single']['all']
        require((values['questions'], values['pairs']) == (questions, pairs), 'Coverage')
    guard()
    return out
