"""TRAIN-only directed order audit. The launcher verifies the code chain and holds supply.lock."""

from collections import Counter
import hashlib
from itertools import combinations
from math import isclose

from l3_isolation import load_roots, order_sha
from l3_order_capacity import VIEWS, analyze
from l3_supply import norm, require
from l3_supply_run import ROOT
from l3_t2_graph_run import guard
from l3_t2_text import COLLECTION, LENGTH, identifier, source
from l3_visibility_pilot import receipt
from l3_visibility_run import PREVIOUS


PIN = '2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62'


def validate_sample(rows, roots):
    """Reference: enumerate pairs without any bipolar filtering."""
    for view, rules in VIEWS.items():
        seen = Counter()
        n = 0
        for row in rows:
            comparisons = []
            for a, b in combinations(row, 2):
                if row[b] > row[a]:
                    a, b = b, a
                if (row[a], row[b]) in rules:
                    comparisons.append((a, b))
            if comparisons:
                n += 1
                for pair in comparisons:
                    seen[pair] += 1. / len(comparisons)
        out = analyze(rows, roots, view)
        require(out['questions'] == n and isclose(sum(seen.values()), n, abs_tol=1.e-9), 'Question weights')
        lower = sum(min(w, seen[b, a]) for (a, b), w in seen.items())
        require(isclose(lower, out['direct']['mass'], abs_tol=1.e-10), 'Reversal weight')


def census():
    folder = ROOT / 'results/f3001'
    producer = receipt(folder, PIN)
    graph = receipt(ROOT / 'results/i3002', PREVIOUS)
    rows, sources = source()
    n, m = len(rows), graph['corpus']['count']
    require((n, m) == (258042, 2303643) and graph['order'] == producer['order']
            and order_sha(rows) == producer['order']['queries'], 'Source order')
    expected = {k: v['sha256'] for k, v in sources['origins'].items()}
    require(producer['input_sha256'] == {**expected, 'collection.tsv': COLLECTION}, 'Sources')
    roots = load_roots(folder / 'roots.bin', producer['roots'], n + m)
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.stat().st_size == LENGTH, 'Length')
    positions = {}
    for i, row in enumerate(rows.values()):
        for p in row:
            require(positions.setdefault(p, roots[i]) == roots[i], 'Query bridge')
    require(len(positions) == 1554600 and sum(map(len, rows.values())) == 1613421, 'Judgments')
    guard()
    identity = {}
    data, order = hashlib.sha256(), hashlib.sha256()
    count = 0
    require(path.resolve() == path, 'Source path')
    with path.open('rb') as f:
        header = f.readline()
        require(header.rstrip(b'\r\n') == b'pid\ttext', 'Header')
        data.update(header)
        for j, line in enumerate(f, n):
            data.update(line)
            key, sep, raw = line.partition(b'\t')
            require(key.isdigit() and sep, 'Document')
            order.update(key + b'\0')
            count += 1
            pid = key.decode('ascii')
            if pid in positions:
                require(pid not in identity and positions[pid] == roots[j], 'Document bridge')
                text = raw.decode('utf8').strip()
                full = identifier(norm(text))
                short = identifier(norm(text[:768])) if len(text) > 768 else full
                require(full and short, 'Empty text')
                identity[pid] = (full, short)
            if count % 100000 == 0:
                guard()
    require(len(identity) == len(positions) and count == m and data.hexdigest() == COLLECTION
            and order.hexdigest() == producer['order']['documents'], 'Documents')
    require(sum({2, 3} <= set(row.values()) for row in rows.values()) == 71781, 'Raw fine')
    cohort, groups = [], []
    for i, row in enumerate(rows.values()):
        if not any(row[a] != row[b] and (identity[a][0] == identity[b][0] or identity[a][1] == identity[b][1])
                   for a, b in combinations(row, 2)):
            cohort.append(row)
            groups.append(roots[i])
    del identity, positions, rows
    require(len(cohort) == n - 6 and sum({0, 2, 3} <= set(row.values()) for row in cohort) == 56789, 'Aliases')
    for k in (32, 256, 4096):
        validate_sample(cohort[:k], groups[:k])
    results = {}
    for name in VIEWS:
        guard()
        details = analyze(cohort, groups, name)
        counts = [Counter(row.values()) for row in cohort]
        pairs = [sum(b[h] * b[l] for h, l in VIEWS[name]) for b in counts]
        require(details['pairs'] == sum(pairs) and details['questions'] == sum(v > 0 for v in pairs), 'Coverage')
        del counts
        results[name] = details
    require(results['coarse']['questions'] == 140052 and 71775 <= results['fine']['questions'] <= 71779, 'Population')
    for view, total, topics in [('coarse', 105, 193), ('fine', 35, 69)]:
        previous = results[view]['direct']
        require((previous['pairs'], previous['questions']) == (total, topics), 'x3001')
    require(results['joint']['pairs'] == results['coarse']['pairs'] + results['fine']['pairs'], 'Combined')
    require(results['joint']['questions'] == 140052 + results['fine']['questions'] - 56789, 'Union')
    return dict(eligible_input=len(cohort), roots=producer['roots']['sha256'], inputs=producer['input_sha256'],
                order=producer['order'], results=results)
