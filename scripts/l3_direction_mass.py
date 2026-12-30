"""TRAIN-only directional contrast mass. No student scores or fold assignment."""

from collections import Counter, defaultdict
from itertools import combinations
import math

from l3_supply import require


def weights(grades):
    """Query mass, cross pairs, cross fraction, and tied-score L1(F-S)."""
    counts = Counter(grades)
    require({0, 2, 3} <= counts.keys() <= {0, 1, 2, 3}, 'Expected a triple')
    cross = counts[2] * counts[3]
    fraction = cross / math.comb(counts[2] + counts[3], 2)
    return 1, cross, fraction, fraction / (1 + counts[0])


def check(grades, row):
    """Enumerate actual pairs, including equal-grade useful pairs."""
    total = different = 0
    for a, b in combinations(grades, 2):
        if min(a, b) >= 2:
            total += 1
            different += a != b
    require((1, different, different / total) == row[:3], 'Pair accounting')
    require(math.isclose(row[3], different / (total * (1 + grades.count(0))),
                         rel_tol=1e-14), 'Tied mass')


def balance(groups, giant):
    """RMS alignment of fixed directions with independent fair group flips."""
    masses = {k: math.fsum(v) for k, v in groups.items()}
    total = math.fsum(masses.values())
    squares = math.fsum(v * v for v in masses.values())
    outside = [v for k, v in masses.items() if k != giant]
    naive = math.fsum(v * v for values in groups.values() for v in values)

    def rms(values):
        return math.sqrt(math.fsum(v * v for v in values)) / math.fsum(values)

    return dict(total=total, giant=masses[giant] / total, giant_variance=masses[giant]**2 / squares,
                rms=rms(masses.values()), outside_rms=rms(outside) if outside else None,
                naive_rms=math.sqrt(naive) / total)


def describe(items):
    """Items are (final root, grades) in original TRAIN question order."""
    columns = {k: defaultdict(list) for k in ('query', 'cross', 'fraction', 'tied')}
    sizes, bins = Counter(), defaultdict(list)
    ones = 0
    for root, grades in items:
        values = weights(grades)
        check(grades, values)
        sizes[root] += 1
        ones += grades.count(1)
        for column, v in zip(columns.values(), values, strict=True):
            column[root].append(v)
        zeros = grades.count(0)
        bins[min(zeros.bit_length(), 4)].append(values[-1])
    require(sizes, 'Missing cohort')
    giant = min(sizes, key=lambda i: (-sizes[i], i))
    first, second = (sorted(sizes.values(), reverse=True) + [0])[:2]
    summary = dict(groups=len(sizes), largest=first, second=second,
                   singles=sum(v == 1 for v in sizes.values()), squares=sum(v * v for v in sizes.values()))
    n = sum(sizes.values())
    result = {name: balance(col, giant) for name, col in columns.items()}
    for name in ('fraction', 'tied'):
        data = sorted(v for values in columns[name].values() for v in values)
        result[name].update(mean=math.fsum(data) / n,
                            quantiles=[data[(n * p - 1) // 10] for p in (1, 5, 9)])
    fraction = result['fraction']['mean']
    tied = result['tied']['mean']
    buckets = {name: dict(count=len(bins[k]), total=math.fsum(bins[k]))
               for k, name in enumerate(('1', '2-3', '4-7', '8+'), 1)}
    return dict(n=n, groups=summary, grade_one=ones, mass=result, zeros=buckets,
                pair_dilution=1 - fraction, competition=fraction - tied, retained=tied / fraction,
                measure_scores=tied / fraction < .5, avoid_single_sham=result['tied']['rms'] > .05)


def census():
    """Caller verifies producer chain, acquires the supply lock and limits CPU."""
    import hashlib

    from l3_isolation import load_roots, order_sha
    from l3_supply import norm
    from l3_supply_run import ROOT
    from l3_t2_text import COLLECTION, identifier, population, source
    from l3_visibility_pilot import receipt
    from l3_visibility_run import PREVIOUS

    folder = ROOT / 'results/f3001'
    result = receipt(folder, '2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62')
    older = ROOT / 'results/i3002'
    graph = receipt(older, PREVIOUS)
    rows, _ = source()
    n = len(rows)
    m = graph['corpus']['count']
    require((n, m) == (258042, 2303643) and order_sha(rows) == result['order']['queries'], 'Order')
    require(result['order'] == graph['order'] and result['input_sha256']['collection.tsv'] == COLLECTION,
            'Source')
    old = load_roots(older / 'roots.bin', graph['files']['roots'], n + m)
    roots = load_roots(folder / 'roots.bin', result['roots'], n + m)
    require(all(roots[i] == roots[j] for i, j in enumerate(old)), 'Lost bridge')
    indices = {q: i for i, (q, row) in enumerate(rows.items()) if {0, 2, 3} <= set(row.values())}
    triples = {q: rows[q] for q in indices}
    require(len(indices) == 56791 and sum(0 in r.values() and bool(set(r.values()) & {2, 3})
                                          for r in rows.values()) == 140058, 'Eligibility')
    for k in (32, 256, 4096):
        for q in list(indices)[:k]:
            values = list(rows[q].values())
            check(values, weights(values))
    owners = {}
    for q, i in indices.items():
        for pid in rows[q]:
            require(owners.setdefault(pid, old[i]) == old[i], 'Shared PID')
    docs = {}
    # Recreate text identities only for the judged triple pool. The scan
    # still authenticates every corpus byte, ID order and document count.
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.resolve() == path, 'Collection path')
    data, order = hashlib.sha256(), hashlib.sha256()
    count = 0
    with path.open('rb') as f:
        header = f.readline()
        require(header.rstrip(b'\r\n') == b'pid\ttext', 'Header')
        data.update(header)
        for i, line in enumerate(f, n):
            data.update(line)
            count += 1
            key, sep, raw = line.partition(b'\t')
            order.update(key + b'\0')
            require(key.isdigit() and sep, 'Document line')
            pid = key.decode('ascii')
            if pid in owners:
                require(pid not in docs and old[i] == owners[pid], 'Judgment root')
                text = raw.decode('utf8').strip()
                docs[pid] = (identifier(norm(text)), identifier(norm(text[:768])))
    require(count == m and data.hexdigest() == COLLECTION
            and order.hexdigest() == result['order']['documents'], 'Collection identity')
    require(len(docs) == len(owners) and all(all(v) for v in docs.values()), 'Text coverage')
    _, _, bad, _ = population(triples, docs)
    other = {q for q, row in triples.items() if any(
        row[a] != row[b] and any(x == y for x, y in zip(docs[a], docs[b], strict=True))
        for a, b in combinations(row, 2)
    )}
    require(len(bad) == 2 and bad == other, 'Alias exclusions')
    prior = Counter(old[i] for q, i in indices.items() if q not in bad)
    first, second = sorted(prior.values(), reverse=True)[:2]
    require(dict(groups=len(prior), largest=first, second=second, singles=list(prior.values()).count(1),
                 squares=sum(v**2 for v in prior.values())) == graph['states']['prefix']['stages']['clean_triple'],
            'Historical distribution')

    def cohort(exclude):
        return describe((roots[i], list(rows[q].values())) for q, i in indices.items() if q not in exclude)

    return dict(all_triple=cohort(set()), clean=cohort(bad), unique_documents=len(docs))
