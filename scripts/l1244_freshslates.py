"""Build complete eligible product slates before observing labels."""

from collections import Counter
from hashlib import sha256

from l1_encode import check

SEED = 124401
PILOT = 32
MIN_ITEMS = 8
MIN_LISTS = 256


def order(*parts):
    return sha256(':'.join(map(str, (SEED, *parts))).encode()).digest()


def roster(by, family, graph, prior, sizes):
    blocked = {q for a, b, _ in graph['rows'] for q in (a, b)}
    reserved = {family[p] for q in blocked for p in by[q] if p in family}
    check(all(family[p] == f and f in reserved for p, f in prior['family'].items()), 'Old family')
    check(all(q in blocked for q, _ in prior['seen']), 'Old query')
    consumed = set()
    rows, rejected = [], Counter()
    for q in sorted(by.keys() - blocked, key=lambda k: order('query', k)):
        goods = [p for p in by[q] if p in family and family[p] not in reserved]
        groups = {family[p] for p in goods}
        if len(groups) < MIN_ITEMS:
            rejected['short'] += 1
        elif len(goods) != len(groups):
            rejected['duplicate'] += 1
        elif not groups.isdisjoint(consumed):
            rejected['overlap'] += 1
        else:
            consumed.update(groups)
            goods.sort(key=lambda p: order('item', q, p))
            rows.append([q, sizes[q], [[p, family[p]] for p in goods]])
    check(len(rows) + len(blocked) + sum(rejected.values()) == len(by), 'Identity accounting')
    return dict(rows=rows, excluded=sorted(blocked), reserved=sorted(reserved), rejected=dict(rejected))


def counts(y):
    tally = Counter(y)
    n = len(y)
    check(n >= 2 and set(tally) <= set('ESCI'), 'Ratings')
    strict = (n * n - sum(v * v for v in tally.values())) // 2
    return strict, min(n // 2, n - max(tally.values()))


def describe(rows, grades):
    metrics = Counter(lists=len(rows))
    for (q, size, goods), y in zip(rows, grades, strict=True):
        check(len(goods) == len(y) <= size, 'Missing rating')
        strict, disjoint = counts(y)
        metrics.update(dict(products=len(y), intact=int(size == len(y)), strict=strict,
                            heterogeneous=int(strict > 0), disjoint=disjoint,
                            four=int(disjoint >= 4), two=int(all(counts(y[i::2])[0] for i in (0, 1)))))
    return dict(metrics)


def passes(row):
    return row['lists'] >= MIN_LISTS and min(row['four'], row['two']) >= MIN_LISTS // 2
