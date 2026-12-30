"""Development-only catalog that excludes the entire old candidate graph."""

from collections import defaultdict
from hashlib import sha256

from l1_encode import check
from l13_data import group

SEED = 113101
WIDTH = 8
SIZE = 1024


def order(*parts):
    return sha256(repr((SEED, *parts)).encode()).digest()


def shortlist(rows, old_queries, old_products, limit=4096):
    """Input contains only query identity, text, product, version and split."""
    banned = set(old_products)
    skip = set(old_queries)
    by = defaultdict(set)
    names, cache = {}, {}
    for q, text, p, small, split in rows:
        if text not in cache:
            cache[text] = group(text)
        check(names.setdefault(q, cache[text]) == cache[text], 'Ambiguous query key')
        if small or split != 'train' or q in old_queries:
            banned.add(p)
            skip.add(q)
        else:
            by[q].add(p)
    forbidden = {names[q] for q in skip} | {group('')}
    result = []
    used = set()
    for q in sorted(by, key=order):
        if q in skip or names[q] in forbidden or names[q] in used:
            continue
        pool = by[q] - banned
        if len(pool) >= WIDTH:
            result.append([q, sorted(pool, key=lambda p: order(q, p))[:24]])
            used.add(names[q])
        if len(result) == limit:
            break
    return result, banned, names, forbidden


def allocate(rows, families, blocked, size=SIZE):
    banned = {families[p] for p in blocked}
    used = set(banned)
    banks = [[], []]
    skipped = 0
    for q, pool in rows:
        take = {}
        for p in pool:
            g = families[p]
            if g not in used:
                take.setdefault(g, p)
            if len(take) == WIDTH:
                break
        if len(take) < WIDTH:
            skipped += 1
            continue
        banks[int(len(banks[0]) > len(banks[1]))].append([q, list(take.values())])
        used.update(take)
        if len(banks[1]) == size:
            break
    return banks, skipped


def audit(rows, banks, names, skip, forbidden, families, blocked):
    catalog = dict(rows)
    qs, ps = [], []
    for bank in banks:
        for q, items in bank:
            check(len(items) == WIDTH and set(items) <= set(catalog[q]), 'Invalid source')
            qs.append(q)
            ps.extend(items)
    for seq, exclude in [(qs, skip), ([names[q] for q in qs], forbidden), (ps, blocked),
                         ([families[p] for p in ps], {families[p] for p in blocked})]:
        check(len(seq) == len(set(seq)) and set(seq).isdisjoint(exclude), 'Overlap')
    return dict(queries=len(qs), products=len(ps), sizes=list(map(len, banks)))
