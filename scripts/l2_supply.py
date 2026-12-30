"""Deterministic grade-blind identity selection for L2.37."""

from collections import defaultdict
from hashlib import sha256

from l1_encode import check

SEED = 23701


def order(*items):
    return sha256(repr((SEED, *items)).encode()).digest()


def eligible(records, group, old_queries, old_products):
    """Remove whole normalized query aliases, including their products."""
    keys = defaultdict(set)
    touched = defaultdict(set)
    banned = set(old_queries)
    cache = {}
    for loc, split, small, q, text, p in records:
        if text not in cache:
            cache[text] = group(text or '')
        keys[q].add(cache[text])
        touched[q].add(p)
        if loc != 'us' or split != 'train' or small != 0 or not text:
            banned.add(q)
    check(banned <= keys.keys(), 'Missing historical query')
    banned.update(q for q, names in keys.items() if len(names) != 1)
    signatures = {s for q in banned for s in keys[q]} | {group('')}
    banned.update(q for q, names in keys.items() if names & signatures)
    forbidden = set(old_products)
    for q in banned:
        forbidden.update(touched[q])
    keep = {q: next(iter(names)) for q, names in keys.items() if q not in banned}
    check(set(keep.values()).isdisjoint(signatures), 'Alias')
    return keep, touched, forbidden, dict(
        queries=len(keys), blocked_queries=len(banned), blocked_products=len(forbidden),
        candidate_queries=len(keep), candidate_keys=len(set(keep.values())))


def families(records, forbidden, clusters, words, count, components):
    ids, titles, colors, foreign = [], [], [], set()
    for loc, p, t, color in records:
        ids.append((loc, p))
        titles.append((t or '')[:500])
        colors.append(color)
        if loc != 'us':
            foreign.add(p)
    check(len(set(ids)) == len(ids) == count, 'Record count')
    family = clusters(titles, colors)
    check(len(set(family)) == components, 'Component count')
    excluded = forbidden | foreign
    blocked = {f for (_, p), t, f in zip(ids, titles, family, strict=True)
               if p in excluded or not words(t)}
    retained = {p: f for (loc, p), f in zip(ids, family, strict=True)
                if loc == 'us' and f not in blocked}
    check(excluded.isdisjoint(retained), 'Forbidden product')
    return retained, dict(
        records=count, components=components, blocked_families=len(blocked),
        usable_products=len(retained), usable_families=len(set(retained.values())))


def audit(rows, keys, touched, family):
    queries, signatures, products, groups = set(), set(), set(), set()
    for q, key, n, items in rows:
        check(q not in queries and key not in signatures and key == keys[q], 'Query')
        check(n == len(touched[q]) and 8 <= len(items) <= min(32, n), 'Width')
        queries.add(q)
        signatures.add(key)
        for p, f in items:
            check(p in touched[q] and family[p] == f, 'Membership')
            check(p not in products and f not in groups, 'Reuse')
            groups.add(f)
            products.add(p)
    return len(products)


def pack(keys, touched, family):
    rows, used, taken = [], set(), set()
    duplicate = short = depleted = 0
    for q in sorted(keys, key=order):
        key = keys[q]
        if key in taken:
            duplicate += 1
            continue
        items = {}
        for p in sorted(touched[q], key=lambda p: order(q, p)):
            if p in family:
                items.setdefault(family[p], p)
        if len(items) < 8:
            short += 1
            continue
        selected = [[p, f] for f, p in items.items() if f not in used][:32]
        if len(selected) < 8:
            depleted += 1
            continue
        rows.append([q, key, len(touched[q]), selected])
        taken.add(key)
        used.update(f for _, f in selected)
    check(len(keys) == len(rows) + duplicate + short + depleted, 'Attrition')
    return rows, dict(
        short=short, duplicate=duplicate, depleted=depleted, lists=len(rows),
        pairs=audit(rows, keys, touched, family),
        intact=sum(len(items) == n for _, _, n, items in rows),
        eligible_for_grades=len(rows) >= 4096)
