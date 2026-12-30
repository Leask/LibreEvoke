"""Label-blind pools for Spanish and Japanese TRAIN supervision."""

from collections import defaultdict
from itertools import combinations
from math import comb

from l1_encode import check
from l13_data import group
from l113_split import words
from l122_catalog import clusters

LOCALES = ('es', 'jp')
PILOT = 256
MINIMUM = 64


def queries(records):
    banned, blocked, names, locales = set(), set(), {}, defaultdict(set)
    by = {k: defaultdict(set) for k in LOCALES}
    for loc, split, qid, text, pid in records:
        if qid not in names:
            names[qid] = (text, group(text))
        check(names[qid][0] == text, 'Query drift')
        locales[names[qid][1]].add(loc)
        if loc not in by or split != 'train':
            banned.add(pid)
            blocked.add(names[qid][1])
        else:
            by[loc][qid].add(pid)
    skip = blocked | {k for k in locales if len(locales[k]) > 1} | {group('')}
    keep = {}
    for loc, pool in by.items():
        keep[loc] = {}
        for q in sorted(pool):
            key = names[q][1]
            if key not in skip:
                skip.add(key)
                keep[loc][q] = pool[q] - banned
    return keep, banned


def eligible(records, banned):
    titles, colors, entries = [], [], []
    owner, duplicate = {}, set()
    for loc, p, text, color in records:
        if p in owner:
            check(owner[p] != loc, 'Duplicate product')
            duplicate.add(p)
        owner[p] = loc
        entries.append((loc, p))
        titles.append((text or '')[:500])
        colors.append(color)
    check(len(set(entries)) == len(entries), 'Duplicate identity')
    print('joint closure', len(entries), 'records', len(duplicate), 'mixed IDs', flush=True)
    groups = clusters(titles, colors)
    excluded = set()
    first = {}
    for (loc, p), t, g in zip(entries, titles, groups, strict=True):
        mixed = first.setdefault(g, loc) != loc
        if mixed or loc not in LOCALES or p in banned or p in duplicate or not words(t):
            excluded.add(g)
    families = {k: {} for k in LOCALES}
    for (loc, p), g in zip(entries, groups, strict=True):
        if g not in excluded:
            families[loc][p] = g
    a, b = families.values()
    check(set(a).isdisjoint(b) and set(a.values()).isdisjoint(b.values()), 'Locale overlap')
    check(banned.isdisjoint(a) and banned.isdisjoint(b), 'Excluded product')
    return families, dict(records=len(entries), mixed_ids=len(duplicate),
                          components=len(first), excluded=len(excluded))


def overlap(by, fam):
    rev = defaultdict(list)
    for q in sorted(by):
        for p in by[q]:
            if p in fam:
                rev[p].append(q)
    pairs = defaultdict(list)
    for p in sorted(rev):
        for key in combinations(rev[p], 2):
            pairs[key].append(p)
    rows, goods, endpoints = [], set(), set()
    four = 0
    for (a, b), shared in sorted(pairs.items()):
        if len(shared) < 2:
            continue
        size = defaultdict(int)
        for p in shared:
            size[fam[p]] += 1
        if len(size) < 2:
            continue
        rows.append([a, b, shared])
        four += comb(len(shared), 2) - sum(comb(n, 2) for n in size.values())
        goods.update(shared)
        endpoints.update([a, b])
    pack = []
    used, taken = set(), set()
    for a, b, shared in sorted(rows, key=lambda x: -min(8, len({fam[p] for p in x[2]}))):
        if a in used or b in used:
            continue
        chosen = {}
        for p in shared:
            if fam[p] not in taken:
                chosen.setdefault(fam[p], p)
            if len(chosen) == 2:
                pack.append([a, b, *chosen.values()])
                used.update([a, b])
                taken.update(chosen)
                break
    check(len(used) == len(taken) == 2 * len(pack), 'Packing overlap')
    data = dict(rows=rows, family={p: fam[p] for p in sorted(goods)}, packing=pack)
    info = dict(queries=len(by), surviving=len(rev), endpoints=len(endpoints),
                goods=len(goods), families=len({fam[p] for p in goods}), pairs=len(rows),
                rectangles=four, packed=len(pack))
    return info, data
