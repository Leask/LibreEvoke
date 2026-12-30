"""Permanent, label-blind query dyads and product families for L1.22."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from l1_encode import bind, check, digest
from l13_data import SHA, group
from l14_data import US, raw
from l15_slates import OUT
from l113_split import words

PANELS = ('dev', 'verify', 'repeat', 'reserve')
SEED = 12201


def clusters(titles, colors):
    """Same family rule as L1.13, using an exact prefix join at J >= .8."""
    parent = list(range(len(titles)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    cores, freq, first = [], Counter(), {}
    for i, (t, color) in enumerate(zip(titles, colors, strict=True)):
        union(i, first.setdefault(group(t), i))
        core = {w for w in words(t) - words(color) if not w.isdigit()}
        if len(core) < 5:
            cores.append(())
            continue
        freq.update(core)
        cores.append(tuple(core))
    vocab = {w: n for n, w in enumerate(sorted(freq, key=lambda w: (freq[w], w)))}
    del freq, first
    postings, identical = defaultdict(list), {}
    for i, core in enumerate(cores):
        if not core:
            continue
        keys = tuple(sorted(vocab[w] for w in core))
        j = identical.setdefault(keys, i)
        if i != j:
            union(i, j)
            cores[i] = ()
            continue
        n = len(keys)
        # At most floor(n/5) of the first n keys can be unmatched.
        prefix = keys[:1 + n // 5]
        candidates = {j for v in prefix for j in postings[v]}
        x = set(keys)
        for j in candidates:
            y = cores[j]
            if 5 * min(n, len(y)) < 4 * max(n, len(y)):
                continue
            shared = len(x.intersection(y))
            if 9 * shared >= 4 * (n + len(y)):
                union(i, j)
        cores[i] = keys
        for v in prefix:
            postings[v].append(i)
    return [find(i) for i in range(len(titles))]


def source():
    # Exclude the entire earlier small universe by identity, including
    # previously read test metadata. Never read relevance for this step.
    cols = ['query_id', 'query', 'product_id', 'small_version', 'split']
    table = pq.read_table(raw('examples'), filters=US[:1], columns=cols)
    qids, text, docs, old, split = table.to_pydict().values()
    names = dict(zip(qids, text))
    seen = {group(s) for s in {s for s, z in zip(text, old) if z}}
    banned = {d for d, z in zip(docs, old) if z}
    use = set()
    for q in sorted({i for i, z, s in zip(qids, old, split) if not z and s == 'train'}):
        key = group(names[q])
        if key not in seen:
            seen.add(key)
            use.add(q)
    by, rev = defaultdict(set), defaultdict(list)
    for i, d, z, s in zip(qids, docs, old, split):
        if not z and s == 'train' and i in use and d not in banned:
            by[i].add(d)
    del table, qids, text, docs, old, split
    for i in sorted(by):
        for d in by[i]:
            rev[d].append(i)
    shared = Counter(k for g in rev.values() for k in combinations(g, 2))
    edges = sorted(k for k, n in shared.items() if n >= 2)
    need = {p for edge in edges for q in edge for p in by[q]}
    return edges, {q: by[q] for q in sorted({q for edge in edges for q in edge})}, need, banned


def family_map(want):
    table = pq.read_table(raw('products'), filters=US[:1],
                          columns=['product_id', 'product_title', 'product_color'])
    data = {p: ((t or '')[:500], c) for p, t, c in zip(*table.to_pydict().values()) if p in want}
    check(set(data) == want, 'Missing product')
    keys = sorted(data)
    groups = clusters([data[p][0] for p in keys], [data[p][1] for p in keys])
    return dict(zip(keys, groups)), {p for p in keys if not words(data[p][0])}


def pack(edges, by, fam, banned):
    """Greedy dyads without recycling queries or any family across roles."""
    rng = np.random.default_rng(SEED)
    used = {fam[d] for d in banned}
    priority = {d: rng.random() for d in sorted({p for items in by.values() for p in items})}
    seen, units, choices = set(), [], []
    for a, b in edges:
        docs = sorted(by[a] & by[b], key=priority.get)
        rich = len({fam[p] for p in docs} - used)
        if rich >= 2:
            choices.append((-min(rich, 8), rng.random(), a, b, docs))
    for _, _, a, b, docs in sorted(choices):
        if a in seen or b in seen:
            continue
        available = {}
        for p in docs:
            if fam[p] not in used:
                available.setdefault(fam[p], p)
        test = list(available.values())[:8]
        if len(test) < 2:
            continue
        seen.update([a, b])
        used.update(fam[p] for p in test)
        units.append(dict(q=[a, b], b=test, a=[[], []]))
    # Give each query one support item before any query gets its second.
    pending = []
    for u in units:
        for j, q in enumerate(u['q']):
            own = by[q] - by[u['q'][1 - j]]
            pending.append((u['a'][j], sorted(own, key=priority.get, reverse=True)))
    for _ in range(6):
        for i in rng.permutation(len(pending)):
            support, items = pending[i]
            while items:
                p = items.pop()
                if fam[p] not in used:
                    support.append(p)
                    used.add(fam[p])
                    break
    rng.shuffle(units)
    units.sort(key=lambda u: (-len(u['b']), -min(map(len, u['a']))))
    out = {name: [] for name in PANELS}
    for start in range(0, len(units), 4):
        for j, u in enumerate(units[start:start + 4]):
            out[PANELS[j]].append(u)
    return out


def verify(panels, by, fam, banned):
    queries, used = set(), {fam[p] for p in banned}
    stats = {}
    for name, units in panels.items():
        lengths, support = [], []
        for u in units:
            a, b = u['q']
            check(a != b and not {a, b} & queries, 'Query reuse')
            queries.update([a, b])
            check(2 <= len(u['b']) <= 8 and set(u['b']) <= by[a] & by[b], 'Missing common item')
            for i, q in enumerate(u['q']):
                check(set(u['a'][i]) <= by[q] - by[u['q'][1 - i]], 'Bad private support')
            for p in u['b'] + sum(u['a'], []):
                check(fam[p] not in used, 'Family reuse')
                used.add(fam[p])
            lengths.append(len(u['b']))
            support.append(min(map(len, u['a'])))
        stats[name] = dict(units=len(units), candidates=sum(n * (n - 1) // 2 for n in lengths),
                           both4=sum(n >= 4 for n in support), both2=sum(n >= 2 for n in support),
                           shared=np.bincount(lengths, minlength=9).tolist())
    return stats


def main():
    path = OUT / 'catalog.json'
    check(not path.exists(), 'Existing split')
    start = time.monotonic()
    source_file = Path('../depth-v121/results/complement.json')
    parent = digest(source_file)
    check(parent == '7b4f60b089e58863f6530fa8c5360bbd3c4f3d8a56fde918cea4ad9662fd1d9f', 'Parent')
    edges, by, need, banned = source()
    print('Metadata', len(edges), len(need), len(banned))
    fam, empty = family_map(need | banned)
    banned |= empty
    print('Joined', len(set(fam.values())), round(time.monotonic() - start, 2))
    panels = pack(edges, by, fam, banned)
    stats = verify(panels, by, fam, banned)
    files = {}
    for name, units in panels.items():
        dest = Path('data') / (name + '.json')
        check(not dest.exists(), 'Existing panel')
        bind(dest, dict(units=units))
        files[name] = digest(dest)
    bind(path, dict(source=SHA, seed=SEED, code=digest(Path(__file__)), parent=parent,
                    design=digest(Path(__file__).with_name('l1-22-transfer.md')), files=files,
                    scope=dict(edges=len(edges), candidates=len(need), blocked=len(banned)),
                    stats=stats, seconds=time.monotonic() - start))
    print(stats)


if __name__ == '__main__':
    main()
