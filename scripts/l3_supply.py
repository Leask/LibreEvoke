"""L3 input census. No model, score, mining, or official evaluation inputs."""

from array import array
from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata
import zlib


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def parse(lang, spec, topics, judgments, shards):
    """Retain only judged text, validating both complete corpus shards."""
    queries, docs, labels = {}, {}, defaultdict(dict)
    for line in topics:
        key, text = line.rstrip('\r\n').split('\t', 1)
        q = (lang, key)
        require(key and q not in queries and norm(text), 'Topic')
        queries[q] = norm(text)
    wanted = set()
    for line in judgments:
        key, _, passage, grade = line.split()
        q, p = (lang, key), (lang, passage)
        require(q in queries and grade in ('0', '1') and p not in labels[q], 'Judgment')
        labels[q][p] = int(grade)
        wanted.add(p)
    require(len(queries) == spec['topics'], 'Topic count')
    require(sum(map(len, labels.values())) == spec['judgments'], 'Judgment count')
    seen, counts, size = set(), [], 0
    for stream in shards:
        before = len(seen)
        for line in stream:
            size += len(line)
            require(size <= 1536 * 1024 ** 2, 'Expansion limit')
            row = json.loads(line)
            k = row['docid']
            require(re.fullmatch(r'[0-9]+#[0-9]+', k) and k not in seen, 'Doc ID')
            seen.add(k)
            p = (lang, k)
            if p in wanted:
                title, text = row['title'], row['text']
                require(norm(text), 'Empty judged document')
                docs[p] = norm(title), norm(text), norm((title + '\n' + text).strip()[:768])
        counts.append(len(seen) - before)
    require(len(counts) == 2 and min(counts) and len(seen) == spec['passages'], 'Shards')
    require(set(docs) == wanted, 'Missing passage')
    return queries, docs, dict(labels), dict(shards=counts, judged=len(wanted), expanded=size)


def split(queries):
    groups = defaultdict(list)
    for q, text in queries.items():
        groups[text].append(q)
    order = sorted(groups, key=lambda t: hashlib.sha256(('26501/' + t).encode()).digest())
    n = len(order)
    bounds = (0, n * 3 // 5, n * 4 // 5, n)
    return {role: [q for t in order[a:b] for q in sorted(groups[t])]
            for role, a, b in zip(('fit', 'readout', 'unused'), bounds[:-1], bounds[1:], strict=True)}


class Links:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}
        self.first = {}

    def find(self, k):
        p = self.parent
        while k != p[k]:
            p[k] = p[p[k]]
            k = p[k]
        return k

    def link(self, i, j):
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)
        return a != b

    def add(self, k, token):
        return self.link(k, self.first.setdefault(token, k))

    def components(self):
        return {k: self.find(k) for k in self.parent}


def grams(text):
    return {text[i:i + 5] for i in range(len(text) - 4)}


def near_edges(strings):
    """Exact Jaccard >= 9/10; DF estimates change comparison order only."""
    buckets = array('I', [0]) * (1 << 22)
    mask = len(buckets) - 1
    for text in strings.values():
        for gram in grams(text):
            buckets[zlib.crc32(gram.encode()) & mask] += 1

    def order(gram):
        crc = zlib.crc32(gram.encode())
        return buckets[crc & mask], crc, gram

    postings, sizes = defaultdict(list), {}
    for i, text in strings.items():
        a = grams(text)
        if not a:
            continue
        n = sizes[i] = len(a)
        # A match shares >= ceil(0.9*n) grams. Its first shared gram
        # occurs within the prefix of BOTH sets under any common order.
        prefix = sorted(a, key=order)[:n // 10 + 1]
        candidates = set()
        for g in prefix:
            candidates.update(postings[g])
            postings[g].append(i)
        for j in sorted(candidates):
            m = sizes[j]
            if 10 * min(n, m) < 9 * max(n, m):
                continue
            if 19 * len(a & grams(strings[j])) >= 9 * (n + m):
                yield i, j


def page(p):
    return p[0], p[1].split('#')[0]


def aliases(p, docs):
    title, body, _ = docs[p]
    yield 'page', page(p)
    if title:
        yield 'title', title
    yield 'body', body


def identities(queries, docs):
    qids, dids, joins = Links(queries), Links(docs), Counter()
    for q, text in queries.items():
        joins['query'] += qids.add(q, text)
    for p in docs:
        for kind, value in aliases(p, docs):
            joins[kind] += dids.add(p, (kind, value))
    for p, (_, _, clipped) in docs.items():
        joins['clipped'] += dids.add(p, ('clipped', clipped))
    for kind, data, graph in [('near_query', queries, qids),
                              ('near_body', {p: d[1] for p, d in docs.items()}, dids)]:
        for i, j in near_edges(data):
            joins[kind] += graph.link(i, j)
    return qids.components(), dids.components(), dict(joins)


def concentration(rows, labels, qids, dids, positives=False):
    graph = Links(rows)
    for q in rows:
        graph.add(q, ('query', qids[q]))
        for p in rows[q]:
            if not positives or labels[q][p]:
                graph.add(q, ('doc', dids[p]))
    sizes = Counter(graph.components().values())
    n = len(rows)
    return dict(n=n, groups=len(sizes), largest=max(sizes.values(), default=0),
                fraction=max(sizes.values(), default=0) / n if n else None,
                inverse=n * n / sum(v * v for v in sizes.values()) if n else None)


def scarcity(rows, queries, labels):
    both, outside, original = [], [], []
    pairs = cross = pos = neg = 0
    for q, keys in rows.items():
        yes = [p for p in keys if labels[q][p]]
        no = [p for p in keys if not labels[q][p]]
        pos += len(yes)
        neg += len(no)
        if not yes or not no:
            continue
        both.append(queries[q])
        pages = set(map(page, yes))
        other = [p for p in no if page(p) not in pages]
        pairs += len(yes) * len(no)
        cross += len(yes) * len(other)
        if other:
            outside.append(queries[q])
            all_pos = {page(p) for p, y in labels[q].items() if y}
            if any(page(p) not in all_pos for p in other):
                original.append(queries[q])
    return dict(positives=pos, negatives=neg, both=len(both), outside=len(outside),
                pairs=pairs, outside_pairs=cross, unique_both=len(set(both)),
                unique_outside=len(set(outside)), original_outside=len(set(original)))


def isolate(queries, docs, labels, roles):
    qids, dids, joins = identities(queries, docs)
    held = {q for sets in roles.values() for s in ('readout', 'unused') for q in sets[s]}
    blocked_q = {qids[q] for q in held}
    blocked_p = {dids[p] for q in held for p in labels.get(q, {})}
    safe_rows = {q: [p for p in labels.get(q, {}) if qids[q] not in blocked_q and dids[p] not in blocked_p]
                 for parts in roles.values() for q in parts['fit']}
    # Articles link different passages. Mixed grades need not be contradictory.
    evidence = defaultdict(lambda: (set(), set()))
    for q, ps in safe_rows.items():
        for p in ps:
            evidence[queries[q], dids[p]][labels[q][p]].add(p)
    mixed = {k for k, (no, yes) in evidence.items() if no and yes}
    results, kept = {}, {}
    for lang, sets in roles.items():
        blocked = {a for q in held if q[0] == lang for p in labels.get(q, {}) for a in aliases(p, docs)}
        base = {q: list(labels.get(q, {})) for q in sets['fit']}
        old = {q: [p for p in ps if blocked.isdisjoint(aliases(p, docs))] for q, ps in base.items()}
        safe = {q: safe_rows[q] for q in base}
        conflicts = mixed & {(queries[q], dids[p]) for q, ps in safe.items() for p in ps}
        overlaps = Counter()
        for k in conflicts:
            no, yes = evidence[k]
            for tag, identity in [('same_page', page), ('identical_id', lambda p: p),
                                  ('teacher_text', lambda p: docs[p][2]), ('body', lambda p: docs[p][1])]:
                overlaps[tag] += int(not set(map(identity, no)).isdisjoint(map(identity, yes)))
        strict = {q: [p for p in ps if (queries[q], dids[p]) not in conflicts] for q, ps in safe.items()}
        require(all(set(strict[q]) <= set(safe[q]) <= set(old[q]) for q in base), 'Nested purge')
        dual = {q: ps for q, ps in strict.items() if {labels[q][p] for p in ps} == {0, 1}}
        require(all(qids[q] not in blocked_q and all(dids[p] not in blocked_p for p in ps)
                    for q, ps in strict.items() if ps), 'Overlap')
        kept.update(strict)
        groups = {}
        readout = {q: labels.get(q, {}) for q in sets['readout']}
        for name, rows in [('train_dual', dual), ('readout', readout)]:
            groups[name] = {k: concentration(rows, labels, qids, dids, flag)
                            for k, flag in [('all', False), ('positive', True)]}
        missing = sum(not labels.get(q) for part in sets.values() for q in part)
        n = len({queries[q] for q in readout})
        counts = {k: scarcity(rows, queries, labels) for k, rows in
                  [('raw', base), ('legacy', old), ('isolated', safe), ('strict', strict)]}
        s = counts['strict']
        ok = (not missing and n >= 320 and s['unique_both'] >= 512
              and min(s['unique_outside'], s['original_outside']) >= 384)
        results[lang] = dict(queries={k: len(v) for k, v in sets.items()},
                             readout_unique=n, missing=missing, conflicts=len(conflicts),
                             mixed_aliases=dict(overlaps),
                             query_overlap=sum(qids[q] in blocked_q for q in base),
                             coverage=counts, groups=groups, supply_eligible=ok)
    return results, kept, joins
