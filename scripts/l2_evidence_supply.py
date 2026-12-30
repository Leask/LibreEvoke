"""Inventory effective TRAIN supervision across NG80 domains without scoring."""

from collections import Counter, defaultdict
import json
import unicodedata

from l1_encode import check, digest
from l2_fiqa_run import OLD, run


SOURCES = {
    'fever': (109735, '781faa9b2e8681321d5fef34e439c97fc2c71038357f973824bae3ba7cd7bc06'),
    'hotpotqa': (83982, '9907d25bfbd2dd5fbdb759116ebebd6f28794b61acb0d51f441710cb0d74fbe6'),
    'nq': (114030, '5ea1af12026243478627108a6644c1a50a5ca2d4bede3c27f3a4413a4f3e36bc'),
}
NG80 = {
    'queries': 'bd20960ea03f8f7121ba836dd226a405d32d78254c5e0551688dbe448049f0b4',
    'selection': 'f445a4746edb117decbf39be921436589008f6b30a4fca916796576d3bf33372',
    'labels': 'ec681fe479c4f551445bd26d5474d3c0404406df0c0ccfdf47f1579cca1fb0c1',
}
NG67 = '16a008e102028b2cd04872dc24bfc60e0f2f9e508a563748020df81499a5b961'


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def roster():
    base = OLD / 'input'
    root = base / 'NG-0080/readout-v1/prepare'
    data = {}
    for key, pin in NG80.items():
        path = root / (key + '.json')
        check(digest(path) == pin, 'NG80 provenance')
        data[key] = json.loads(path.read_text())
    fit = data['selection']['train']
    check(len(fit) == len(set(fit)) == 12288 and not set(fit).intersection(data['selection']['diagnostic']),
          'Role collision')
    check(len(data['queries']) == len(data['labels']) == 13824, 'Rows')
    queries = [data['queries'][i] for i in fit]
    labels = [data['labels'][i] for i in fit]
    check(Counter(q['subset'] for q in queries) == dict.fromkeys(SOURCES, 4096), 'Domains')
    check(len(set(q['query_id'] for q in queries)) == len(fit), 'Query ID')
    path = base / 'NG-0067/data/documents.jsonl'
    check(digest(path) == NG67, 'NG67 provenance')
    required = {i for row in labels for i in row}
    docs = {}
    with path.open() as f:
        for i, line in enumerate(f):
            if i in required:
                docs[i] = norm(json.loads(line)['text'])
    check(i == 233008 and docs.keys() == required, 'Documents')
    return queries, labels, docs


def components(queries, labels, docs):
    parent = list(range(len(queries)))
    owner = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (q, pos) in enumerate(zip(queries, labels, strict=True)):
        s = norm(q['query'])
        check(s and pos and len(pos) == len(set(pos)), 'Empty query or invalid labels')
        keys = [('q', s)]
        for p in pos:
            check(p in docs and docs[p], 'Missing evidence')
            keys.extend([('doc', p), ('text', docs[p])])
        for key in keys:
            a, b = root(i), root(owner.setdefault(key, i))
            parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(parent))]


def audit(queries, labels, docs, comp, src=None):
    evidence = defaultdict(set)
    sole = defaultdict(set)
    owner = {}
    used = Counter()
    multiple = 0
    for i, q in enumerate(queries):
        if src and q['subset'] != src:
            continue
        used[comp[i]] += 1
        multiple += len(labels[i]) > 1
        texts = {docs[p] for p in labels[i]}
        for text in texts:
            owner[text] = comp[i]
            evidence[text].add(norm(q['query']))
            if len(texts) == 1:
                sole[text].add(norm(q['query']))

    def repeat(items):
        keys = [k for k, qs in items.items() if len(qs) >= 2]
        return dict(texts=len(keys), components=len({owner[k] for k in keys}),
                    distinct_links=sum(len(items[k]) for k in keys))

    return dict(rows=sum(used.values()), components=len(used), largest=max(used.values()),
                positive_texts=len(evidence), multiple=multiple, repeated=repeat(evidence), sole=repeat(sole))


def decision(overall, domains):
    return (overall['sole']['components'] >= 256 and
            sum(row['sole']['components'] >= 64 for row in domains.values()) >= 2)


def experiment(out):
    import pyarrow.parquet as pq

    queries, labels, docs = roster()
    comp = components(queries, labels, docs)
    overall = audit(queries, labels, docs, comp)
    domains = {}
    for src, (n, pin) in SOURCES.items():
        path = OLD / 'run/lighton-queries' / (src + '_en-00000-of-00001.parquet')
        check(digest(path) == pin, 'LightOn provenance')
        rows = pq.read_table(path, columns=['query'], use_threads=False)['query'].to_pylist()
        check(len(rows) == n, 'LightOn count')
        exact = set(rows)
        normalized = set(map(norm, rows))
        values = [q['query'] for q in queries if q['subset'] == src]
        report = audit(queries, labels, docs, comp, src)
        report['exact'] = sum(v in exact for v in values)
        report['normalized'] = sum(norm(v) in normalized for v in values)
        domains[src] = report
    sources = defaultdict(set)
    for i, q in enumerate(queries):
        sources[comp[i]].add(q['subset'])
    summary = dict(rows=len(queries), cross_domain=sum(len(s) > 1 for s in sources.values()),
                   cross_rows=sum(len(sources[i]) > 1 for i in comp), pilot=decision(overall, domains))
    return dict(summary=summary, domains=domains, overall=overall, training=NG80,
                documents=NG67, public=SOURCES)


if __name__ == '__main__':
    run('L2.51-evidence-supply', experiment)
