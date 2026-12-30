"""Independent connectivity proof given the TRAIN query rules and stored passage edges."""

from array import array
from collections import Counter
import hashlib

from l3_isolation import aliases, blocks
from l3_isolation_verify import read_array
from l3_supply import near_edges, require
from l3_t2_graph import compact, edits
from l3_t2_supply import FILES, body, read_topics
from l3_t2_text import inventory, population


class Forest:
    """Negative sizes and union by size. Canonicalize only during readback."""

    def __init__(self, count):
        self.nodes = array('i', [-1]) * count
        self.minimum = array('I', range(count))

    def find(self, i):
        nodes = self.nodes
        while nodes[i] >= 0:
            if nodes[nodes[i]] >= 0:
                nodes[i] = nodes[nodes[i]]
            i = nodes[i]
        return i

    def link(self, i, j):
        i, j = self.find(i), self.find(j)
        if i == j:
            return False
        if self.nodes[i] > self.nodes[j]:
            i, j = j, i
        self.nodes[i] += self.nodes[j]
        self.nodes[j] = i
        self.minimum[i] = min(self.minimum[i], self.minimum[j])
        return True

    def snapshot(self, cohorts, n):
        stages = {}
        for name, members in cohorts.items():
            sizes = Counter(self.find(q) for q in members)
            top = sorted(sizes.values(), reverse=True)[:2] + [0, 0]
            stages[name] = dict(groups=len(sizes), largest=top[0], second=top[1],
                                singles=sum(v == 1 for v in sizes.values()),
                                squares=sum(v * v for v in sizes.values()))
        return dict(all_query_groups=len({self.find(i) for i in range(n)}), stages=stages)

    def compare(self, table):
        require(len(table) == len(self.nodes), 'Assignment length')
        mismatches = sum(r != self.minimum[self.find(i)] for i, r in enumerate(table))
        require(mismatches == 0, 'Assignment mismatch')
        return dict(checked=len(table), mismatches=mismatches)


class Witness:
    """Preserve only successful links in the query-only graph, independent of qrels."""

    def __init__(self, rows):
        self.pos = {q: i for i, q in enumerate(rows)}
        self.graph = Forest(len(rows))
        self.pairs = []

    def link(self, a, b):
        i, j = self.pos[a], self.pos[b]
        if self.graph.link(i, j):
            self.pairs.append((max(i, j) << 32) | min(i, j))
            return True
        return False


def query_edges(queries, rows):
    require(queries.keys() == rows.keys(), 'Query coverage')
    witness = Witness(rows)
    grams = sum(witness.link(a, b) for a, b in near_edges(queries))
    words, compacted = compact(queries, witness)
    edited = edits(words, witness)
    edges = array('Q', sorted(witness.pairs))
    require(grams + compacted + edited == len(edges), 'Query edges')
    return edges, dict(grams=grams, compact=compacted, edit=edited)


def reconstruct(rows, ids, labels, cohorts, qedges, files, states, table):
    n = len(rows)
    require(len(ids) == len(labels) and len(set(ids)) == len(ids), 'Doc shape')
    graph = Forest(n + len(ids))
    pos = {p: i for i, p in enumerate(ids, n)}
    for i, row in enumerate(rows.values()):
        for p in row:
            graph.link(i, pos[p])
    del pos
    for k in qedges:
        i, j = divmod(k, 1 << 32)
        require(j < i < n, 'Query edge')
        graph.link(i, j)

    def add(view, background):
        unions = 0
        for k in files[view]:
            i, j = divmod(k, 1 << 32)
            require(j < i < len(labels), 'Passage edge')
            if ('C' in (labels[i], labels[j])) == background:
                unions += graph.link(n + i, n + j)
        return unions

    def confirm(step):
        snap = graph.snapshot(cohorts, n)
        require(all(states[step][k] == v for k, v in snap.items()), 'Replay groups')

    for view in ('exact', 'full', 'prefix'):
        add(view, False)
    confirm('judged')
    for view in ('exact', 'full', 'prefix'):
        require(add(view, True) == states[view]['unions'], 'Replay unions')
        confirm(view)
    return graph.compare(table)


def replay_graph(folder, doc, rows, path, table):
    """Recompute exact aliases and cohort identities. No new passage similarity join."""
    qpath = path.parent / FILES['queries.train.tsv'][1]
    with qpath.open(encoding='utf8') as f:
        queries = read_topics(body(f, 'qid\ttext'))
    qedges, counts = query_edges(queries, rows)
    del queries
    with path.open(encoding='utf8', newline='\n') as f:
        docs, stats = inventory(f, doc['corpus']['count'])
    require(stats == doc['corpus'], 'Rebuilt corpus')
    primary, triple, bad, _ = population(rows, docs)
    cohorts = {k: {i for i, q in enumerate(rows) if q in group}
               for k, group in [('primary', primary), ('clean_triple', triple - bad)]}
    require(len(primary) == 140058 and len(cohorts['clean_triple']) == 56789, 'Membership')
    ids = list(docs)
    labels = blocks(ids, {p for row in rows.values() for p in row})
    files = {v: read_array(folder, doc, v) for v in ('exact', 'full', 'prefix')}
    require(aliases(docs, labels) == files['exact'], 'Alias replay')
    del docs
    result = reconstruct(rows, ids, labels, cohorts, qedges, files, doc['states'], table)
    result.update(forest=counts, edges=len(qedges), sha256=hashlib.sha256(qedges).hexdigest())
    return result, qedges
