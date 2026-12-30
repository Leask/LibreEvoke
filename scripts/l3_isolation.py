"""TRAIN-only identity components, including unlabeled bridge documents."""

from array import array
from collections import Counter
import hashlib
import os
import sys

from l3_supply import Links, require
from l3_t2_graph import summaries


VIEWS = ('full', 'prefix')
BLOCKS = ('AB', 'AC', 'BC')


def order_sha(rows):
    h = hashlib.sha256()
    for key in rows:
        require(key and '\0' not in key, 'Order key')
        h.update(key.encode() + b'\0')
    return h.hexdigest()


def write_private(path, values):
    require(sys.byteorder == 'little' and values.itemsize == {'Q': 8, 'I': 4}.get(values.typecode),
            'Private format')
    digest = hashlib.sha256(values).hexdigest()
    with path.open('xb') as f:
        values.tofile(f)
        f.flush()
        os.fsync(f.fileno())
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == digest, 'Write verification')
    return dict(sha256=digest, size=path.stat().st_size, entries=len(values))


def load_roots(path, meta, total):
    require(path.resolve() == path and path.stat().st_size == meta['size'] == total * 4, 'Root file')
    table = array('I')
    require(sys.byteorder == 'little' and table.itemsize == 4 and total == meta['entries'], 'Root count')
    with path.open('rb') as f:
        table.fromfile(f, total)
    require(hashlib.sha256(table).hexdigest() == meta['sha256'], 'Root hash')
    require(all(r <= i and table[r] == r for i, r in enumerate(table)), 'Root invariant')
    return table


def blocks(pids, owners):
    labels = []
    n = 0
    for pid in pids:
        if pid in owners:
            labels.append('AB'[n % 2])
            n += 1
        else:
            labels.append('C')
    require(n == len(owners), 'Block coverage')
    return ''.join(labels)


def subset(labels, block, limit=None):
    require(block in BLOCKS, 'Unknown union')
    counts = Counter()
    positions = array('I')
    for i, label in enumerate(labels):
        if label in block and (limit is None or counts[label] < limit):
            positions.append(i)
            counts[label] += 1
    if limit is not None:
        require(all(counts[k] == limit for k in block), 'Missing pilot rows')
    return positions


def unpack(key):
    return key >> 32, key & 0xffffffff


class Edges:
    """Each diagonal must recur exactly; cross-block matches appear once."""

    def __init__(self, labels):
        self.labels = labels
        self.diagonal = {}
        self.pairs = set()
        self.seen = set()

    def insert(self, block, pairs):
        require(block in BLOCKS and block not in self.seen, 'Repeated block')
        self.seen.add(block)
        within = {x: set() for x in block}
        for key in pairs:
            i, j = unpack(key)
            require(0 <= j < i < len(self.labels), 'Edge positions')
            u, v = self.labels[i], self.labels[j]
            require(u in block and v in block, 'Wrong edge block')
            if u == v:
                within[u].add(key)
            self.pairs.add(key)
        for k, edges in within.items():
            if k in self.diagonal:
                require(self.diagonal.pop(k) == edges, 'Changed diagonal')
            else:
                self.diagonal[k] = edges

    def finish(self):
        require(self.seen == set(BLOCKS) and not self.diagonal, 'Missing block')
        return array('Q', sorted(self.pairs))


def aliases(docs, labels):
    """Cover exact aliases in both views, including texts shorter than 5."""
    require(len(labels) == len(docs), 'Alias count')
    pairs = set()
    for k in (0, 1):
        first = {}
        # A judged center preserves every direct background-to-judged
        # contact, even when the earliest copy was unjudged.
        for background in (False, True):
            for i, values in enumerate(docs.values()):
                if (labels[i] == 'C') != background:
                    continue
                require(values[k] is not None, 'Blank text')
                j = first.setdefault(values[k], i)
                if i != j:
                    pairs.add((max(i, j) << 32) | min(i, j))
    return array('Q', sorted(pairs))


class Components(Links):
    """Minimum ordinal root: queries first, then collection positions."""

    def __init__(self, rows, pid_order, owners, links):
        self.n = len(rows)
        self.parent = array('I', range(self.n + len(pid_order)))
        idx = {q: i for i, q in enumerate(rows)}
        for i, q in enumerate(rows):
            self.link(i, idx[links.find(q)])
        for i, p in enumerate(pid_order, self.n):
            if p in owners:
                self.link(i, idx[owners[p]])

    def join(self, edges):
        changes = 0
        for key in edges:
            i, j = unpack(key)
            require(0 <= j < i < len(self.parent) - self.n, 'Bad edge')
            changes += self.link(self.n + i, self.n + j)
        return changes

    def verify(self, rows, pid_order, roots):
        require(len(roots) == len(self.parent) and len(rows) == self.n, 'Root length')
        require(all(roots[i] == self.find(i) for i in range(len(roots))), 'Changed root')
        pos = {pid: i for i, pid in enumerate(pid_order, self.n)}
        for i, row in enumerate(rows.values()):
            require(all(roots[i] == roots[pos[p]] for p in row), 'Split judgment')

    def roots(self):
        return array('I', (self.find(i) for i in range(len(self.parent))))


def indexed(rows, cohorts):
    idx = {q: i for i, q in enumerate(rows)}
    return {k: {idx[q] for q in keys} for k, keys in cohorts.items()}


def readout(graph, groups):
    return dict(stages=summaries(graph, groups),
                all_query_groups=sum(graph.find(i) == i for i in range(graph.n)))


def attachment(roots, n, labels, edge_lists):
    """Count direct ties and additional transitive background exposure."""
    require(len(roots) == n + len(labels), 'Coverage')
    direct = set()
    for edges in edge_lists:
        for key in edges:
            i, j = unpack(key)
            require(roots[n + i] == roots[n + j], 'Split edge')
            if (labels[i] == 'C') != (labels[j] == 'C'):
                direct.add(i if labels[i] == 'C' else j)
    covered = sum(roots[n + i] < n for i, label in enumerate(labels) if label == 'C')
    require(all(roots[n + i] < n for i in direct), 'Unattached neighbor')
    return dict(direct=len(direct), indirect=covered - len(direct), total=covered,
                no_query=labels.count('C') - covered)
