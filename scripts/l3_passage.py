"""Bounded exact passage join for L3 TRAIN components. No stored raw rows."""

from collections import Counter
import hashlib
from itertools import combinations
import resource
import struct
import subprocess
import sys
import time

from l3_supply import Links, grams, near_edges, norm, require
from l3_t2_graph import compact, edits, summaries


def rebuild(rows, queries, docs, cohorts, reference):
    links = Links(rows)
    owners, extra = {}, {}

    def check(stage, count):
        require(count == reference['merges'][stage], 'Merge replay')
        expected = reference['stages'][stage]
        require(all(expected[k] == v for k, v in summaries(links, cohorts).items()), 'Group replay')

    for i, stage in enumerate(('pid', 'full', 'prefix')):
        joined = 0
        for q, row in rows.items():
            for p in row:
                if i == 0:
                    owner = owners.setdefault(p, q)
                    if owner != q:
                        extra.setdefault(p, set()).add(q)
                    joined += links.link(q, owner)
                else:
                    token = docs[p][i - 1]
                    require(token is not None, 'Empty text')
                    joined += links.add(q, token)
        links.first.clear()
        check(stage, joined)
    check('grams', sum(links.link(a, b) for a, b in near_edges(queries)))
    words, joined = compact(queries, links)
    check('compact', joined)
    check('edit', edits(words, links))
    return links, owners, extra


def normalized(path, pids, view):
    require(view in ('full', 'prefix') and pids, 'View')
    wanted = set(pids)
    index = 0
    with path.open(encoding='utf8', newline='\n') as f:
        for line in f:
            p, sep, s = line.rstrip('\r\n').partition('\t')
            if p in wanted:
                require(sep and p == pids[index], 'PID order')
                text = s.strip()
                yield norm(text if view == 'full' else text[:768])
                index += 1
                if index == len(pids):
                    break
    require(index == len(pids), 'Missing input')


def exhaustive(texts):
    sets = list(map(grams, texts))
    return {(i, j) for j, i in combinations(range(len(sets)), 2)
            if sets[i] and 19 * len(sets[i] & sets[j]) >= 9 * (len(sets[i]) + len(sets[j]))}


def join(command, n, stream, accept, oracle=0):
    """The child consumes and validates EOF before emitting any edges."""
    start = time.monotonic()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    check = []
    sample = set()
    digest = hashlib.sha256()
    last, count, touched = -1, 0, set()
    info = {}
    measured = [sys.executable, '-B', __file__, *command]
    with subprocess.Popen(measured, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            with child.stdin:
                child.stdin.write(struct.pack('<I', n))
                for _, text in zip(range(n), stream, strict=True):
                    if len(check) < oracle:
                        check.append(text)
                    child.stdin.write(struct.pack('<I', len(text)))
                    child.stdin.write(text.encode('utf-32-le'))
            for row in child.stdout:
                if row.startswith(b'RSS '):
                    require(info and 'child_peak_kib' not in info, 'Meter order')
                    info['child_peak_kib'] = int(row.split()[1])
                    continue
                require(not info, 'Trailing rows')
                if row.startswith(b'OK '):
                    names = ('documents', 'empty', 'postings', 'probes', 'by_size', 'checks', 'pairs')
                    info = dict(zip(names, map(int, row.split()[1:]), strict=True))
                    continue
                i, j = map(int, row.split())
                require(last <= i < n and 0 <= j < i, 'Join order')
                if i != last:
                    last, touched = i, set()
                require(j not in touched, 'Double edge')
                touched.add(j)
                digest.update(struct.pack('<II', i, j))
                count += 1
                if i < oracle:
                    sample.add((i, j))
                accept(i, j)
            require(child.wait() == 0 and info.get('child_peak_kib', 0) > 0 and info['pairs'] == count
                    and info['documents'] == n and info['probes'] >= info['by_size']
                    >= info['checks'] >= count, 'Join terminal')
        except BaseException:
            child.kill()
            raise
    require(len(check) == oracle and sample == exhaustive(check), 'Oracle replay')
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - usage.ru_utime - usage.ru_stime
    peak = after.ru_maxrss
    if sys.platform == 'darwin':
        peak //= 1024
    return dict(**info, edge_sha256=digest.hexdigest(), oracle_pairs=len(sample),
                cpu_seconds=cpu, inherited_peak_kib=peak, elapsed=time.monotonic() - start)


class Apply:
    def __init__(self, rows, ids, owners, extra, links):
        self.rows, self.ids = rows, ids
        self.owners, self.extra, self.links = owners, extra, links
        self.joined = 0
        self.count = Counter()
        self.topics = {k: set() for k in ('same_topic', 'mixed', 'coarse', 'fine')}

    def __call__(self, i, j):
        a, b = self.ids[i], self.ids[j]
        first, second = self.owners[a], self.owners[b]
        self.joined += self.links.link(first, second)
        for q in {first, *self.extra.get(a, ())}:
            if b in self.rows[q]:
                lo, hi = sorted((self.rows[q][a], self.rows[q][b]))
                for label, active in [('same_topic', True), ('mixed', hi > lo),
                                      ('coarse', lo == 0 and hi >= 2), ('fine', (lo, hi) == (2, 3))]:
                    if active:
                        self.count[label] += 1
                        self.topics[label].add(q)

    def result(self):
        return {k: dict(topics=len(v), topic_pairs=self.count[k]) for k, v in self.topics.items()}


def decision(before, after, n):
    for k, v in after.items():
        prev = before[k]
        require(v['squares'] >= prev['squares'] and v['groups'] <= prev['groups']
                and v['largest'] >= prev['largest'], 'Split link')
    old, now = before['clean_triple'], after['clean_triple']
    return dict(supply=now['groups'] >= 5000,
                mass_flag=100 * (now['largest'] - old['largest']) >= n,
                squares_flag=10 * now['squares'] >= 11 * old['squares'])


if __name__ == '__main__':
    # Linux wait4 includes the pre-exec RSS of a forked parent. Measure
    # exactly one native child from a fresh, small process instead.
    status = subprocess.call(sys.argv[1:])
    if status:
        raise SystemExit(1)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print('RSS', peak // 1024 if sys.platform == 'darwin' else peak, flush=True)
