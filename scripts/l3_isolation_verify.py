"""Read back the private TRAIN isolation index without invoking a model."""

from array import array
from collections import Counter
import hashlib
import sys

from l3_supply import require


BLOCKS = ('AB', 'AC', 'BC')
VIEWS = ('full', 'prefix')
PACKAGE = '754a921ed2216f5b1c6dcedb591128efec778220b923e8ae261f3ccc8496b086'
PARENT = '1d1c47aecc9829b7915ecc2464d2aecb4bda926d8ee3f0ab053d81a0646b9d6b'
COUNTERS = ('documents', 'empty', 'postings', 'probes', 'by_size', 'checks',
            'pairs', 'edge_sha256', 'near_grades', 'joined', 'stages')


def read_array(folder, doc, name, count=None):
    path = folder / (name + '.bin')
    require(path.resolve() == path and path.is_file(), 'Binary path')
    meta = doc['files'][name]
    roots = name == 'roots'
    a = array('I' if roots else 'Q')
    require(sys.byteorder == 'little' and a.itemsize == (4 if roots else 8), 'Endian')
    require(meta['entries'] * a.itemsize == meta['size'] == path.stat().st_size, 'Size')
    if roots:
        require(meta['entries'] == count, 'Root count')
    else:
        require(meta['entries'] <= 3000000, 'Edge limit')
    raw = path.read_bytes()
    require(len(raw) == meta['size'] and hashlib.sha256(raw).hexdigest() == meta['sha256'], 'Digest')
    a.frombytes(raw)
    return a


def corpus_ids(path, expected):
    file_hash, ids, order = hashlib.sha256(), [], hashlib.sha256()
    with path.open('rb') as f:
        header = f.readline()
        require(header.rstrip(b'\r\n') == b'pid\ttext', 'Header')
        file_hash.update(header)
        for line in f:
            file_hash.update(line)
            pid, sep, _ = line.partition(b'\t')
            require(sep and pid.isdigit(), 'PID')
            ids.append(pid.decode('ascii'))
            order.update(pid + b'\0')
    require(file_hash.hexdigest() == expected['input_sha256']['collection.tsv'], 'Corpus SHA')
    require(order.hexdigest() == expected['order']['documents'], 'Corpus order')
    require(len(ids) == expected['corpus']['count'] == len(set(ids)), 'Documents')
    return ids


def endpoints(rows, ids, table, doc):
    order = hashlib.sha256()
    owner = {}
    n = len(rows)
    require(n == doc['queries'] and len(table) == n + len(ids), 'Root dimensions')
    require(all(0 <= r <= i and table[r] == r for i, r in enumerate(table)), 'Root representative')
    for i, (q, row) in enumerate(rows.items()):
        order.update(q.encode('utf8') + b'\0')
        for p in row:
            require(owner.setdefault(p, table[i]) == table[i], 'Shared PID')
    require(order.hexdigest() == doc['order']['queries'], 'Query order')
    labels = []
    judged = 0
    for i, pid in enumerate(ids):
        if pid not in owner:
            labels.append('C')
        else:
            require(table[i + n] == owner.pop(pid), 'Judgment')
            labels.append('AB'[judged & 1])
            judged += 1
    require(not owner and dict(Counter(labels)) == doc['counts'], 'Owner coverage')
    return ''.join(labels)


def coverage(table, labels, n, files, views):
    direct = set()
    for view, edges in files.items():
        counts = Counter()
        prev = -1
        for edge in edges:
            i, j = divmod(edge, 2 ** 32)
            require(edge > prev and j < i < len(labels), 'Edge order')
            prev = edge
            require(table[i + n] == table[j + n], 'Edge endpoints')
            a, b = labels[i], labels[j]
            if a != b and 'C' in (a, b):
                direct.add(i if a == 'C' else j)
            for block in BLOCKS:
                if a in block and b in block:
                    counts[block] += 1
        if view != 'exact':
            for block in BLOCKS:
                require(counts[block] == views[view][block]['pairs'], 'Block edge coverage')
    linked = sum(table[n + i] < n for i, k in enumerate(labels) if k == 'C')
    require(all(table[n + i] < n for i in direct), 'Direct contact')
    return dict(direct=len(direct), indirect=linked - len(direct), total=linked,
                no_query=labels.count('C') - linked)


def check_counts(states, labels, table, n):
    total = states['judged']['all_query_groups'] + labels.count('C')
    previous = states['judged']
    for key in ('exact', *VIEWS):
        current = states[key]
        require(previous['all_query_groups'] - current['all_query_groups']
                == current['query_merges'] <= current['unions'], 'Merges')
        require(0 <= current['query_merges'], 'Negative merges')
        total -= current['unions']
        for k, part in current['stages'].items():
            old = previous['stages'][k]
            require(0 <= old['groups'] - part['groups'] <= current['query_merges'], 'Cohort merges')
            require(part['largest'] >= old['largest'] and part['squares'] >= old['squares'], 'Cohort mass')
        x = current['stages']['clean_triple']
        a = states['judged']['stages']['clean_triple']
        require(current['supply'] == (x['groups'] >= 5000)
                and current['mass_flag'] == (100 * (x['largest'] - a['largest']) >= 56789)
                and current['squares_flag'] == (10 * x['squares'] >= 11 * a['squares']), 'Flags')
        previous = current
    require(sum(i == r for i, r in enumerate(table)) == total, 'Root accounting')
    require(sum(table[i] == i for i in range(n)) == previous['all_query_groups'], 'Query accounting')


def replay(doc, parent):
    require(doc['package'] == PACKAGE and doc['parent'] == PARENT, 'Producer')
    require(doc['input_sha256'] == parent['input_sha256'] and doc['native'] == parent['native'], 'Input')
    require(doc['counts'] == dict(A=777300, B=777300, C=749043) and doc['queries'] == 258042, 'Sample')
    require(parent['code'].items() <= doc['code'].items(), 'Reuse')
    require(doc['states']['judged']['stages'] == parent['views']['prefix']['stages'], 'Judged')
    child = 0.
    for v in VIEWS:
        for key in COUNTERS:
            require(doc['views'][v]['AB'][key] == parent['views'][v][key], 'Prior join')
        for b in BLOCKS:
            pilot, actual = doc['pilot'][v][b], doc['views'][v][b]
            require(pilot['documents'] == 1024 and pilot['pairs'] == pilot['oracle_pairs']
                    and 0 < pilot['child_peak_kib'] < 512 * 1024, 'Small join')
            require(actual['documents'] == sum(doc['counts'][k] for k in b)
                    and 0 < actual['child_peak_kib'] <= 8 * 1024 ** 2, 'Full join')
            require(actual['probes'] >= actual['by_size'] >= actual['checks'] >= actual['pairs']
                    and 0 <= actual['pairs'] <= 1000000, 'Work')
            child += pilot['cpu_seconds'] + actual['cpu_seconds']
    require(abs(child - doc['child_seconds']) < 1e-4, 'Child CPU')


def verify(folder, doc, parent, rows, path):
    """Caller authenticates the terminal receipt, package and TRAIN qrels."""
    replay(doc, parent)
    ids = corpus_ids(path, doc)
    table = read_array(folder, doc, 'roots', len(ids) + len(rows))
    labels = endpoints(rows, ids, table, doc)
    files = {v: read_array(folder, doc, v) for v in ('exact', *VIEWS)}
    require(coverage(table, labels, len(rows), files, doc['views']) == doc['background'], 'Background')
    check_counts(doc['states'], labels, table, len(rows))
    return table
