"""One CPU-only student input census with a frozen, independently replayed TRAIN graph."""

from collections import Counter
import fcntl
import hashlib
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time

from l3_isolation import load_roots, write_private
from l3_isolation_run import reference
from l3_isolation_verify import PACKAGE, verify
from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_graph_run import guard
from l3_t2_supply import FILES
from l3_t2_text import COLLECTION, source
from l3_visibility import VIEWS, merge, relations
from l3_visibility_effect import effects, reconcile
from l3_visibility_pilot import PINS, REVISION, checked, package, receipt, student_pins, tokenizer, topics
from l3_visibility_scan import identify, readback


CODE = Path(__file__).resolve().parent
PILOT = '074d30c7365db2fa561588d7a4b258f814922de6f9ec411398bafc67637d5ac7'
PREVIOUS = '27123c6f8833462ac69ad70eea2a3ecd0666bdeb945eea0eb34afdb58dfd175c'
PILOT_CODE = '7edbc70b50c84348680c12f2f0c5a8a83497f2aeaad4480d138c5e2c7ca71480'


def ancestors(hashes):
    folder = ROOT / 'results/h3001'
    h = receipt(folder, PILOT)
    doc = receipt(ROOT / 'results/i3002', PREVIOUS)
    proof = h['sample']['replay']
    require(h['parent'] == PREVIOUS and doc['run'] == 'i3002' and h['run'] == 'h3001', 'Ancestry')
    require(h['code'].items() <= hashes.items() and sha(encode(h['code'])) == h['package'] == PILOT_CODE,
            'Pilot package')
    require(doc['code'].items() <= h['code'].items() and sha(encode(doc['code'])) == PACKAGE, 'Graph package')
    require(h['tokenizer'] == PINS and h['revision'] == REVISION, 'Pilot tokenizer')
    require(proof['mismatches'] == 0 and proof['checked'] == 2561685
            and sha(checked(folder / 'query.bin')) == proof['sha256'], 'Pilot replay')
    require(doc['order'] == h['sample']['order'] and doc['input_sha256'] == h['sample']['hashes']
            and doc['files']['roots']['sha256'] == h['sample']['roots'], 'Graph pin')
    return h, doc


def records(path, n, size, digest, expected, positions=None, wanted=None):
    data, order = hashlib.sha256(), hashlib.sha256()
    total = 0
    require(path.resolve() == path, 'Source location')
    with path.open('rb') as f:
        header = f.readline()
        require(header.rstrip(b'\r\n') == b'pid\ttext', 'Header')
        data.update(header)
        for i, line in enumerate(f, n):
            data.update(line)
            pid, sep, raw = line.partition(b'\t')
            require(sep and pid.isdigit(), 'Document')
            order.update(pid + b'\0')
            if positions is not None:
                positions[pid.decode('ascii')] = i
            if wanted is None or i in wanted:
                yield i, raw.decode('utf8').strip()
            total += 1
            if wanted is None and total % 100000 == 0:
                print('Scanned', total, 'CPU', round(time.process_time(), 2), flush=True)
    require(total == size and data.hexdigest() == digest and order.hexdigest() == expected, 'Documents')
    require(positions is None or len(positions) == size, 'Unique documents')


def query_rows(rows, doc):
    path = ROOT / 'cache/t2' / FILES['queries.train.tsv'][1]
    raw = checked(path)
    require(sha(raw) == doc['input_sha256']['queries.train.tsv'], 'Query hash')
    lines = raw.decode('utf8').split('\n')
    if lines and not lines[-1]:
        lines.pop()
    return topics(lines, rows, doc['order']['queries'], set(range(len(rows))))


def scan(tok, role, source_rows, start, count):
    t = time.process_time()
    groups, stats = identify(tok, source_rows(None), role, start, count)
    stats['first_cpu'] = time.process_time() - t
    second = time.process_time()
    stats['replay'] = readback(tok, source_rows, role, groups)
    stats['second_cpu'] = time.process_time() - second
    for name, totals in stats['stats'].items():
        require(totals['records'] == count and stats['replay']['comparisons'][name]
                == [totals['raw_duplicates'], totals['duplicates']], 'Recheck totals')
    print('Matched', role, count, 'CPU', round(time.process_time(), 2), flush=True)
    return groups, stats


def groups(table, n, query, document):
    """Compare each view alone with both orders of the conservative union."""
    def state(roots):
        return dict(all_roots=sum(i == j for i, j in enumerate(roots)),
                    query_groups=sum(i == j for i, j in enumerate(roots[:n])))

    def extend(roots, name):
        q, d = query[name][1], document[name][1]
        require(all(0 <= j < i < n for i, j in q.items())
                and all(n <= j < i < len(roots) for i, j in d.items()), 'Role range')
        qcount = merge(roots, q)
        dcount = merge(roots, d)
        return dict(query_links=qcount, document_links=dcount, **state(roots))

    prior = state(table)
    a, b = VIEWS
    left, right = table[:], table[:]
    totals = {'before': prior, a: extend(left, a), b: extend(right, b)}
    totals['both'] = extend(left, b)
    totals['reverse'] = extend(right, a)
    require(left == right, 'Union order')
    for i, j in enumerate(table):
        require(left[i] == left[j] and left[i] <= j, 'Lost source tie')
    for first, second in ((a, 'both'), (b, 'reverse')):
        previous = prior
        for step in (first, second):
            v = totals[step]
            delta = v['query_links'] + v['document_links']
            require(previous['all_roots'] - v['all_roots'] == delta
                    and 0 <= previous['query_groups'] - v['query_groups'] <= delta, 'Union accounting')
            previous = v
    return left, totals


def eligible(rows):
    counts = Counter()
    for row in rows.values():
        g = set(row.values())
        counts['coarse'] += int(0 in g and bool(g & {2, 3}))
        counts['fine'] += int({2, 3} <= g)
        counts['unequal'] += int(len(g) >= 2)
    return dict(counts)


def report(rows, positions, doc, roots):
    counts = {}
    for name in VIEWS:
        raw, cut = doc[name]
        counts[name] = dict(raw=relations(rows, positions, raw, roots),
                            limited=relations(rows, positions, cut, roots))
    result = effects(rows, positions, *(doc[v] for v in VIEWS), roots)
    reconcile(result, *(counts[v][k] for v in VIEWS for k in ('raw', 'limited')))
    base = eligible(rows)
    signals = {}
    for key in ('coarse', 'fine'):
        affected = result[key]['native_new']['queries']
        require(0 <= affected <= base[key] and base[key] > 0, 'Eligibility')
        signals[key] = 200 * affected >= base[key]
    return dict(eligible=base, relations=counts, effects=result, at_least_half_percent=signals)


def census(out, hashes):
    h, producer = ancestors(hashes)
    rows, ref = source()
    origins = {k: v['sha256'] for k, v in ref['origins'].items()}
    require(producer['input_sha256'] == {**origins, 'collection.tsv': COLLECTION}, 'Origins')
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.resolve() == path, 'Path')
    old = verify(ROOT / 'results/i3002', producer, reference(hashes), rows, path)
    n, size = len(rows), producer['corpus']['count']
    require(n == 258042 and size == 2303643 and sum(map(len, rows.values())) == 1613421, 'Census')
    tok, versions = tokenizer()
    require(versions == h['versions'], 'Runtime')
    questions = query_rows(rows, producer)

    def qsource(wanted):
        return ((i, questions[i]) for i in (range(n) if wanted is None else sorted(wanted)))

    qgroup, qstats = scan(tok, 'query', qsource, 0, n)
    del questions
    guard()
    positions = {}

    def dsource(wanted):
        return records(path, n, size, COLLECTION, producer['order']['documents'],
                       positions if wanted is None else None, wanted)

    dgroup, dstats = scan(tok, 'document', dsource, n, size)
    table, state = groups(old, n, qgroup, dgroup)
    require(state['before']['query_groups'] == producer['states']['prefix']['all_query_groups'], 'Groups')
    result = report(rows, positions, dgroup, table)
    require(result['eligible']['coarse'] == 140058, 'Primary')
    student_pins()
    require(not sys.modules['torch'].cuda.is_initialized(), 'GPU used')
    require(ancestors(hashes) == (h, producer), 'Changed producer')
    for name, (_, oid) in FILES.items():
        require(sha(checked(path.parent / oid)) == origins[name], 'Changed source')
    stored = write_private(out / 'roots.bin', table)
    require(table == load_roots(out / 'roots.bin', stored, n + size), 'Root replay')
    return dict(parent_roots=h['sample']['roots'], roots=stored, versions=versions, code_revision=REVISION,
                order=producer['order'], input_sha256=producer['input_sha256'], query=qstats, document=dstats,
                groups=state, contrasts=result)


def main(run, expected, pin):
    require(re.fullmatch('f3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run path')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    require(os.environ.get('TOKENIZERS_PARALLELISM') == 'false'
            and os.environ.get('HF_HUB_OFFLINE') == '1', 'Environment')
    hashes = package(CODE)
    require(sha(encode(hashes)) == expected and pin == PILOT, 'Identity')
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CPU, (9599, 9600))
    with (ROOT / 'supply.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        out = ROOT / 'results' / run
        out.mkdir()
        try:
            start = time.monotonic()
            try:
                with socket.create_connection(('100.116.110.26', 8008), timeout=2):
                    clearml = True
            except OSError:
                clearml = False
            base = dict(run=run, stage='L3.0f', start=time.time(), cpu=list(os.sched_getaffinity(0)),
                        pid=os.getpid(), python=sys.version.split()[0], offline=True, clearml_tcp=clearml,
                        code=hashes, package=expected, parent=pin)
            save(out / 'lock.json', base)
            result = census(out, hashes)
            require(package(CODE) == hashes, 'Changed package')
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            elapsed = time.monotonic() - start
            require(rss <= 6 * 1024 ** 2 and elapsed < 10800 and time.process_time() < 9600, 'Budget')
            result.update(base, maxrss_kib=rss, elapsed=elapsed, cpu_seconds=time.process_time())
            digest = save(out / 'receipt.json', result)
            save(out / 'done.json', dict(sha256=digest))
            print('Done', run, digest, flush=True)
        except Exception as exc:
            error = dict(failed=time.time(), error=type(exc).__name__,
                         message=str(exc) if type(exc) is ValueError and len(str(exc)) < 32 else '')
            save(out / 'failure.json', error)
            print('Failed', run, error, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main(*sys.argv[1:])
