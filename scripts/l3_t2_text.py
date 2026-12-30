"""Resolve every T2Ranking TRAIN judgment against the full common corpus."""

from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time
import urllib.request

from l3_supply import Links, norm, require
from l3_supply_run import ROOT, Redirect, encode, save, sha
from l3_t2_supply import BASE, FILES, body, read_labels, read_topics, validate


CODE = Path(__file__).resolve().parent
PARENT = '2a13208ed122baa0ece711a3343b0d432ebf24693fcf36802f99995b1450eab5'
COLLECTION = '07b84e543e9ba696124a727c00629d5bce586631648c436c98dd6e9b146da212'
LENGTH = 3659243528


def source():
    parent = ROOT / 'results/t3002'
    raw = (parent / 'receipt.json').read_bytes()
    require(sha(raw) == PARENT == json.loads((parent / 'done.json').read_bytes())['sha256'], 'Parent pin')
    doc = json.loads(raw)
    require(doc['eligible_for_document_audit'] and not (parent / 'failure.json').exists(), 'Parent gate')
    paths = {}
    for name, (size, oid) in FILES.items():
        f = ROOT / 'cache/t2' / oid
        require(not f.is_symlink() and f.stat().st_size == size, 'Cache')
        require(validate(f.read_bytes(), size, oid) == doc['origins'][name]['sha256'], 'TRAIN pin')
        paths[name] = f
    with paths['queries.train.tsv'].open(encoding='utf8') as f:
        queries = read_topics(body(f, 'qid\ttext'))
    with paths['qrels.train.tsv'].open(encoding='utf8') as f:
        rows, grades = read_labels(queries, body(f, 'qid\t-\tpid\trel'))
    require(len(set(queries.values())) == len(rows) == len(queries) == doc['normalized'], 'Topic count')
    require(dict(grades) == doc['grades'], 'Grades')
    return rows, doc


def stream(src, dst=None):
    h = hashlib.sha256()
    total = 0
    while data := src.read(2 ** 20):
        total += len(data)
        require(total <= LENGTH, 'Collection size')
        h.update(data)
        if dst is not None:
            dst.write(data)
    require(total == LENGTH and h.hexdigest() == COLLECTION, 'Collection identity')


def collection(out):
    path = ROOT / 'cache/t2' / COLLECTION
    require(not path.is_symlink() and path.resolve() == path, 'Cache link')
    cached = path.exists()
    if not cached:
        tmp = out / 'collection.partial'
        url = BASE + 'collection.tsv'
        with urllib.request.build_opener(Redirect()).open(url, timeout=120) as f, tmp.open('xb') as dst:
            require(f.status == 200 and f.url.startswith('https://'), 'Origin')
            stream(f, dst)
            dst.flush()
            os.fsync(dst.fileno())
        os.link(tmp, path)
        tmp.unlink()
    with path.open('rb') as f:
        stream(f)
    print('Verified collection', LENGTH, flush=True)
    return path, cached


def identifier(s):
    return hashlib.sha256(s.encode()).digest() if s else None


def inventory(lines, size):
    docs = {}
    tabs = empty = clipped = 0
    header = None
    for i, line in enumerate(lines):
        record = line.rstrip('\r\n')
        if i == 0 and record in ('pid\ttext', 'pid\tpassage'):
            header = record
            continue
        pid, sep, text = record.partition('\t')
        require(sep and pid.isascii() and pid.isdecimal() and pid not in docs, 'Document ID')
        tabs += int('\t' in text)
        text = text.strip()
        full = identifier(norm(text))
        empty += int(full is None)
        clipped += int(len(text) > 768)
        docs[pid] = (full, identifier(norm(text[:768])) if len(text) > 768 else full)
        if len(docs) % 500000 == 0:
            print('Scanned', len(docs), flush=True)
    require(len(docs) == size, 'Collection count')
    stats = dict(header=header, count=size, empty=empty, clipped=clipped, extra_tabs=tabs)
    for j, label in enumerate(('full', 'prefix')):
        h = Counter(row[j] for row in docs.values() if row[j] is not None)
        stats[label] = dict(keys=len(h), repeated=sum(v > 1 for v in h.values()),
                            largest=max(h.values(), default=0), excess=sum(h.values()) - len(h))
        del h
    return docs, stats


def collapsed(documents, row, j):
    labels = {}
    for p, g in row.items():
        key = documents[p][j]
        if key is not None:
            labels[key] = labels.get(key, 0) | (1 << g)
    groups = list(labels.values())
    return dict(mixed=any(m & (m - 1) for m in groups),
                primary=any(m & 1 and m & 12 for m in groups),
                fine=any(m & 4 and m & 8 for m in groups))


def population(rows, documents):
    bad = set()
    primary, triple = set(), set()
    tally = {'full': Counter(), 'prefix': Counter()}
    empty = 0
    for q, row in rows.items():
        grades = set(row.values())
        if 0 in grades and grades.intersection((2, 3)):
            primary.add(q)
        if grades.issuperset((0, 2, 3)):
            triple.add(q)
        require(all(p in documents for p in row), 'Missing judged passage')
        if any(None in documents[p] for p in row):
            bad.add(q)
            empty += 1
        for j, name in enumerate(('full', 'prefix')):
            result = collapsed(documents, row, j)
            tally[name].update(result)
            if result['mixed']:
                bad.add(q)
    return primary, triple, bad, dict(**tally, empty_topics=empty, affected=len(bad))


def summary(links, cohort):
    h = Counter(links.find(q) for q in cohort)
    return dict(groups=len(h), largest=max(h.values(), default=0),
                inverse=len(cohort) ** 2 / sum(n * n for n in h.values()) if h else None)


def analyze(rows, documents):
    primary, triple, bad, collisions = population(rows, documents)
    clean = triple - bad
    links = Links(rows)
    graph = {}
    for j, name in enumerate(('pid', 'full', 'prefix')):
        for q, row in rows.items():
            for p in row:
                key = p if j == 0 else documents[p][j - 1]
                if key is not None:
                    links.add(q, key)
        graph[name] = dict(primary=summary(links, primary), clean_triple=summary(links, clean),
                           total_keys=len(links.first))
        links.first.clear()
    ready = len(primary - bad) >= 100000 and len(clean) >= 40000
    ready &= graph['prefix']['clean_triple']['groups'] >= 5000
    return dict(primary=len(primary), triple=len(triple), clean_primary=len(primary - bad),
                clean_triple=len(clean), collisions=collisions, graph=graph, ready_for_overlap=ready)


def audit(out):
    rows, prior = source()
    path, cached = collection(out)
    with path.open(encoding='utf8', newline='\n') as f:
        docs, meta = inventory(f, 2303643)
    metrics = analyze(rows, docs)
    for name in ('primary', 'triple'):
        require(metrics[name] == prior['counts'][name]['normalized'], 'Parent support')
    pid = metrics['graph']['pid']
    groups = prior['primary_groups']
    require(pid['total_keys'] == prior['passages'] and pid['primary']['groups'] == groups['n'], 'PID groups')
    for name in ('largest', 'inverse'):
        require(pid['primary'][name] == groups[name], 'PID concentration')
    file = dict(sha256=COLLECTION, bytes=LENGTH, oid=COLLECTION, reused=cached)
    return dict(origins={'collection.tsv': file}, corpus=meta, parent=PARENT, **metrics)


def main(run, expected):
    require(re.fullmatch('u3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 6 and sha(encode(hashes)) == expected, 'Code pin')
    os.umask(0o077)
    with (ROOT / 'supply.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = ROOT / 'results' / run
        out.mkdir()
        try:
            start = time.time()
            clock = time.monotonic()
            try:
                with socket.create_connection(('100.116.110.26', 8008), timeout=2):
                    clearml_tcp = True
            except OSError:
                clearml_tcp = False
            base = dict(run=run, start=start, stage='L3.0u', package=expected, origin=BASE,
                        code=hashes, python=sys.version.split()[0], pid=os.getpid(),
                        cpu=list(os.sched_getaffinity(0)), clearml_tcp=clearml_tcp, offline=True)
            save(out / 'lock.json', base)
            data = audit(out)
            usage = resource.getrusage(resource.RUSAGE_SELF)
            data.update(base, elapsed=time.monotonic() - clock, maxrss_kib=usage.ru_maxrss,
                        cpu_seconds=usage.ru_utime + usage.ru_stime)
            receipt = save(out / 'receipt.json', data)
            save(out / 'done.json', dict(sha256=receipt))
            print('Done', run, receipt, flush=True)
        except Exception as exc:
            error = dict(failed=time.time(), error=type(exc).__name__,
                         message=str(exc) if type(exc) is ValueError and len(str(exc)) < 32 else '',
                         status=getattr(exc, 'code', None))
            save(out / 'failure.json', error)
            print('Failed', run, error, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main(*sys.argv[1:])
