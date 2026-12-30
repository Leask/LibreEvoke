"""T2Ranking TRAIN-only supervision census. No text or IDs in the report."""

from collections import Counter, defaultdict
import fcntl
import hashlib
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time
import urllib.request

from l3_supply import Links, norm, require
from l3_supply_run import Redirect, ROOT, encode, save, sha


CODE = Path(__file__).resolve().parent
BASE = ('https://huggingface.co/datasets/THUIR/T2Ranking/resolve/'
        '2a369a430a70979223f1b9a41b1919774d46b432/data/')
FILES = {
    'queries.train.tsv': (10210389, '875283a41ca1e847aa5b90578a63c9aa395c9e0d'),
    'qrels.train.tsv': (29881875, '5da21371d1f2fa2700bc74a4fdc69b2389b5f304e864a42ac2fe555cad87c77e'),
}


def read_topics(lines):
    questions = {}
    for line in lines:
        q, text = line.rstrip('\r\n').split('\t', 1)
        text = norm(text)
        require(q and norm(q) == q and q not in questions and text, 'Bad query')
        questions[q] = text
    return questions


def read_labels(questions, lines):
    rows, grades = defaultdict(dict), Counter()
    for line in lines:
        cols = line.split()
        require(len(cols) == 4, 'Expected TREC judgments')
        q, _, p, grade = cols
        require(q in questions and p not in rows[q] and grade in ('0', '1', '2', '3'), 'Bad judgment')
        rows[q][p] = int(grade)
        grades[grade] += 1
    return rows, grades


def grouped(questions, rows):
    texts = defaultdict(list)
    for q, text in questions.items():
        texts[text].append(q)
    links = Links(texts)
    conflicts = set()
    for text, qids in texts.items():
        local = {}
        for q in qids:
            for p, grade in rows.get(q, {}).items():
                if grade != local.setdefault(p, grade):
                    conflicts.add(text)
                links.add(text, p)
    return links.components(), len(links.first), conflicts


def opposition(row):
    grades = Counter(row.values())
    a, b, c, d = (grades[i] for i in range(4))
    return dict(primary=a * (c + d), strong=a * d, fine=c * d, topical=b * (c + d),
                triple=int(bool(a and c and d)))


def inventory(questions, rows, grades):
    components, passages, conflicts = grouped(questions, rows)
    raw, eligible, comparisons = Counter(), Counter(), Counter()
    distinct = {key: set() for key in opposition({})}
    for q, row in rows.items():
        text = questions[q]
        for name, pairs in opposition(row).items():
            if not pairs:
                continue
            raw[name] += 1
            if text not in conflicts:
                eligible[name] += 1
                comparisons[name] += pairs
                distinct[name].add(text)
    primary = distinct['primary']
    weights = Counter(components[t] for t in primary)
    fine = {components[t] for t in distinct['fine']}
    combined = {components[t] for t in distinct['triple']}
    n = len(primary)
    counts = {k: dict(raw_qids=raw[k], eligible_qids=eligible[k], normalized=len(v),
                      **({} if k == 'triple' else dict(pairs=comparisons[k])))
              for k, v in distinct.items()}
    require(combined <= weights.keys() & fine, 'Triple coverage')
    require(sum(grades.values()) == sum(map(len, rows.values())), 'Grade totals')
    return dict(questions=len(questions), missing=len(questions) - len(rows),
                judgments=sum(grades.values()), grades=dict(grades), passages=passages,
                normalized=len(components), conflicting_texts=len(conflicts), counts=counts,
                primary_groups=dict(n=len(weights), largest=max(weights.values(), default=0),
                                    with_fine=len(weights.keys() & fine), with_triple=len(combined),
                                    inverse=n ** 2 / sum(x * x for x in weights.values()) if n else None),
                eligible_for_document_audit=n >= 100000)


def validate(raw, size, oid):
    require(len(raw) == size, 'Source length')
    digest = sha(raw)
    if len(oid) == 40:
        blob = hashlib.sha1(f'blob {size}\0'.encode(), usedforsecurity=False)
        blob.update(raw)
        require(blob.hexdigest() == oid, 'Git blob identity')
    else:
        require(digest == oid, 'LFS identity')
    return digest


def acquire(folder, name):
    size, oid = FILES[name]
    path = folder / oid
    require(not path.is_symlink(), 'Cache link')
    cached = path.exists()
    if not cached:
        source = urllib.request.build_opener(Redirect())
        with source.open(BASE + name, timeout=90) as f:
            require(f.status == 200 and f.url.startswith('https://'), 'HTTP')
            raw = f.read(size + 1)
        validate(raw, size, oid)
        with path.open('xb') as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
    with path.open('rb') as f:
        digest = validate(f.read(size + 1), size, oid)
    return path, dict(oid=oid, bytes=size, sha256=digest, reused=cached)


def body(stream, header):
    lines = iter(stream)
    require(next(lines, '').rstrip('\r\n') == header, 'Unexpected header')
    return lines


def audit():
    cache = ROOT / 'cache/t2'
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(cache.resolve() == cache, 'Cache location')
    paths, origins = {}, {}
    for name in FILES:
        paths[name], origins[name] = acquire(cache, name)
        print('Verified', name, flush=True)
    with paths['queries.train.tsv'].open(encoding='utf8') as src:
        questions = read_topics(body(src, 'qid\ttext'))
    require(len(questions) == 258042, 'Topic count')
    with paths['qrels.train.tsv'].open(encoding='utf8') as src:
        rows, grades = read_labels(questions, body(src, 'qid\t-\tpid\trel'))
    require(sum(grades.values()) == 1613421, 'Judgment count')
    return dict(origins=origins, **inventory(questions, rows, grades))


def main(run, expected):
    require(re.fullmatch('t3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 5 and sha(encode(hashes)) == expected, 'Code pin')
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
            base = dict(run=run, start=start, stage='L3.0t', package=expected, origin=BASE,
                        code=hashes, python=sys.version.split()[0], pid=os.getpid(),
                        cpu=list(os.sched_getaffinity(0)), clearml_tcp=clearml_tcp, offline=True)
            save(out / 'lock.json', base)
            data = audit()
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
