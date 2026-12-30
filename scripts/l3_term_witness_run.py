"""One private pass to separate high-DF cost and lexical preference signs."""

from collections import Counter
import ctypes as ct
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time

from l3_lex_work import guard
from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_text import COLLECTION
from l3_term_witness import costs, report


CODE = Path(__file__).resolve().parent
PARENT = '7e6ed45e7c20d6765747e63cf7bc01d4d92eb917f03fa342ab02ff2bb453d504'


def verified(run, pin):
    base = ROOT / 'results' / run
    raw = (base / 'receipt.json').read_bytes()
    require(not (base / 'failure.json').exists(), 'Parent error')
    require(pin == sha(raw) == json.loads((base / 'done.json').read_bytes())['sha256'], 'Chain')
    data = json.loads(raw)
    require(data['run'] == run, 'Parent')
    for name, digest in data['code'].items():
        require(sha((CODE / name).read_bytes()) == digest, 'Changed source')
    return data


def frequencies(probe, text):
    raw = text.encode()
    require(b'\0' not in raw, 'Embedded NUL')
    buf = ct.create_string_buffer(16 * len(raw) + 128)
    size = probe.fun(raw, 0, buf, len(buf))
    require(0 <= size <= len(buf), 'Tokenization')
    if size:
        require(buf.raw[size - 1] == 0, 'Term boundary')
        tokens = buf.raw[:size - 1].decode().split('\0')
    else:
        tokens = []
    table = Counter(tokens)
    require(set(table) == probe(text), 'Distinct terms')
    return table, len(tokens)


def inputs(probe, prior):
    from l3_lex_coverage import load

    questions, docs, grades = load(2048)
    require(sha(encode(list(questions))) == prior['order'], 'Order')
    parsed = {q: probe(s, True) for q, s in questions.items()}
    keys = {q: probe(s) for q, s in questions.items()}
    order = list(questions)
    examples = [(keys[q], keys[w], grades[q]) for q, w in zip(order, order[1:] + order[:1], strict=True)
                if parsed[q] and parsed[w]]
    require(len(examples) == prior['common'] == 2042, 'Sample')
    docs = {p: frequencies(probe, s) for p, s in docs.items()}
    require(len(docs) == prior['documents'], 'Judgments')
    for i, field in enumerate(('hit', 'placebo')):
        hits = sum(any(grade >= 2 and not row[i].isdisjoint(docs[p][0])
                       for p, grade in row[2].items()) for row in examples)
        require(hits == prior['results']['II'][field], 'Control')
    return examples, docs


def census(probe, examples, n):
    requested = {t for row in examples for terms in row[:2] for t in terms}
    df = Counter()
    total = 0
    start = time.process_time()
    with (ROOT / 'cache/t2' / COLLECTION).open('rb') as f:
        require(next(f).rstrip(b'\r\n') == b'pid\ttext', 'Header')
        for i, line in enumerate(f, 1):
            keys = probe(line.split(b'\t', 1)[1].rstrip(b'\r\n').decode())
            total += len(keys)
            for key in requested.intersection(keys):
                df[key] += 1
            if i == 32768 or i % 250000 == 0 or i == n:
                seconds = time.process_time() - start
                guard()
                print('Scanned', i, 'CPU', round(seconds, 2), flush=True)
                if i == 32768:
                    require(seconds * n <= 1700 * i, 'Projected CPU')
    require(i == n, 'Document count')
    return df, total


def audit():
    from l3_lex_coverage import Probe

    guard()
    prev = verified('w3001', PARENT)
    require(prev['flag'] and prev['replay'], 'Cost gate')
    prior = verified('v3001', prev['parent'])
    lib = ROOT / 'tmp/v3001/probe.so'
    require(lib.resolve() == lib and sha(lib.read_bytes()) == prior['build']['library'], 'Probe')
    for name, digest in prior['build']['icu'].items():
        require(sha((Path('/usr/lib/x86_64-linux-gnu') / name).read_bytes()) == digest, 'ICU')
    probe = Probe(lib)
    require(frequencies(probe, 'foo foo bar')[0] == {'foo': 2, 'bar': 1}, 'Repeated terms')
    examples, docs = inputs(probe, prior)
    print('Inputs and sign probe passed', flush=True)
    df, total = census(probe, examples, prev['documents'])
    stats = costs(examples, df, prev['documents'])
    require(total == prev['incidences']['icu'] and stats == prev['results']['II'], 'DF replay')
    results = report(examples, docs, df, prev['documents'])
    return dict(parent=PARENT, df=stats, incidences=total, results=results)


def main(run, expected):
    require(re.fullmatch('y3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 22 and sha(encode(hashes)) == expected, 'Code pin')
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
            base = dict(run=run, start=start, stage='L3.0y', package=expected,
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
                         message=str(exc) if type(exc) is ValueError and len(str(exc)) < 32 else '')
            save(out / 'failure.json', error)
            print('Failed', run, error, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main(*sys.argv[1:])
