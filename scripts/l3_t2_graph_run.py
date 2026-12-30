"""Replay T2Ranking TRAIN identity controls before auditing graph structure."""

import fcntl
import json
import os
from pathlib import Path
import re
import resource
import shutil
import socket
import sys
import time

from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_graph import analyze
from l3_t2_supply import FILES, body, read_topics
from l3_t2_text import COLLECTION, inventory, population, source, stream


CODE = Path(__file__).resolve().parent
PARENT = 'ed4f195df32603a5aa9dd4270108c446a75020ed7eed757467b4486ad860bb1f'


def reconcile(prior, data):
    for step in ('pid', 'full', 'prefix'):
        for name in ('primary', 'clean_triple'):
            prev = prior['graph'][step][name]
            row = data['stages'][step][name]
            require(row['largest'] == prev['largest'] and row['groups'] == prev['groups']
                    and prior[name] ** 2 / row['squares'] == prev['inverse'], 'Prior components')
    for name, squares, singles, second in [('primary', 331420180, 98038, 187),
                                           ('clean_triple', 74623999, 41270, 77)]:
        row = data['stages']['prefix'][name]
        require(row['squares'] == squares and row['singles'] >= singles
                and row['second'] <= second, 'Concentration bounds')
    require(data['hub']['targets'] == 8517, 'PID component')


def guard():
    mem = next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    require(int(mem.split()[1]) >= 16 * 2 ** 20 and shutil.disk_usage(ROOT).free >= 16 * 2 ** 30,
            'Resource headroom')


def audit():
    guard()
    folder = ROOT / 'results/u3001'
    raw = (folder / 'receipt.json').read_bytes()
    require(not (folder / 'failure.json').exists(), 'Parent failure')
    require(sha(raw) == PARENT == json.loads((folder / 'done.json').read_bytes())['sha256'], 'Parent pin')
    prior = json.loads(raw)
    require(prior['ready_for_overlap'], 'Prior gate')
    rows, source_doc = source()
    cache = ROOT / 'cache/t2'
    with (cache / FILES['queries.train.tsv'][1]).open(encoding='utf8') as f:
        queries = read_topics(body(f, 'qid\ttext'))
    require(rows.keys() == queries.keys() and len(set(queries.values())) == len(rows), 'Unique topics')
    path = cache / COLLECTION
    require(path.resolve() == path, 'Cache link')
    with path.open('rb') as f:
        stream(f)
    with path.open(encoding='utf8', newline='\n') as f:
        docs, meta = inventory(f, 2303643)
    require(meta == prior['corpus'], 'Corpus replay')
    primary, triple, bad, collisions = population(rows, docs)
    require(collisions == prior['collisions'] and len(triple) == prior['triple']
            and len(primary) == prior['primary'] and len(primary - bad) == prior['clean_primary']
            and len(triple - bad) == prior['clean_triple'], 'Population replay')
    print('Population passed', flush=True)
    guard()
    data = analyze(rows, docs, queries, primary, triple, bad)
    reconcile(prior, data)
    origins = {**source_doc['origins'], **prior['origins']}
    return dict(parent=PARENT, input_sha256={k: v['sha256'] for k, v in origins.items()}, **data)


def main(run, expected):
    require(re.fullmatch('x3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 8 and sha(encode(hashes)) == expected, 'Code pin')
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
            base = dict(run=run, start=start, stage='L3.0x', package=expected,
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
