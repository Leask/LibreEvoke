"""Exact full and clipped TRAIN duplicate checks. No model invocation."""

import fcntl
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time

from l3_passage import Apply, decision, join, normalized, rebuild
from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_graph import summaries
from l3_t2_graph_run import guard
from l3_t2_supply import FILES, body, read_topics
from l3_t2_text import COLLECTION, inventory, population, source, stream


CODE = Path(__file__).resolve().parent
PARENT = '3ddc5fb05ca68a9ab589901aaa0ada1ab3b61e2ac9c02aaf37dfef3010ccc4ba'
VIEWS = ('full', 'prefix')
PILOT = 32768
GIB = 2 ** 30


def cpu(kind):
    u = resource.getrusage(kind)
    return u.ru_utime + u.ru_stime


def combined():
    return cpu(resource.RUSAGE_SELF) + cpu(resource.RUSAGE_CHILDREN)


def budget():
    child_cpu = cpu(resource.RUSAGE_CHILDREN)
    require(combined() < 2398, 'Budget')
    resource.setrlimit(resource.RLIMIT_CPU, (int(2399 - child_cpu), 2400))


def command(binary, pilot=False):
    budget()
    guard()
    cap = GIB // 2 - 1 if pilot else 8 * GIB
    return ['prlimit', '--as=' + str(cap), '--cpu=' + str(int(2399 - combined())), '--', binary]


def inputs(hashes):
    folder = ROOT / 'results/x3001'
    raw = (folder / 'receipt.json').read_bytes()
    require(sha(raw) == PARENT == json.loads((folder / 'done.json').read_bytes())['sha256']
            and not (folder / 'failure.json').exists(), 'Parent pin')
    ref = json.loads(raw)
    require(ref['code'].items() <= hashes.items(), 'Graph pin')
    rows, prior = source()
    origins = {k: v['sha256'] for k, v in prior['origins'].items()}
    require({**origins, 'collection.tsv': COLLECTION} == ref['input_sha256'], 'Source pins')
    cache = ROOT / 'cache/t2'
    with (cache / FILES['queries.train.tsv'][1]).open(encoding='utf8') as f:
        queries = read_topics(body(f, 'qid\ttext'))
    require(rows.keys() == queries.keys() and len(set(queries.values())) == len(rows) == 258042, 'Topics')
    path = cache / COLLECTION
    require(path.resolve() == path, 'Input path')
    with path.open('rb') as f:
        stream(f)
    with path.open(encoding='utf8', newline='\n') as f:
        docs, _ = inventory(f, 2303643)
    primary, triple, bad, _ = population(rows, docs)
    groups = dict(primary=primary, clean_triple=triple - bad)
    require(len(primary) == 140058 and len(groups['clean_triple']) == 56789, 'Cohorts')
    links, owners, extra = rebuild(rows, queries, docs, groups, ref)
    pids = [p for p in docs if p in owners]
    require(len(pids) == len(owners) == 1554600, 'TRAIN coverage')
    return rows, path, pids, owners, extra, links, groups, ref['input_sha256']


def audit(binary, hashes):
    guard()
    rows, path, ids, owners, extra, links, groups, origins = inputs(hashes)
    before = previous = summaries(links, groups)
    print('Replayed x3001', flush=True)
    sample = ids[:PILOT]
    pilot = {}
    for view in VIEWS:
        result = join(command(binary, True), PILOT, normalized(path, sample, view), lambda i, j: None, 384)
        budget()
        print('Pilot', view, result, flush=True)
        require(result['child_peak_kib'] < 512 * 1024, 'Pilot memory')
        require(result['pairs'] <= 100000, 'Pilot pairs')
        pilot[view] = result
    projection = sum(x['cpu_seconds'] for x in pilot.values()) * len(ids) / PILOT
    print('Pilot CPU projection', round(projection, 2), flush=True)
    require(projection <= 1500, 'Projection')
    views = {}
    for view in VIEWS:
        edge = Apply(rows, ids, owners, extra, links)
        result = join(command(binary), len(ids), normalized(path, ids, view), edge)
        budget()
        stage = summaries(links, groups)
        decision(previous, stage, len(groups['clean_triple']))
        status = decision(before, stage, len(groups['clean_triple']))
        views[view] = dict(**result, stages=stage, joined=edge.joined, near_grades=edge.result(), **status)
        previous = stage
        print('Completed', view, 'CPU', round(combined(), 2), flush=True)
    with path.open('rb') as f:
        stream(f)
    return dict(parent=PARENT, input_sha256=origins, before=before, pilot=pilot,
                projection=projection, views=views)


def main(run, expected, native):
    require(re.fullmatch('z3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 13 and sha(encode(hashes)) == expected, 'Code pin')
    binary = ROOT / 'tmp' / run / 'passages'
    require(binary.resolve() == binary and sha(binary.read_bytes()) == native, 'Binary pin')
    resource.setrlimit(resource.RLIMIT_AS, (3 * GIB, 8 * GIB))
    budget()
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
            base = dict(run=run, start=start, stage='L3.0z', native=native, package=expected,
                        code=hashes, python=sys.version.split()[0], pid=os.getpid(),
                        cpu=list(os.sched_getaffinity(0)), clearml_tcp=clearml_tcp, offline=True)
            save(out / 'lock.json', base)
            data = audit(binary, hashes)
            require(sha(binary.read_bytes()) == native, 'Binary changed')
            require(combined() <= 2400 and time.monotonic() - clock < 3000, 'Budget')
            usage = resource.getrusage(resource.RUSAGE_SELF)
            data.update(base, elapsed=time.monotonic() - clock, maxrss_kib=usage.ru_maxrss,
                        cpu_seconds=combined(), child_seconds=cpu(resource.RUSAGE_CHILDREN))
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
