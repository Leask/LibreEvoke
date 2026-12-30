"""Count real lexical list lengths. No scores, selection, pruning or GPU."""

from collections import Counter
import fcntl
import json
from math import ceil
import os
from pathlib import Path
import re
import resource
import shutil
import socket
from statistics import median
import sys
import time

from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_text import COLLECTION


CODE = Path(__file__).resolve().parent
PARENT = '331e4a89699c166b8da42b901466345b498684e6b0c4f6a4f28dd75f6095c1a9'
N = 2303643


def work(rows, df, n):
    frequency = Counter(k for row in rows for k in row)
    require(all(0 <= df[t] <= n for t in frequency), 'DF range')
    cost = {k: f * df[k] for k, f in frequency.items()}
    totals = sorted(sum(df[t] for t in row) for row in rows)
    total = sum(totals)
    require(total == sum(cost.values()), 'Topic vs key identity')
    shares = {}
    for percent in (1, 10, 50):
        heavy = [k for k in cost if df[k] * 100 >= percent * n]
        mass = sum(cost[k] for k in heavy)
        shares[str(percent)] = dict(keys=len(heavy), work=mass, fraction=mass / total if total else None)
    top = ceil(len(cost) / 100)
    head = sum(sorted(cost.values(), reverse=True)[:top])
    return dict(n=len(totals), zero=totals.count(0), requested=len(cost), present=sum(v > 0 for v in cost.values()),
                total=total, mean=total / len(totals), median=median(totals),
                p95=totals[(len(totals) * 95 + 99) // 100 - 1], heavy=shares,
                head=dict(keys=top, work=head, fraction=head / total if total else None))


def estimate(results):
    a, b = results['PI'], results['II']
    return (b['mean'] > a['mean'] and b['p95'] > a['p95']
            and b['heavy']['10']['work'] * 2 >= b['total'])


def replay(prior, qs, docs, labels, terms, probe):
    ids = list(qs)
    require(sha(encode(ids)) == prior['order'], 'Query order')
    raw = [probe(qs[q], True) for q in ids]
    ix = [i for i, v in enumerate(raw) if v and raw[(i + 1) % len(ids)]]
    require(len(ix) == prior['common'] == 2042, 'Common topics')
    chosen = [ids[i] for i in ix]
    target = {q: [p for p, g in labels[q].items() if g >= 2] for q in chosen}
    require(sum(bool(v) for v in target.values()) == prior['positive'], 'Positive topics')
    counts = Counter(g for q in chosen for g in set(labels[q].values()))
    require({str(g): c for g, c in counts.items()} == prior['grades'], 'Grade topics')
    result = {}
    for arm, query, document in [('PI', raw, probe), ('II', list(map(probe, qs.values())), probe),
                                 ('RR', list(map(terms, qs.values())), terms)]:
        doc = {p: document(docs[p]) for row in target.values() for p in row}
        expected = prior['results'][arm]
        for offset, field in enumerate(('hit', 'placebo')):
            hits = sum(any(doc[p] & query[(i + offset) % len(ids)] for p in target[ids[i]]) for i in ix)
            require(hits == expected[field], 'Grade hit replay')
        result[arm] = [query[i] for i in ix]
        require(sum(map(len, result[arm])) == expected['query_keys'], 'Query key count')
    return result


def guard():
    memory = next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    require(int(memory.split()[1]) >= 16 * 2 ** 20 and shutil.disk_usage(ROOT).free >= 16 * 2 ** 30,
            'Resource headroom')


def scan(rows, terms, probe):
    old = set().union(*rows['RR'])
    icu = set().union(*rows['PI'], *rows['II'])
    r, u = Counter(), Counter()
    mass_r = mass_u = 0
    start = time.process_time()
    checkpoints = {}
    with (ROOT / 'cache/t2' / COLLECTION).open('rb') as f:
        require(next(f).rstrip(b'\r\n') == b'pid\ttext', 'Collection header')
        for i, line in enumerate(f, 1):
            text = line.split(b'\t', 1)[1].rstrip(b'\r\n').decode()
            a, b = terms(text), probe(text)
            mass_r += len(a)
            mass_u += len(b)
            r.update(a & old)
            u.update(b & icu)
            if i == 32768 or i % 100000 == 0 or i == N:
                cpu = time.process_time() - start
                guard()
                checkpoints[i] = cpu
                print('Scanned', i, 'CPU', round(cpu, 2), flush=True)
                if i == 32768:
                    require(cpu * N <= 2600 * i, 'Projected CPU budget')
    require(i == N, 'Collection size')
    results = {k: work(v, r if k == 'RR' else u, i) for k, v in rows.items()}
    return dict(scan_cpu=checkpoints, documents=i, incidences=dict(regex=mass_r, icu=mass_u),
                results=results, flag=estimate(results))


def audit():
    from l3_lex_coverage import Probe, load, prior, regex

    guard()
    folder = ROOT / 'results/v3001'
    raw = (folder / 'receipt.json').read_bytes()
    require(sha(raw) == PARENT == json.loads((folder / 'done.json').read_bytes())['sha256'], 'Parent')
    parent = json.loads(raw)
    lib = Path(os.environ['L3_PROBE'])
    require(parent['build'] == json.loads(os.environ['L3_PROBE_BUILD']), 'Build')
    require(sha(lib.read_bytes()) == parent['build']['library'] and regex.__version__ == parent['regex'],
            'Library identity')
    probe = Probe(lib)
    rows = replay(parent, *load(2048), prior, probe)
    print('Independent hit replay passed', flush=True)
    return dict(parent=PARENT, replay=True, **scan(rows, prior, probe))


def main(run, expected):
    require(re.fullmatch('w3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 18 and sha(encode(hashes)) == expected, 'Code pin')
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
            base = dict(run=run, start=start, stage='L3.0w', package=expected,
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
