"""One offline private TRAIN lexical cache on Rio; no scores or labels."""

from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time

import numpy as np
import scipy

import l3_lex_cache as cache
from l3_lex_work import N, guard, work
from l3_supply import require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_supply import FILES, validate
from l3_t2_text import COLLECTION, stream
from l3_term_witness_run import frequencies, verified


CODE = Path(__file__).resolve().parent
WITNESS = '09b8b01044ce4ed112e27e92a2d867a278b6de9e9ef81e5d03239a446b2073b6'
CENSUS = '2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62'


def ready(run):
    guard()
    require(not os.path.lexists(ROOT / 'logs' / (run + '.stop')), 'Stopped')


def census():
    # f3001 has an independent, larger package. Only use its receipt.
    root = ROOT / 'results/f3001'
    raw = (root / 'receipt.json').read_bytes()
    require(sha(raw) == CENSUS == json.loads((root / 'done.json').read_bytes())['sha256'],
            'Census receipt')
    data = json.loads(raw)
    require(data['run'] == 'f3001' and not (root / 'failure.json').exists(), 'Census')
    return data


def queries(probe, prior, pin):
    from l3_lex_coverage import select

    size, oid = FILES['queries.train.tsv']
    path = ROOT / 'cache/t2' / oid
    require(path.resolve() == path and validate(path.read_bytes(), size, oid) == pin, 'TRAIN')
    questions = select(path, 2048)
    require(cache.file_hash(path) == pin and sha(encode(list(questions))) == prior['order'], 'Order')
    parsed = [probe(s, True) for s in questions.values()]
    raw = [probe(s) for s in questions.values()]
    use = [i for i, terms in enumerate(parsed) if terms and parsed[(i + 1) % len(parsed)]]
    require(len(use) == prior['common'] == 2042, 'Eligibility')
    return {'PI': [parsed[i] for i in use], 'II': [raw[i] for i in use]}


def replay(postings, keys, rows, baseline):
    wanted = set().union(*rows['PI'], *rows['II'])
    df = cache.queried_df(postings, keys, wanted)
    stats = {k: work(v, df, postings.shape[0]) for k, v in rows.items()}
    require(all(stats[k] == baseline[k] for k in ('PI', 'II')), 'DF replay')
    return stats


def audit(run, out):
    from l3_lex_coverage import Probe, regex

    ready(run)
    witness = verified('y3001', WITNESS)
    prev = verified('w3001', witness['parent'])
    prior = verified('v3001', prev['parent'])
    require(regex.__version__ == prior['regex'], 'Parser environment')
    first = census()
    require(prev['replay'] and witness['df'] == prev['results']['II'], 'Work chain')
    require(prev['documents'] == N and prev['incidences']['icu'] == witness['incidences'],
            'Census count')
    lib = ROOT / 'tmp/v3001/probe.so'
    require(cache.file_hash(lib) == prior['build']['library'], 'Probe library')
    for name, digest in prior['build']['icu'].items():
        require(sha((Path('/usr/lib/x86_64-linux-gnu') / name).read_bytes()) == digest, 'ICU')
    probe = Probe(lib)
    control = b'foo foo bar'
    require(cache.terms(probe, control) == ['foo', 'foo', 'bar'], 'Repetition')
    require(frequencies(probe, control.decode()) == (Counter(foo=2, bar=1), 3), 'Witness')
    rows = queries(probe, prior, first['input_sha256']['queries.train.tsv'])
    expected = dict(rows=N, nnz=witness['incidences'], source=COLLECTION,
                    order=first['order']['documents'])
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.resolve() == path and first['input_sha256']['collection.tsv'] == COLLECTION,
            'Collection')
    with path.open('rb') as source:
        stream(source)
        source.seek(0)
        ready(run)
        start = time.process_time()

        def progress(i, nnz, width):
            elapsed = time.process_time() - start
            ready(run)
            print('Rows', i, 'nnz', nnz, 'width', width, 'CPU', round(elapsed, 2), flush=True)
            if i == 32768:
                require(elapsed * N <= 2050 * i, 'Projected scan CPU')

        matrix, lengths, keys, samples = cache.build(
            source, expected, lambda s: cache.terms(probe, s),
            lambda s: frequencies(probe, s), progress)
    ready(run)
    print('Writing CSC', flush=True)
    meta = cache.write(out, matrix, lengths, keys)
    del matrix, lengths, keys
    ready(run)
    print('Verifying private arrays', flush=True)
    postings, lengths, keys = cache.read(out, meta)
    cache.verify(postings, lengths, keys, meta['original'], samples)
    ready(run)
    stats = replay(postings, keys, rows, prev['results'])
    return dict(parent=WITNESS, census=CENSUS, inputs=expected, arrays=meta,
                tokens=int(lengths.sum(dtype=np.int64)), empty=int(np.count_nonzero(lengths == 0)),
                samples=len(samples), df=stats, numpy=np.__version__, scipy=scipy.__version__)


def main(run, expected):
    require(re.fullmatch('tf3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(sys.byteorder == 'little' and os.nice(0) >= 15, 'Platform')
    require(0 < resource.getrlimit(resource.RLIMIT_AS)[1] <= 12 * 2 ** 30, 'Address limit')
    require(0 < resource.getrlimit(resource.RLIMIT_CPU)[1] <= 2500, 'CPU limit')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 26 and sha(encode(hashes)) == expected, 'Code pin')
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
            require(not clearml_tcp, 'Review tracking mode')
            base = dict(run=run, start=start, stage='L3.0-TF', package=expected,
                        code=hashes, python=sys.version.split()[0], pid=os.getpid(),
                        cpu=list(os.sched_getaffinity(0)), clearml_tcp=clearml_tcp, offline=True)
            save(out / 'lock.json', base)
            data = audit(run, out)
            ready(run)
            require(hashes == {p.name: sha(p.read_bytes()) for p in CODE.iterdir()}, 'Code changed')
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
