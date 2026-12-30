"""Read a completed TF cache only under a separately accepted receipt pin."""

import json
import os
import re

import numpy as np

import l3_lex_cache as cache
from l3_supply import require
from l3_supply_run import encode, sha


def raw(path):
    require(path.resolve() == path and path.is_file(), 'File path')
    return path.read_bytes()


def terminal(folder, digest):
    """The caller verifies process exit/lock release before first admission."""
    run = folder.name
    require(re.fullmatch(r'tf3[0-9]{3}', run) and folder.parent.name == 'results', 'TF run')
    logs = folder.parent.parent / 'logs'
    expected = {k + '.npy' for k in cache.FILES} | {'lock.json', 'receipt.json', 'done.json'}
    require({p.name for p in folder.iterdir()} == expected
            and not os.path.lexists(logs / (run + '.stop')), 'Incomplete cache')
    receipt = raw(folder / 'receipt.json')
    require(sha(receipt) == digest
            and json.loads(raw(folder / 'done.json')) == {'sha256': digest}, 'Receipt')
    meta = json.loads(receipt)
    lock = json.loads(raw(folder / 'lock.json'))
    require(lock['run'] == run and lock['stage'] == 'L3.0-TF'
            and all(meta[k] == v for k, v in lock.items())
            and sha(encode(meta['code'])) == meta['package'], 'Producer')
    log = raw(logs / (run + '.log'))
    lines = log.decode('ascii').splitlines()
    status = json.loads(raw(logs / (run + '.exit.json')))
    start = json.loads(lines[0])
    require(status['code'] == 0 and status['log_sha256'] == sha(log)
            and all(status[k] == v for k, v in start.items())
            and start['run'] == run and start['sha256'] == meta['package']
            and [start['cpu']] == meta['cpu']
            and lines[-2:] == [f'Done {run} {digest}', 'Exit 0'], 'Supervisor')
    require(start['start'] <= meta['start'] < status['end']
            and 0 < status['end'] - start['start'] <= start['timeout'] <= 3600
            and 0 < meta['elapsed'] <= 3600 and 0 < meta['cpu_seconds'] <= 2500
            and 0 < meta['maxrss_kib'] <= 12 * 2 ** 20, 'Budget')
    return meta


def lengths_from_columns(post, lengths, *, block=2 ** 20):
    """Check all rows without using the writer's CSR conversion or reductions."""
    require(type(block) is int and block > 0 and post.nnz <= cache.MAX
            and post.dtype == np.int32, 'Counter range')
    totals = np.zeros(post.shape[0], dtype=np.int64)
    for start in range(0, post.nnz, block):
        span = slice(start, start + block)
        # The same row can occur in many adjacent columns of this block.
        np.add.at(totals, post.indices[span], post.data[span])
    require(np.array_equal(totals, lengths), 'Per-row token count')
    return int(totals.sum()), int(np.count_nonzero(totals == 0))


def load(folder, digest, *, source, order):
    """Return verified immutable arrays in the consumer's exact PID order."""
    meta = terminal(folder, digest)
    spec = meta['inputs']
    require(spec['source'] == source and spec['order'] == order, 'Corpus binding')
    post, lengths, keys = cache.read(folder, meta['arrays'])
    require(post.shape[0] == spec['rows'] and post.nnz == spec['nnz'], 'TF dimensions')
    require(lengths_from_columns(post, lengths) == (meta['tokens'], meta['empty']), 'Totals')
    require(not any(v.flags.writeable for v in
                    (post.data, post.indices, post.indptr, lengths, keys)), 'Mutable arrays')
    return post, lengths, keys


def corpus_order(path, expected):
    """Rebind the ascending T2 source IDs without retokenizing the corpus."""
    import hashlib

    require(path.resolve() == path, 'Source path')
    body = hashlib.sha256()
    order = hashlib.sha256()
    previous = -1
    count = 0
    with path.open('rb') as stream:
        header = next(stream, b'')
        require(header.rstrip(b'\r\n') == b'pid\ttext', 'Corpus header')
        body.update(header)
        for count, raw_line in enumerate(stream, 1):
            body.update(raw_line)
            pid, sep, _ = raw_line.partition(b'\t')
            require(sep and pid.isdigit() and int(pid) > previous, 'Ascending PIDs')
            previous = int(pid)
            order.update(pid + b'\0')
    require(count == expected['rows'] and body.hexdigest() == expected['source']
            and order.hexdigest() == expected['order'], 'Source identity')
    return order.hexdigest()


def lookup_work(index, rows):
    """Use the consumer's hashed lookup, never the producer's vocabulary scan."""
    from collections import Counter
    from l3_lex_work import work

    sizes = np.diff(index.post.indptr)
    matched = {}
    df = Counter()
    for term in set().union(*rows['PI'], *rows['II']):
        column = index.columns([term])
        if len(column):
            matched[term] = int(column[0])
            df[term] = int(sizes[column[0]])
    require(len(set(matched.values())) == len(matched), 'Column collision')
    for arm in ('PI', 'II'):
        for row in rows[arm]:
            actual = index.columns(row).tolist()
            require(actual == sorted(matched[t] for t in row if t in matched), 'Set lookup')
    return {k: work(rows[k], df, index.post.shape[0]) for k in ('PI', 'II')}


def verify(digest):
    """Check TF content after external process, package and log verification."""
    from l3_lex_cache_run import CENSUS, WITNESS, census, queries, verified
    from l3_lex_coverage import Probe, regex
    from l3_lex_score import Lexical
    from l3_supply_run import ROOT
    from l3_t2_text import COLLECTION

    folder = ROOT / 'results/tf3001'
    meta = terminal(folder, digest)
    first = census()
    witness = verified('y3001', WITNESS)
    baseline = verified('w3001', witness['parent'])
    prior = verified('v3001', baseline['parent'])
    require(meta['parent'] == WITNESS and meta['census'] == CENSUS
            and meta['samples'] == 58 and meta['inputs']['nnz'] == baseline['incidences']['icu']
            and meta['inputs']['rows'] == baseline['documents'], 'Lineage')
    order = corpus_order(ROOT / 'cache/t2' / COLLECTION, meta['inputs'])
    require(order == first['order']['documents'], 'PID order')
    arrays = load(folder, digest, source=COLLECTION, order=order)
    index = Lexical(*arrays)
    lib = ROOT / 'tmp/v3001/probe.so'
    require(cache.file_hash(lib) == prior['build']['library']
            and regex.__version__ == prior['regex'], 'Query environment')
    rows = queries(Probe(lib), prior, first['input_sha256']['queries.train.tsv'])
    stats = lookup_work(index, rows)
    require(stats == meta['df'] and stats['II'] == witness['df']
            and all(v == baseline['results'][k] for k, v in stats.items()), 'Work replay')
    return dict(run=folder.name, receipt=digest, documents=index.post.shape[0],
                columns=index.post.shape[1], nnz=index.post.nnz, order=order,
                tokens=meta['tokens'], empty=meta['empty'], df=stats)
