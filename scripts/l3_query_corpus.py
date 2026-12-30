"""Reopen only an accepted L3.6 document stream for the frozen TRAIN plan.

The custodian holds both locks and supplies an independent guard and pins.
No raw FIT, tokenizer, device, query loader, grading or scheduler here.
"""

from io import BytesIO
import json
import os
from typing import NamedTuple

import numpy as np
from scipy.sparse import csc_matrix

import l3_accept_verify as evidence
import l3_query_frozen as frozen
import l3_query_ledgers as ledgers
import l3_train_terminal as corpus
from l3_dense_pilot import sync_dir
from l3_lex_cache import FILES
from l3_lex_score import Lexical
from l3_lex_verify import lengths_from_columns, raw
from l3_stream import Semantic
from l3_stream_audit import Fingerprint, verify
from l3_supply import require
from l3_supply_run import encode, save, sha


PACKAGE = '7836e28cc2100247b90cd3c7805b8962980e4f93af1dd11905601c778ed401d3'


class Proof(NamedTuple):
    run: str
    pins: tuple
    receipt: str
    exit_pin: str
    tx_wait: str
    ty_wait: str
    audit: str


def observe(root, run, proc):
    """Only the launching parent can record the outer wait, not a later poll."""
    evidence.limits(run)
    code = proc.wait()
    logs = root / 'logs'
    path = logs / (run + '.exit.json')
    pin = sha(raw(path)) if os.path.lexists(path) else None
    witness = dict(run=run, supervisor=proc.pid, returncode=code, exit_sha256=pin)
    mark = save(logs / (run + '.wait.json'), witness)
    sync_dir(logs)
    require(code == 0 and pin is not None, 'Supervisor did not finish')
    return mark


def _status(root, run, pin):
    data = raw(root / 'logs' / (run + '.exit.json'))
    require(sha(data) == pin, 'Exit changed')
    return json.loads(data)


def accepted(root, proof):
    """Recheck the document-only projection and independent wait evidence."""
    pins = list(proof.pins)
    audit = evidence.verified(root, proof.run, PACKAGE, pins, proof.receipt, proof.exit_pin)
    require(sha(encode(audit)) == proof.audit, 'Unapproved replay')
    end = _status(root, 'te3301', pins[1])['end']
    for run, pin, wait in ((pins[2], pins[4], proof.tx_wait),
                           (proof.run, proof.exit_pin, proof.ty_wait)):
        status = _status(root, run, pin)
        wanted = dict(run=run, supervisor=status['supervisor'], returncode=0, exit_sha256=pin)
        data = raw(root / 'logs' / (run + '.wait.json'))
        require(sha(data) == wait and data == encode(wanted) + b'\n', 'Wait evidence')
        require(end <= status['start'], 'Overlapping producers')
        end = status['end']
    return audit


def _stamps(results, guard):
    """Additional change veto, never an alternative to input authentication."""
    paths = [results / 'tf3001' / (k + '.npy') for k in FILES]
    for start in range(0, corpus.TOTAL, corpus.BLOCK):
        base = results / ('te3301' if start else 'td3301')
        paths.extend(base / f'rows-{start:07d}.{suffix}' for suffix in ('json', 'npz'))
    stamps = []
    for i, path in enumerate(paths):
        if i % 128 == 0:
            guard()
        require(path.resolve() == path and path.is_file(), 'Payload path')
        st = path.stat()
        stamps.append((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return stamps


def _semantic(results, full, audit, guard):
    original = Fingerprint()
    n = corpus.TOTAL

    def shards():
        total = fresh = reused = 0
        starts = range(0, n, corpus.BLOCK)
        for a, mark in zip(starts, full['manifests'], strict=True):
            guard()
            base = results / ('te3301' if a else 'td3301')
            size = min(n - a, corpus.BLOCK)
            side, ptr, keys, half = corpus.shard(base, a, size, mark)
            require(len(ptr) == size + 1 and len(keys) == side['postings'], 'Shard counts')
            original.update(np.diff(ptr), keys, half)
            total += side['bytes']
            fresh += side['fresh']
            reused += side['reused']
            yield a, ptr, keys, half
        require(total == full['bytes'] < 3 * 2 ** 30 and fresh == full['encoded']
                and reused == full['reused'] and original.n == full['docs'] == n
                and n - fresh - reused == audit['replay']['local_aliases'], 'Stream totals')

    index = Semantic(shards(), n, order=full['order'])
    require(encode(verify(index, original, guard)) == encode(audit['tiles']), 'Tile mismatch')
    return index


def _array(folder, name, spec, count):
    """Hash the very bytes retained by the scorer. No second open or live mapping."""
    dtype = np.dtype('V32' if name == 'keys' else '<i4')
    path = folder / (name + '.npy')
    size = spec['size']
    offset = size - count * dtype.itemsize
    require(0 < offset <= 65536 and path.stat().st_size == size, 'Array length')
    blob = raw(path)
    require(len(blob) == size and sha(blob) == spec['sha256'], 'Array identity')
    header = BytesIO(blob[:offset])
    require(np.lib.format.read_magic(header) == (1, 0), 'NPY version')
    shape, fortran, actual = np.lib.format.read_array_header_1_0(header)
    require(header.tell() == offset and shape == (count,) and not fortran
            and actual == dtype, 'Array type')
    return np.frombuffer(blob, dtype=dtype, offset=offset)


def _lexical(folder, full, guard):
    meta = corpus.lexical_terminal(folder, corpus.LEXICAL)
    spec, arrays = meta['inputs'], meta['arrays']
    stats = evidence.TF_COUNTS
    n, m, nnz = stats['rows'], stats['terms'], stats['postings']
    require(spec['source'] == full['corpus'] and spec['order'] == full['order']
            and spec['rows'] == full['docs'] == n and arrays['shape'] == [n, m]
            and spec['nnz'] == arrays['nnz'] == nnz and meta['empty'] == stats['empty'],
            'Lexical lineage')
    counts = dict(keys=m, lengths=n, indptr=m + 1, indices=nnz, data=nnz)
    values = {}
    for name, count in counts.items():
        guard()
        values[name] = _array(folder, name, arrays['files'][name], count)
    ptr, ids, tf = (values[k] for k in ('indptr', 'indices', 'data'))
    require(ptr[0] == 0 and ptr[-1] == nnz and np.all(ptr[1:] > ptr[:-1])
            and ids.min() >= 0 and ids.max() < n and tf.min() > 0, 'CSC bounds')
    post = csc_matrix((tf, ids, ptr), shape=(n, m), copy=False)
    lengths, keys = values['lengths'], values['keys']
    require(sha(keys) == arrays['key_sha'] and post.has_canonical_format
            and all(not x.flags.writeable for x in (post.data, post.indices, post.indptr)),
            'CSC snapshot')
    guard()
    require(lengths_from_columns(post, lengths) == (meta['tokens'], meta['empty']), 'TF totals')
    lex = Lexical(post, lengths, keys)
    for x in (lex.order, lex.sorted_keys, lex.norm):
        x.flags.writeable = False
    return lex


def produce(root, proof, expected, study, roles, bank, reference, stream, guard,
            *, calibration, accepted_pin, inputs, seal, parents, encoders):
    """Use the exact accepted audit to reconstruct the caller's frozen plan."""
    guard()
    audit = accepted(root, proof)
    plan = frozen.plan(calibration, accepted=accepted_pin, inputs=inputs, seal=seal,
                       order=audit['order'], parents=parents, sparse=audit, study=study,
                       roles=roles, encoders=encoders, bank=bank)
    require(plan.digest() == expected, 'Frozen plan')
    results = root / 'results'
    before = _stamps(results, guard)
    full = corpus.terminal(root, 'te3301', *proof.pins[:2])
    index = _semantic(results, full, audit, guard)
    guard()
    lexical = _lexical(results / 'tf3001', full, guard)
    guard()
    output = ledgers.produce(plan, expected, study, roles, bank, index, lexical,
                             reference, stream, guard)
    guard()
    accepted(root, proof)
    require(before == _stamps(results, guard), 'Producer changed')
    guard()
    return output
