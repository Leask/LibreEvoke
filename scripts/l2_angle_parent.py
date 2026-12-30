"""Read verified parent artifacts, never start or replace a parent job."""

import os
from pathlib import Path
import select

import numpy as np

from l1_encode import check, digest
from l2_dense import blend, cosine
from l2_probe_run import read, BUDGET
import l2_screen as base

DENSE = base.ROOT / 'results/w01'
CONTROL = base.ROOT / 'results/c01'
DLOCK = 'db7a53d7c78f0adf65ad1d22d1d90a68d89e7cfa67c075687822c9a74773f1b1'
C_SHA = 'b75a156e58f9f6a52821c6a6780946d262abf3f43f3ae4d675507cd313f65420'


def wait_parent(pid, timeout=2700):
    if pid is not None:
        fd = os.pidfd_open(pid)
        try:
            cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            script = base.ROOT / 'code/w01/l2_dense_run.py'
            check(cmd[-2:] == [bytes(script), b'w01'], 'Unexpected parent PID')
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            print('Waiting for verified w01 PID', pid, flush=True)
            check(any(e & select.POLLIN for _, e in poll.poll(timeout * 1000)),
                  'No parent exit; do not launch')
        finally:
            os.close(fd)
    check((DENSE / 'done.json').is_file() and not (DENSE / 'failure.json').exists(),
          'Missing successful w01')


def chunk(path, sizes, offset, expected):
    meta = read(path.with_suffix('.json'))
    check(digest(path) == meta['sha'] == expected and meta['rows'] == len(sizes)
          and meta['start'] == offset and meta['titles'] == sizes.sum(), 'Bad dense shard')
    with np.load(path, allow_pickle=False) as part:
        q, d = part['q'], part['d']
        check(q.shape == (len(sizes), 4096) and d.shape == (int(sizes.sum()), 4096)
              and q.dtype == d.dtype == np.float32, 'Unexpected dense shape')
        computed = cosine(q, d, sizes)
        check(np.array_equal(computed, part['scores']), 'Cosine drift')
    return computed


def read_dense(db):
    rc = read(DENSE / 'receipt.json')
    sha = digest(DENSE / 'receipt.json')
    check(read(DENSE / 'done.json')['receipt'] == sha and not (DENSE / 'failure.json').exists()
          and rc['lock'] == digest(DENSE / 'lock.json') == DLOCK, 'WeMM provenance')
    cfg = read(DENSE / 'lock.json')
    check(cfg['parent'] == C_SHA and cfg['budget'] == digest(BUDGET / 'receipt.json')
          and cfg['model'] == '9B' and cfg['market'] == 'jp'
          and rc['probe']['cos_min'] > .998 and len(rc['files']) == 64, 'WeMM controls')
    sizes = db['lengths']
    check(len(sizes) == 2048, 'JP panel')
    parts, offset = [], 0
    for i in range(0, 2048, 32):
        path = DENSE / f'vectors-{i:04d}.npz'
        v = chunk(path, sizes[i:i + 32], offset, rc['files'][path.name])
        parts.append(v)
        offset += len(v)
    check(digest(DENSE / 'scores.npz') == rc['scores'], 'WeMM score file')
    lex = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)
    dense = np.concatenate(parts).astype(float)
    mixed, spec = blend(dense, lex, db['grade'], sizes, 1536)
    with np.load(DENSE / 'scores.npz', allow_pickle=False) as values:
        check(np.array_equal(dense, values['dense']) and np.array_equal(mixed, values['dense_mix'])
              and spec == rc['calibration'], 'WeMM score drift')
    return dense, mixed, sha


def controls(local):
    rc = read(CONTROL / 'receipt.json')
    check(read(CONTROL / 'done.json')['receipt'] == digest(CONTROL / 'receipt.json') == C_SHA
          and not (CONTROL / 'failure.json').exists()
          and digest(CONTROL / 'lock.json') == rc['lock'], 'c01 receipt')
    old = read(CONTROL / 'lock.json')
    for k, v in old.items():
        if k != 'config':
            check(v == local[k], 'Control drift: ' + k)
    for path, sha in old['config']['code'].items():
        if path.endswith('.py') and not path.startswith('test_'):
            check(local['config']['code'][path] == sha, 'Changed baseline: ' + path)
    arrays = {}
    for arm in ('zero', 'C'):
        path = CONTROL / (arm + '.npz')
        check(digest(path) == rc['stats'][arm]['scores'], 'Frozen scores')
        with np.load(path, allow_pickle=False) as x:
            arrays[arm] = dict(x)
    check(digest(CONTROL / 'C-weights.npz') == rc['stats']['C']['weights']
          and rc['stats']['C']['first'] == rc['first']['human'], 'Human reference')
    return arrays, rc['first']['human']
