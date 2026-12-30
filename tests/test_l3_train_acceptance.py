"""Integrated synthetic L3.6 admission: two owners and an independent TF stream."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

import l3_lex_cache
import l3_train_terminal as terminal
from l3_supply_run import encode, save, sha
from l3_train_corpus import BLOCK, bind
from l3_visibility import payload


def envelope(root, run, lock, footer, head):
    folder = root / 'results' / run
    lock_pin = save(folder / 'lock.json', lock)
    pin = save(folder / 'receipt.json', dict(lock, **footer))
    save(folder / 'done.json', dict(sha256=pin))
    log = encode(head) + f'\nDone {run} {pin}\nExit 0\n'.encode()
    (root / 'logs' / (run + '.log')).write_bytes(log)
    end = dict(head, log_sha256=sha(log), code=0, end=11., cause=None, pid=50)
    exit_pin = save(root / 'logs' / (run + '.exit.json'), end)
    return lock_pin, pin, exit_pin


def tf_cache(root, inputs, census):
    n = inputs['rows']
    values = np.ones((n, 1), dtype='<i4')
    values[1] = 0
    sparse = csr_matrix(values)
    keys = np.array([b'a' * 32], dtype='V32')
    out = root / 'results/tf3001'
    meta = l3_lex_cache.write(out, sparse, values[:, 0], keys)
    package = sha(encode({}))
    lock = dict(run='tf3001', stage='L3.0-TF', cpu=[6], code={}, package=package, start=2)
    footer = dict(elapsed=1, cpu_seconds=1, maxrss_kib=1000, inputs=inputs, arrays=meta,
                  tokens=n - 1, empty=1, census=census)
    header = dict(run='tf3001', cpu=6, start=1, timeout=3600, sha256=package)
    return envelope(root, 'tf3001', lock, footer, header)[1]


def producer(root, run, result):
    pilot = run == 'td3301'
    package = sha(encode({}))
    parents = dict(f3001=package, tf3001=package)
    lock = dict(stage='L3.3 pilot' if pilot else 'L3.3 corpus', run=run, cpu=[1],
                package=package, parent_packages=parents, pid=50, code={}, start=2.)
    footer = dict(tests=6 if pilot else 8, elapsed=5., cpu_seconds=4., peak_kib=2,
                  result=dict(terminal.IDENTITY, peak_cuda=1, **result))
    head = dict(run=run, cpu=1, package=package, start=1.)
    return envelope(root, run, lock, footer, head)


def fixture(root):
    for run in ('td3301', 'te3301', 'tf3001', 'f3001'):
        for name in ('code', 'results'):
            (root / name / run).mkdir(parents=True)
    (root / 'cache/t2').mkdir(parents=True)
    (root / 'logs').mkdir()
    n = BLOCK + 1280 + 1
    nums = [*range(n - 1), BLOCK]
    corpus = b'pid\ttext\n' + b''.join(f'{i}\t{x}\n'.encode() for i, x in enumerate(nums))
    source = sha(corpus)
    (root / 'cache/t2' / source).write_bytes(corpus)
    order = sha(b''.join(f'{i}\0'.encode() for i in range(n)))
    summary = dict(records=n, duplicates=1, raw_tokens=n, truncated=0, lost_tokens=0)
    info = dict(document=dict(stats=dict(student=summary)), order=dict(documents=order),
                input_sha256={'collection.tsv': source}, versions={})
    path = root / 'results/f3001'
    census = save(path / 'receipt.json', info)
    save(path / 'done.json', dict(sha256=census))
    tf = tf_cache(root, dict(rows=n, source=source, order=order, nnz=n - 1), census)
    tokens = [payload([x], 'document') for x in nums]
    out = BytesIO()
    ids = np.frombuffer(b''.join(sorted(tokens[BLOCK:-1])), dtype='<u4')
    weights = np.zeros((1280, 192), '<f4')
    weights[:, 0] = .25
    np.savez(out, parent=terminal.IDENTITY['parent'], ptr=np.arange(1281, dtype='<i4') * 4,
             ids=ids, keys=np.tile(np.arange(192, dtype='<i4'), (1280, 1)), weights=weights)
    blobs = out.getvalue()
    total, marks = 0, []
    for start, run in ((0, 'td3301'), (BLOCK, 'te3301')):
        window = tokens[start:start + BLOCK]
        count = len(window)
        path = root / 'results' / run / f'rows-{start:07d}.npz'
        np.savez(path, ptr=np.arange(count + 1, dtype='<i4'),
                 keys=np.zeros(count, dtype='<u2'), weights=np.full(count, .25, dtype='<f2'))
        data = path.read_bytes()
        total += len(data)
        desc = dict(start=start, count=count, fresh=0 if start else count, tokens=bind(window),
                    postings=count, sha256=sha(data), reused=count if start else 0, bytes=len(data))
        marks.append(save(path.with_suffix('.json'), desc))
        if not start:
            first = desc
    identity = dict(terminal.IDENTITY, corpus=source, order=order)
    with patch.object(terminal, 'IDENTITY', identity):
        a, p, e = producer(root, 'td3301', dict(shard=first))
        b, pin, status = producer(root, 'te3301', dict(
            pilot=p, docs=n, restored=1280, encoded=BLOCK, reused=1281, postings=n,
            stream=sha(encode(marks)), manifests=marks, bytes=total))
    config = dict(IDENTITY=identity, LEXICAL=tf, PILOT=p, PILOT_EXIT=e, CENSUS=census,
                  TOTAL=n, LOCKS=dict(td3301=a, te3301=b))
    return config, (root, pin, status, blobs, sha(blobs), lambda: None)


class Combined(unittest.TestCase):
    def test_same_positions(self):
        with TemporaryDirectory() as tmp:
            config, args = fixture(Path(tmp).resolve())
            with (patch.multiple(terminal, **config),
                  patch('l3_visibility_pilot.tokenizer', return_value=(None, {})),
                  patch('l3_train_replay.raw_inputs', side_effect=lambda _, x: [[int(t)] for t in x]),
                  patch('l3_train_replay.witness')):
                result = terminal.audit(*args)
                self.assertFalse(result['scored'])
                self.assertEqual(result['lexical']['rows'], result['replay']['positions'])
                self.assertEqual(result['lexical']['empty'], 1)
                self.assertEqual(result['replay']['restored'], 1280)
                self.assertEqual(result['replay']['reused'], 1281)
                self.assertEqual(result['replay']['distribution']['majority']['variance'], 0.)
                self.assertFalse(result['replay']['needs_review'])
                corpus = args[0] / 'cache/t2' / config['IDENTITY']['corpus']
                corpus.write_bytes(corpus.read_bytes().replace(b'1\t1\n', b'1\t2\n', 1))
                with self.assertRaisesRegex(ValueError, 'Source identity'):
                    terminal.audit(*args)
