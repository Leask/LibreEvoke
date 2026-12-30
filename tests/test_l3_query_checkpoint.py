"""Synthetic single-shot score transport. No real model or topic inputs."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

import l3_query_checkpoint as cp
import l3_query_frozen as frozen
from l3_dense_batches import windows
from l3_dense_screen import peak
from l3_supply import require
from l3_supply_run import encode, sha
import test_l3_query_corpus as sparse
import test_l3_query_ledgers as legacy
from test_l3_query_packets import finish, study, wait
from test_l3_query_sealed import PRIOR, pad


PACKAGE = sha(b'synthetic L3.4v only')
EXPECTED = '1ed38c14e991ef4bac92633a68bf8e1bc7fa7e170c1a989d8e183617e05b48a8'
SMALL = dict(depth=2, general=2)


def identity(plan):
    return cp.Job('tr3401', PACKAGE, plan.digest())


def terminal(root, job, mark, status=0, **changes):
    pid = os.getpid()
    end = finish(root, job, mark, pid, **changes)
    return wait(root, job, mark, end, pid, status)


def save(root, plan, projection, scores):
    job = identity(plan)
    with patch.object(cp.sealed, 'produce', return_value=scores) as scorer:
        mark = cp.capture(root, job, plan, projection, None, None, None, None, peak)
        scorer.assert_called_once()
    return job, mark


class Private(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args = legacy.sample()
        cls.plan, _, cls.study = args[:3]
        cls.scores = cp.ledger.produce(*args, peak)

    def setUp(self):
        self.enterContext(patch.object(cp, 'SIZES', SMALL))
        self.root = self.enterContext(study())
        self.slot = cp._slot(self.root)

    def write(self):
        return save(self.root, self.plan, self.study, self.scores)

    def test_wrong_scope_before_scoring(self):
        args = self.root, identity(self.plan), self.plan, self.study
        with patch.object(cp.sealed, 'produce') as score:
            for plan, projection in ((self.plan._replace(beta=.07), self.study),
                                     (self.plan, self.study._replace(fit_roots=()))):
                with self.assertRaises(ValueError):
                    cp.capture(*args[:2], plan, projection, None, None, None, None, peak)
            score.assert_not_called()
        self.assertFalse(self.slot.exists())

    def test_output_equivalence(self):
        job, mark = self.write()
        pins = terminal(self.root, job, mark)
        expected = self.plan, job.plan, self.study, *self.scores
        got = cp.recover(self.root, job, pins, peak)
        self.assertEqual(got, expected)
        self.assertEqual(cp.ledger.restore(*got, peak), cp.ledger.restore(*expected, peak))
        for i in range(3):
            with self.assertRaises(ValueError):
                bad = list(pins)
                bad[i] = '0' * 64
                cp.recover(self.root, job, cp.private.Pins(*bad), peak)

    def test_no_overwrite_or_retry(self):
        original = cp.private._write

        def interrupted(path, data):
            original(path, data)
            if path.name == 'scores.bin':
                raise RuntimeError('Simulated interruption')

        with patch.object(cp.private, '_write', interrupted), self.assertRaises(RuntimeError):
            self.write()
        self.assertFalse((self.slot / 'receipt.json').exists())
        other = identity(self.plan)._replace(run='tr3499', package='1' * 64)
        with patch.object(cp.sealed, 'produce') as score, self.assertRaises(FileExistsError):
            cp.capture(self.root, other, self.plan, self.study, None, None, None, None, peak)
        score.assert_not_called()

    def test_partial_signed_source_no_release(self):
        job = identity(self.plan)
        with (patch.object(cp.sealed, 'receive', return_value=(None, iter(()))),
              patch.object(cp.sealed.sparse, 'produce', return_value=self.scores),
              self.assertRaisesRegex(ValueError, 'Signed EOF')):
            cp.capture(self.root, job, self.plan, self.study, None, None, None, None,
                       peak, previous=None, parents=None, seal=None, calibration=None,
                       accepted_pin=None, inputs=None, encoders=None)
        self.assertEqual([p.name for p in self.slot.iterdir()], ['claim.json'])

    def test_complete_files_do_not_authorize(self):
        for changes in (dict(status=1), dict(code=False), dict(cause='exception'),
                        dict(claim='0' * 64), dict(package='1' * 64)):
            with self.subTest(changes=changes), study() as root:
                job, mark = save(root, self.plan, self.study, self.scores)
                pins = terminal(root, job, mark, **changes)
                with self.assertRaises(ValueError):
                    cp.recover(root, job, pins, peak)
        job, mark = self.write()
        pins = terminal(self.root, job, mark)
        (self.root / 'logs' / (job.run + '.wait.json')).unlink()
        with self.assertRaises(ValueError):
            cp.recover(self.root, job, pins, peak)

    def test_mutations_before_reduction(self):
        job, mark = self.write()
        pins = terminal(self.root, job, mark)

        def denied():
            with self.assertRaises(ValueError):
                cp.recover(self.root, job, pins, peak)

        for name in cp.FILES:
            path = self.slot / name
            old = path.read_bytes()
            for altered in (old[:-1], old + b' ', old[:-2] + b'xx'):
                path.write_bytes(altered)
                denied()
            path.write_bytes(old)
        path = self.slot / 'scores.bin'
        raw = path.read_bytes()
        a, b = json.loads((self.slot / 'receipt.json').read_bytes())['sizes'][:2]
        path.write_bytes(raw[a:a + b] + raw[:a] + raw[a + b:])
        denied()
        path.write_bytes(raw)
        extra = self.slot / 'extra'
        extra.touch()
        denied()
        extra.unlink()
        path.chmod(0o644)
        denied()
        path.chmod(0o600)
        other = self.root / 'alias'
        other.hardlink_to(path)
        denied()
        path.unlink()
        path.symlink_to(other)
        denied()

    def test_rehashed_grades_do_not_supersede_approved_plan(self):
        job, _ = self.write()
        group = self.study.depth
        (ids, labels), *rest = group.rows
        swapped = (ids, tuple(reversed(labels)))
        self.assertNotEqual(swapped[1], labels)
        changed = group._replace(rows=(swapped, *rest))
        data = encode(self.study._replace(depth=changed)) + b'\n'
        (self.slot / 'study.json').write_bytes(data)
        path = self.slot / 'receipt.json'
        raw = encode(dict(json.loads(path.read_bytes()), study=sha(data))) + b'\n'
        path.write_bytes(raw)
        pins = terminal(self.root, job, sha(raw))
        with self.assertRaisesRegex(ValueError, 'Unapproved scoring plan'):
            cp.recover(self.root, job, pins, peak)

    def test_size_limit_before_body(self):
        job, pin = self.write()
        pins = terminal(self.root, job, pin)
        with patch.object(cp, 'MAX_BODY', 1), self.assertRaisesRegex(ValueError, 'Ledger size'):
            cp.recover(self.root, job, pins, peak)
        with patch.object(cp, 'MAX_STUDY', 1), self.assertRaisesRegex(ValueError, 'Private packet'):
            cp.recover(self.root, job, pins, peak)

    def test_final_stop(self):
        job, mark = self.write()
        pins = terminal(self.root, job, mark)
        with self.assertRaisesRegex(RuntimeError, 'Late veto'):
            cp.recover(self.root, job, pins,
                       unittest.mock.Mock(side_effect=[None, None, RuntimeError('Late veto')]))


class Integration(unittest.TestCase):
    invoke = sparse.Restore.invoke

    def test_actual_sealed_reader(self):
        sparse.Restore.setUp(self)
        _, args, auth = sparse.Restore.prepare(self)
        root, proof, _, study, roles, net, ref, rows, guard = args
        self.enterContext(patch.object(cp, 'SIZES', SMALL))
        roles = tuple(x._replace(teacher=x.teacher._replace(vectors=pad(x.teacher.vectors)))
                      for x in roles)
        vectors = pad(np.concatenate([x for _, x in rows]))
        blocks = [(a, vectors[a:a + legacy.BLOCK]) for a in range(0, len(vectors), legacy.BLOCK)]
        ref = ref._replace(vectors=tuple(sha(x) for _, x in blocks))
        doc = dict(anchor='1' * 64, tail='2' * 64, order=ref.order, slots=len(ref.first),
                   rows=len(ref.slot), vectors=ref.vectors)
        files = []
        for a, b in windows(len(vectors)):
            p = root / f'document-{a:07d}.npy'
            np.save(p, vectors[a:b], allow_pickle=False)
            files.append(cp.sealed.File(str(p), sha(p.read_bytes()), sha(vectors[a:b])))
        offer = cp.sealed.Offer(ref.slot.tobytes(), ref.first.tobytes(), encode(doc), tuple(files))
        seal = sha(offer.summary)
        raw = encode(dict(json.loads(auth['calibration']), seal=seal)) + b'\n'
        auth.update(seal=seal, parents=offer.parents(PRIOR), accepted_pin=sha(raw))
        plan = frozen.plan(raw, accepted=sha(raw), order=ref.order, sparse=self.audit,
                           study=study, roles=roles, bank=net, inputs=auth['inputs'],
                           seal=seal, parents=auth['parents'], encoders=auth['encoders'])
        job = identity(plan)
        auth.update(calibration=raw, previous=PRIOR)
        mark = cp.capture(root, job, plan, study, proof, roles, net, offer, guard, **auth)
        pins = terminal(root, job, mark)
        for f in files:
            Path(f.path).unlink()
        idx, lex = sparse.direct(len(ref.slot), plan.order)
        control = cp.ledger.produce(plan, job.plan, study, roles, net,
                                    idx, lex, ref, blocks, guard)
        result = cp.recover(root, job, pins, guard)
        self.assertEqual(result, (plan, job.plan, study, *control))
        self.assertEqual(len(cp.LAYOUT), 94)


def analysis(raw):
    keys = ('depth', 'general', 'without_largest')
    counts = [len(raw[k]['differences']) for k in keys]
    require(counts == [25] * 3, 'Contrast count')
    return dict(analysis=sha(encode(raw)), contrasts=counts, draws=[raw[k]['draws'] for k in keys])


def generated(root):
    original = cp.ledger.reduce_ledgers
    result = {}

    def checkpoint(plan, expected, projection, columns, mark, guard):
        require(mark == EXPECTED and expected == plan.digest(), 'Frozen synthetic root')
        job, pin = save(root, plan, projection, (columns, mark))
        baseline = original(plan, expected, projection, columns, mark, guard)
        result.update(job=job, receipt=pin, baseline=analysis(baseline))
        return baseline

    # Feed precisely the earlier fixture, including its separate in-memory oracle.
    with patch.object(cp.ledger, 'reduce_ledgers', side_effect=checkpoint) as run:
        info = legacy.geometry()
        run.assert_called_once()
    require(info['bytes'] == 88875720 and info['topics'] == 3297, 'Generated geometry')
    slot = cp._slot(root)
    return dict(**result, sizes={f: (slot / f).stat().st_size for f in cp.FILES})


def child(mode, root, data):
    cmd = [sys.executable, '-B', str(Path(__file__).resolve()), mode, str(root)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        output, _ = p.communicate(encode(data), timeout=120)
        require(p.returncode == 0, 'Child failed')
    return json.loads(output), p.pid


def execute(mode, root, data):
    require((root / 'synthetic-only').read_bytes() == PACKAGE.encode(), 'Test folder')
    if mode == 'writer':
        return generated(root)
    if mode == 'supervisor':
        product, _ = child('writer', root, None)
        job = cp.Job(*product['job'])
        product['exit'] = finish(root, job, product['receipt'], os.getpid())
        return dict(product=product)
    require(mode == 'reduce' and set(data) == {'job', 'pins'}, 'Private inputs')
    with (patch.object(cp.sealed, 'produce', side_effect=AssertionError('Rescore')),
          patch.object(legacy, 'inputs', side_effect=AssertionError('Rebuild study'))):
        args = cp.recover(root, cp.Job(*data['job']), cp.private.Pins(*data['pins']), peak)
        require(args[-1] == EXPECTED, 'Reopened root')
        return analysis(cp.ledger.reduce_ledgers(*args, peak))


def rehearsal():
    with study() as root:
        (root / 'synthetic-only').write_bytes(PACKAGE.encode())
        frame, pid = child('supervisor', root, None)
        product = frame.pop('product')
        job = cp.Job(*product['job'])
        pins = wait(root, job, product['receipt'], product.pop('exit'), pid, 0)
        final, _ = child('reduce', root, dict(job=job, pins=pins))
        oracle = product.pop('baseline')
        require(all(final[k] == v for k, v in oracle.items()), 'Changed analysis')
        return dict(writer=product, supervisor=frame, reducer=final,
                    ledger=EXPECTED, matches=True, synthetic=True)


if __name__ == '__main__':
    signal.alarm(120)
    start = time.monotonic()
    if len(sys.argv) == 1:
        output = rehearsal()
    else:
        operation, path = sys.argv[1:]
        output = execute(operation, Path(path), json.load(sys.stdin))
    require('torch' not in sys.modules and 'transformers' not in sys.modules, 'Model loader')
    output.update(seconds=time.monotonic() - start, peak_bytes=peak())
    print(encode(output).decode())
