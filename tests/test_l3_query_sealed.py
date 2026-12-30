"""Use only generated vectors and receipts. The grader cannot open source text."""

from contextlib import ExitStack
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from l3_dense_batches import windows
from l3_dense_readout import BLOCK
import l3_query_frozen as frozen
import l3_query_ledgers as ledgers
import l3_query_sealed as sealed
from l3_supply_run import encode, sha
import l3_wemm_stream as stream
import test_l3_query_corpus as sparse
import test_l3_wemm_stream as archive


PRIOR = 'a' * 64
guard = archive.guard


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = cls.data = type('Generated', (archive.Reference,), {})
        cls.addClassCleanup(data.doClassCleanups)
        data.setUpClass()
        cls.offer = sealed.issue(data.ref, data.parts, data.summary, data.pin, guard)
        cls.parents = cls.offer.parents(PRIOR)

    def test_no_text_or_sidecars(self):
        a = self.data
        expected, source = stream.reader(a.ref, a.parts, a.summary, a.pin, guard)
        hashes = [(start, sha(x)) for start, x in source]
        with ExitStack() as stack:
            for p in (a.ref.source, *(Path(f.path).with_suffix('.json') for f in self.offer.files)):
                hidden = p.with_suffix('.unavailable')
                p.rename(hidden)
                stack.callback(hidden.rename, p)
            actual, frames = sealed.receive(self.offer, PRIOR, self.parents, a.pin, guard)
            self.assertEqual(hashes, [(start, sha(x)) for start, x in frames])
            self.assertEqual(len(hashes), 33)
            self.assertEqual(len(self.offer.files), 35)
            for name in ('slot', 'first'):
                x = getattr(actual, name)
                np.testing.assert_array_equal(x, getattr(expected, name))
                self.assertFalse(x.flags.writeable)

    def test_chain(self):
        a = self.data
        with self.assertRaisesRegex(ValueError, 'Document lineage'):
            sealed.issue(a.ref, a.parts[:-1], a.summary, a.pin, guard)
        with self.assertRaisesRegex(ValueError, 'Continuation chain'):
            sealed.issue(a.ref, a.parts[1:], a.summary, a.pin, guard)
        bad = a.ref._replace(marks=('0' * 64, *a.ref.marks[1:]))
        with self.assertRaisesRegex(ValueError, 'Owner manifest'):
            sealed.issue(bad, a.parts, a.summary, a.pin, guard)

    def test_stale_offer_and_internal_mismatch(self):
        x = self.offer
        slot = np.frombuffer(x.slot, '<i4').copy()
        slot[-1] = 20  # still valid and backward, but no longer the approved alias
        doc = json.loads(x.summary)
        doc['vectors'][0] = '0' * 64
        bad = x._replace(summary=encode(doc))
        for offer in (bad, x._replace(slot=slot.tobytes()), x._replace(files=x.files[:-1])):
            with self.assertRaisesRegex(ValueError, 'Offer pins'):
                sealed.receive(offer, PRIOR, self.parents, sha(offer.summary), guard)
        _, frames = sealed.receive(bad, PRIOR, bad.parents(PRIOR), sha(bad.summary), guard)
        with self.assertRaisesRegex(ValueError, 'Logical block'):
            next(frames)

    def test_changed_vector(self):
        entry = self.offer.files[0]
        path = Path(entry.path)
        raw = path.read_bytes()
        self.addCleanup(path.write_bytes, raw)
        with path.open('wb') as f:
            np.save(f, -sealed_array(raw), allow_pickle=False)
        _, frames = sealed.receive(self.offer, PRIOR, self.parents, self.data.pin, guard)
        with self.assertRaisesRegex(ValueError, 'Window bytes'):
            next(frames)

    def test_late_failure(self):
        def veto():
            nonlocal calls
            calls += 1
            if calls > len(self.offer.files) + 2:
                raise ValueError('Stop at EOF')

        calls = 0
        _, frames = sealed.receive(self.offer, PRIOR, self.parents, self.data.pin, veto)
        with self.assertRaisesRegex(ValueError, 'Stop at EOF'):
            for _ in frames:
                pass
        args = (None,) * 6 + (self.offer, guard)
        with patch.object(sealed.sparse, 'produce', return_value='partial'):
            with self.assertRaisesRegex(ValueError, 'Signed EOF'):
                sealed.produce(*args, previous=PRIOR, parents=self.parents, seal=self.data.pin,
                               calibration=None, accepted_pin=None, inputs=None, encoders=None)


def sealed_array(raw):
    from io import BytesIO

    return np.load(BytesIO(raw), allow_pickle=False)


def pad(x):
    return np.pad(x, ((0, 0), (0, 4096 - x.shape[1])))


class Joined(unittest.TestCase):
    invoke = sparse.Restore.invoke

    def test_all_columns(self):
        sparse.Restore.setUp(self)
        _, args, options = sparse.Restore.prepare(self)
        root, proof, _, study, roles, net, ref, rows, check = args
        roles = tuple(r._replace(teacher=r.teacher._replace(vectors=pad(r.teacher.vectors)))
                      for r in roles)
        docs = pad(np.concatenate([x for _, x in rows]))
        blocks = [(a, docs[a:a + BLOCK]) for a in range(0, len(docs), BLOCK)]
        hashes = tuple(sha(x) for _, x in blocks)
        ref = ref._replace(vectors=hashes)
        doc = dict(anchor='1' * 64, tail='2' * 64, order=ref.order, slots=len(ref.first),
                   rows=len(ref.slot), vectors=hashes)
        files = []
        for a, b in windows(len(docs)):
            path = root / f'document-{a:07d}.npy'
            np.save(path, docs[a:b], allow_pickle=False)
            files.append(sealed.File(str(path), sha(path.read_bytes()), sha(docs[a:b])))
        offer = sealed.Offer(ref.slot.tobytes(), ref.first.tobytes(), encode(doc), tuple(files))
        seal, parents = sha(offer.summary), offer.parents(PRIOR)
        raw = encode(dict(json.loads(options['calibration']), seal=seal)) + b'\n'
        options.update(seal=seal, parents=parents, calibration=raw, accepted_pin=sha(raw))
        plan = frozen.plan(raw, accepted=sha(raw), inputs=options['inputs'], seal=seal,
                           order=ref.order, parents=parents, sparse=self.audit, study=study,
                           roles=roles, encoders=options['encoders'], bank=net)
        common = (root, proof, plan.digest(), study, roles, net)
        good = sealed.produce(*common, offer, check, previous=PRIOR, **options)
        self.assertEqual(good, sparse.bridge.produce(*common, ref, blocks, check, **options))
        self.assertEqual([len(good[0][role]) for role in ledgers.ROLES], [47, 47])
        # Re-authenticating an internally consistent substitute cannot change a frozen plan.
        swapped = ref.slot.copy()
        swapped[-1] = 20
        bad = offer._replace(slot=swapped.tobytes())
        with self.assertRaisesRegex(ValueError, 'Frozen plan'):
            sealed.produce(*common, bad, check, previous=PRIOR,
                           **dict(options, parents=bad.parents(PRIOR)))
