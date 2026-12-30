"""Synthetic-only tests. No access to archived panels or model artifacts."""

import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import l3_reference_slots as slots


class Ordering(unittest.TestCase):
    def setUp(self):
        # Document 4 is nominated first. Documents 1/4 have duplicate
        # original slots. Document 5 repeats the first fresh input.
        self.keys = [bytes([x]) * 32 for x in (7, 9, 8, 6, 9, 7)]
        self.old = np.array([4, 1])
        self.extra = np.array([3, 2])
        self.lookup = np.array([2, 3])
        self.slot = np.array([4, 0, 3, 2, 0, 4])
        self.fresh = np.array([0])

    def check(self):
        return slots.check_mapping(self.keys, self.old, self.extra, self.lookup, self.slot, self.fresh)

    def test_physical_duplicate(self):
        self.assertEqual(self.check(), (4, 5))

    def test_duplicate_priority(self):
        self.slot[1] = 1
        with self.assertRaises(AssertionError):
            self.check()

    def test_first_corpus_occurrence(self):
        self.fresh[0] = 5
        with self.assertRaises(AssertionError):
            self.check()

    def test_offset_in_nomination(self):
        with self.assertRaises(AssertionError):
            self.lookup = self.lookup[::-1]
            self.check()

    def test_duplicate_source_id(self):
        self.extra[1] = 4
        with self.assertRaises(ValueError):
            self.check()


class ScoreAudit(unittest.TestCase):
    def setUp(self):
        self.x = np.eye(8, dtype='f4')[:3]
        self.y = np.vstack((self.x, self.x[0], -self.x[-1]))
        self.s = self.x.astype(float) @ self.y.T

    def check(self):
        return slots.compare(self.x, [self.y[:2], self.y[2:]], self.s)

    def test_signed_and_duplicate(self):
        self.assertEqual(self.check(), dict(cells=15, max_abs_error=0.))

    def test_last_score(self):
        for v in (np.nan, np.inf, 0., -1. + 2.e-12):
            self.s[-1, -1] = v
            with self.assertRaises(ValueError):
                self.check()

    def test_order(self):
        self.y[[1, 2]] = self.y[[2, 1]]
        with self.assertRaises(ValueError):
            self.check()

    def test_missing_tail(self):
        self.y = self.y[:-1]
        with self.assertRaises(ValueError):
            self.check()

    def test_float32_scores(self):
        self.s = self.s.astype('f4')
        with self.assertRaises(ValueError):
            self.check()

    def test_population(self):
        self.assertEqual(len(slots.names('document', 279210, 6)), 1096)
        self.assertEqual(slots.SLOTS * slots.TOPICS, 157641156)
        self.assertEqual(list(slots.windows(279210))[-1], (279040, 279210))


def save(path, data):
    path.write_text(json.dumps(data))
    return slots.digest(path)


def seal(folder, **record):
    record['files'] = {p.name: slots.digest(p) for p in folder.iterdir()}
    record['lock'] = save(folder / 'lock.json', {})
    pin = save(folder / 'receipt.json', dict(run=folder.name, **record))
    save(folder / 'done.json', dict(receipt=pin))
    return pin


def shards(folder, role, x, digits):
    for start, stop in slots.windows(len(x)):
        path = folder / f'{role}-{start:0{digits}d}.npz'
        np.savez(path, vectors=x[start:stop], start=start, stop=stop)
        save(path.with_suffix('.json'), dict(file=path.name, sha=slots.digest(path), start=start, stop=stop))


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_unknown_file_and_symlink(self):
        path = self.root / 'xyz'
        path.mkdir()
        (path / 'a').touch()
        pin = seal(path)
        with self.assertRaises(ValueError):
            slots.receipt(path, pin, {'b'})
        (path / 'a').unlink()
        (path / 'a').symlink_to(path / 'lock.json')
        with self.assertRaises(ValueError):
            slots.receipt(path, pin, {'a'})

    def test_rewritten_manifest(self):
        path = self.root / 'xyz'
        path.mkdir()
        (path / 'a').touch()
        seal(path)
        record = json.loads((path / 'receipt.json').read_bytes())
        record['files'] = {'../unexpected': 'not a hash'}
        pin = save(path / 'receipt.json', record)
        save(path / 'done.json', dict(receipt=pin))
        with self.assertRaises(ValueError):
            slots.receipt(path, pin, {'a'})

    def test_entire_chain(self):
        root = self.root
        base, more, cap, score = (root / 'results' / name for name in ('t7011', 'w8501', 'd8803', 'd8804'))
        for folder in base, more, cap, score:
            folder.mkdir(parents=True)
        corpus = root / 'results/j6611/docs.jsonl.gz'
        corpus.parent.mkdir()
        raw = np.arange(784)
        raw[[1, 260, 261, 781, 782, 783]] = [0, 0, 0, 524, 525, 524]
        with gzip.open(corpus, 'wt') as f:
            for i in raw:
                print(json.dumps(dict(title=str(i), text='body')), file=f)
        rng = np.random.default_rng(123)
        x = rng.normal(size=(263 + 779, 8)).astype('f4')
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q, docs = x[:263], x[263:]
        docs[1] = docs[0]
        shards(base, 'query', q, 5)
        shards(base, 'document', docs[:260], 5)
        for name in ('panel.json', 'scores.npz'):
            (base / name).touch()
        teacher = seal(base)
        mapped = np.where(raw < 260, raw, raw - 2).astype('<i8')
        np.savez(more / 'nomination.npz', docid=np.arange(260), new=np.arange(260, 524),
                 lookup=mapped[260:524])
        shards(more, 'document', docs[260:522], 5)
        parent = seal(more, parent=teacher)
        fresh = np.arange(524, 781, dtype='<i8')
        np.savez(cap / 'mapping.npz', slot=mapped, fresh=fresh)
        shards(cap, 'document', docs[522:], 6)
        inventory = root / 'code/d8804/l2-88a-inventory.json'
        inventory.parent.mkdir(parents=True)
        spec = save(inventory, dict(teacher=teacher, parent=parent, unique=778, corpus=slots.digest(corpus),
                                    fresh_sha=hashlib.sha256(fresh).hexdigest(),
                                    slot_sha=hashlib.sha256(mapped).hexdigest()))
        capture = seal(cap, inventory=spec, parent=parent)
        for name in ('retrieval.npz', 'calibration.json'):
            (score / name).touch()
        matrix = q.astype(float) @ docs.astype(float).T
        np.save(score / 'cosines.npy', matrix)
        pin = seal(score, parent=capture, inventory=spec, teacher=teacher, groups=243, bootstrap_seed=28201,
                   stage='L2.88c-full-reference', summary=dict(ready=True, development_only=True,
                                                             topics=263, documents=784, systems=7))
        with patch.multiple(slots, INVENTORY=spec, CAPTURE_LOCK=slots.digest(cap / 'lock.json'),
                            DOCUMENTS=784, TOPICS=263, WIDTH=8, OLD=260, NOMINATED=264,
                            ADDED=262, FRESH=257, SLOTS=779):
            result = slots._inputs(root, capture, pin)
            self.assertEqual(result['cells'], 263 * 779)
            self.assertLess(result['max_abs_error'], 1.e-12)
            matrix[-1, -1] += .05
            np.save(score / 'cosines.npy', matrix)
            with self.assertRaisesRegex(ValueError, 'Artifact identity'):
                slots._inputs(root, capture, pin)
