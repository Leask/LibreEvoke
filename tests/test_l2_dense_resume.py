"""Continuation controls on synthetic arrays only."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from l2_dense_capture import GIB, LIMIT, windows
from l2_dense_resume import (
    BOUNDARY, COUNT, PREFIX, PRIOR_SECONDS, attest, budget, check_block, corpus_source,
    digest, snapshot,
)


class Resume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name).resolve()
        for name in ('lock.json', 'mapping.npz', 'document-000032.json', 'document-000032.npz'):
            (self.p / name).touch()
        self.name = 'document-000000.npz'
        self.note = self.p / 'document-000000.json'
        self.v = np.zeros((32, 4096), dtype='f4')
        self.v[:, 0] = 1
        self.pin = self.write()

    def write(self):
        np.savez(self.p / self.name, start=0, stop=32, vectors=self.v)
        self.note.write_text(json.dumps(dict(file=self.name, start=0, stop=32,
                                             sha=digest(self.p / self.name))))
        return digest(self.note)

    def test_partial(self):
        self.assertEqual(len(attest(self.p, 4096, 32, 1, self.pin)), 2)
        self.assertRaises(ValueError, attest, self.p, 4096, 32, 1, PREFIX)
        self.assertRaises(ValueError, attest, self.p, 4096, 31, 1, self.pin)
        self.assertRaises(ValueError, attest, self.p, 4096, 32, 2, self.pin)
        with (self.p / 'document-000032.json').open('a') as f:
            f.write('x')
        self.assertRaises(ValueError, attest, self.p, 4096, 32, 1, self.pin)

    def test_contamination(self):
        (self.p / 'done.json').touch()
        self.assertRaises(ValueError, attest, self.p, 4096, 32, 1, self.pin)

    def test_gap(self):
        self.assertRaises(ValueError, attest, self.p, 4096, 512, 3, self.pin)
        self.note.write_text('{}')
        self.assertRaises(ValueError, attest, self.p, 4096, 32, 1, digest(self.note))

    def test_numeric(self):
        self.v[0, 0] = np.nan
        self.assertRaises(ValueError, attest, self.p, 4096, 32, 1, self.write())
        self.v[0, 0] = 0.5
        self.assertRaises(AssertionError, attest, self.p, 4096, 32, 1, self.write())
        self.assertRaises(ValueError, check_block, self.p / self.name, 0, 31)
        self.v = self.v.astype('f8')
        self.assertRaises(ValueError, attest, self.p, 4096, 32, 1, self.write())

    def test_snapshot_refuses_overwrite(self):
        self.assertRaises(FileExistsError, snapshot, self.note, self.note, self.pin)

    def test_inventory(self):
        parent = self.p / 'results/j6611'
        parent.mkdir(parents=True)
        (parent / 'lock.json').touch()
        (parent / 'docs.jsonl.gz').touch()
        empty = hashlib.sha256(b'').hexdigest()
        files = {'docs.jsonl.gz': empty, 'excluded': 'never read'}
        receipt = parent / 'receipt.json'
        receipt.write_text(json.dumps(dict(run='j6611', lock=empty, files=files)))
        pin = digest(receipt)
        (parent / 'done.json').write_text(json.dumps(dict(receipt=pin)))
        self.assertEqual(corpus_source(self.p, pin)[0], parent)
        (parent / 'docs.jsonl.gz').write_text('changed')
        self.assertRaises(ValueError, corpus_source, self.p, pin)

    def test_seam(self):
        cuts = list(windows(279210))
        self.assertEqual(cuts[COUNT - 1:COUNT + 1], [(68096, BOUNDARY), (BOUNDARY, 69120)])
        self.assertEqual(len(cuts[COUNT:]), 412)
        self.assertEqual(sum(b - a for a, b in cuts[COUNT:]), 210602)

    def test_time(self):
        free = (20 * GIB, 20 * GIB)
        with patch('l2_dense_resume.time.monotonic', return_value=80):
            self.assertEqual(budget(0, 10, BOUNDARY + 512, 279210, 0, free), PRIOR_SECONDS + 70)
        with patch('l2_dense_resume.time.monotonic', return_value=170):
            self.assertRaises(RuntimeError, budget, 0, 10, BOUNDARY + 512, 279210, 0, free)
        with patch('l2_dense_resume.time.monotonic', return_value=LIMIT - PRIOR_SECONDS):
            self.assertRaises(RuntimeError, budget, 0, 10, 279210, 279210, 0, free)
