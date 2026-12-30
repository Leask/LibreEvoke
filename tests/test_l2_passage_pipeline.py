"""Synthetic round trip across the real encoding, fit and readout boundaries."""

from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from l1_encode import digest
import l2_bn_fit as bn
import l2_fiqa_run as storage
import l2_siblings as model
import l2_sw_encode as encoder
import l2_sw_evaluate as evaluate
import l2_sw_fit as training


def freeze(folder, stage, files, payload):
    code = {}
    for module in (training, model, encoder):
        path = Path(module.__file__)
        code[path.name] = digest(path)
    lock = storage.save(folder / 'lock.json', dict(code=code, stage=stage))
    h = storage.save(folder / 'receipt.json', dict(lock=lock, stage=stage, code=code, files=files, **payload))
    storage.save(folder / 'done.json', dict(receipt=h))
    return h


class SyntheticRetrievalTest(unittest.TestCase):
    def fixture(self, work):
        roles = dict(sets=dict(fit=list(range(10)), readout=list(range(10, 330))), keep={})
        docs = {f'{i // 3}#{i % 3}': (str(i // 3), f'shared key{i % 8}') for i in range(336)}
        keys = list(docs)
        topics = {i: f'shared key{i % 8} question{i}' for i in range(330)}
        labels = {}
        for i in range(330):
            labels[i] = {keys[i]: 1, keys[i + 1]: 0, keys[i + 3]: 0}
            if i < 10:
                roles['keep'][i] = [keys[i], keys[i + 3]]

        def load(folder):
            self.assertEqual(folder, work / 'results' / 'source')
            return topics, docs, labels

        module = SimpleNamespace(__file__=encoder.__file__, supply=SimpleNamespace(load=load),
                                 prepare=lambda: ('supply', topics, docs, roles))
        source = training.PassageSource('source', 'encoded', 'synthetic', module)
        folder = work / 'results' / 'encoded'
        folder.mkdir(parents=True)
        files = {}
        for kind, n in [('query', len(topics)), ('document', len(docs))]:
            ids = np.arange(n)
            rows = np.repeat(ids, 2)
            cols = np.column_stack([ids % 8, ids % 33 + 8]).ravel()
            x = sparse.csr_matrix((np.ones(len(rows), 'f4'), (rows, cols)), shape=(n, 32768))
            bounds = training.bounds(n)
            for a, b in zip(bounds[:-1], bounds[1:], strict=True):
                filename = f'{kind}-{a:06d}.npz'
                files[filename] = storage.matrix(folder / filename, x[a:b])
        version = freeze(folder, 'synthetic', files, dict(parent='supply'))
        return source, version

    def test_end_to_end_and_artifact_drift(self):
        with ExitStack() as ctx:
            root = Path(ctx.enter_context(tempfile.TemporaryDirectory()))
            for module in (storage, training, evaluate):
                ctx.enter_context(patch.object(module, 'ROOT', root))
            source, version = self.fixture(root)
            fit = root / 'results' / 'trained'
            fit.mkdir()
            result = training.experiment(fit, source, bn.bm25)
            self.assertEqual(result['parent'], version)
            self.assertEqual(set(result['fits']), set(model.HEADS))
            self.assertEqual(result['summary']['pairs'], 10)
            pin = freeze(fit, 'train', result.pop('files'), result)
            out = root / 'readout'
            out.mkdir()
            audit = evaluate.experiment(out, 'trained', 'train', source)
            self.assertEqual(audit['parent'], pin)
            self.assertEqual(audit['summary']['groups'], 320)
            self.assertEqual(set(audit['means']), set(evaluate.NAMES))
            self.assertEqual(audit['cost']['Hybrid'], audit['cost']['Sibling'])
            with (fit / 'heads.npz').open('ab') as handle:
                handle.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'Artifact: heads.npz'):
                evaluate.experiment(out, 'trained', 'train', source)
