"""Independent synthetic evidence; no real documents or producer runs."""

from base64 import b64encode
from contextlib import ExitStack, contextmanager
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import l3_accept_verify as evidence
import l3_train_projection as custodian
import l3_train_terminal as corpus
from l3_supply_run import encode, sha
from l3_visibility import payload
from test_l3_train_acceptance import envelope, fixture


def mixed(identity):
    rows = []
    for i in range(256):
        docs = [payload([corpus.BLOCK + 5 * i + j], 'document') for j in range(5)]
        rows.append([['!invalid!', *[b64encode(d).decode() for d in docs]], [0.] * 5])
    data = encode(rows + [[['unused'], []]] * (2048 - 256)) + b'\n'
    draw = dict(fit=2048, files={'inputs.json': sha(data)},
                sources={'collection.tsv': identity['corpus']},
                order=dict(documents=identity['order']),
                prefixes={str(n): dict(inputs=sha(encode(rows[:n]))) for n in (32, 256)})
    archives = {}
    for a, b in ((0, 32), (32, 256)):
        buf = BytesIO()
        k = np.tile(np.arange(192, dtype='<i4'), (b - a, 5, 1))
        w = np.zeros_like(k, dtype='<f4')
        w[:, :, 0] = .25
        np.savez(buf, dk=k, dw=w)
        archives[f'block-{a}-{b}.npz'] = buf.getvalue()
    files = {k: sha(v) for k, v in archives.items()}
    return draw, data, files, archives


def build(root):
    with TemporaryDirectory() as tmp:
        identity = fixture(Path(tmp).resolve())[0]['IDENTITY']
    draw, data, files, archives = mixed(identity)
    draw_pin = sha(encode(dict(result=draw)) + b'\n')
    features = dict(model=identity['model'], source=identity['source'], draw=draw_pin, files=files)
    parent = sha(encode(dict(result=features)) + b'\n')
    with patch.dict(corpus.IDENTITY, parent=parent):
        config, args = fixture(root)
    for run, result, values in [('ta3103', draw, {'inputs.json': data}),
                                ('tb3101', features, archives)]:
        folder = root / 'results' / run
        folder.mkdir()
        for name, content in values.items():
            (folder / name).write_bytes(content)
        envelope(root, run, {}, dict(result=result), {})
    side = json.loads((root / 'results/te3301/rows-0002048.json').read_bytes())
    checks = dict(TF_LOCK=sha((root / 'results/tf3001/lock.json').read_bytes()),
                  TF_EXIT=sha((root / 'logs/tf3001.exit.json').read_bytes()),
                  TF_COUNTS=dict(rows=config['TOTAL'], empty=1, terms=1,
                                 postings=config['TOTAL'] - 1),
                  PREFIXES={'1': sha(encode([side]))}, DUPLICATES=1)
    spec = dict(config=config, draw=draw_pin, checks=checks)
    (root / 'synthetic.json').write_bytes(encode(spec))
    return list(args[1:3]), args[3]


@contextmanager
def synthetic(root):
    spec = json.loads((root / 'synthetic.json').read_bytes())
    checks = spec['checks']
    checks['PREFIXES'] = {int(k): v for k, v in checks['PREFIXES'].items()}
    with (patch.multiple(corpus, **spec['config']), patch.multiple(evidence, **checks),
          patch.multiple(custodian, IDENTITY=corpus.IDENTITY, DRAW=spec['draw']),
          patch('l3_visibility_pilot.tokenizer', return_value=(None, {})),
          patch('l3_train_replay.raw_inputs', side_effect=lambda _, x: [[int(t)] for t in x]),
          patch('l3_train_replay.witness')):
        yield


class Handoff(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.pins, self.blob = build(self.root)
        stack.enter_context(synthetic(self.root))

    def test_projection_matches_independent_archive(self):
        self.assertEqual(custodian.extract(self.root), self.blob)

    def test_ancestor_stop(self):
        for name in ('ta3103', 'tb3101', 'te3301', 'tf3001', 'td3301', 'f3001'):
            path = self.root / 'logs' / (name + '.stop')
            path.touch()
            with self.assertRaisesRegex(ValueError, 'Stopped'):
                evidence.available(self.root, 'tx3601', self.pins)
            path.unlink()

    def test_no_self_authorization(self):
        for run, pins in [('tx3601', []), ('ty3601', self.pins), ('tx3601', self.pins + ['x']),
                          ('ty3601', self.pins + ['ty3601'] + ['a' * 64] * 3),
                          ('tx3601', [self.pins[0], ''])]:
            with self.assertRaises(ValueError):
                evidence.inputs(run, pins)

    def test_observed_prefix(self):
        with patch.dict(evidence.PREFIXES, {1: 'b' * 64}):
            with self.assertRaisesRegex(ValueError, 'Observed prefix'):
                evidence.parents(self.root, self.pins)

    def test_tf_independent_pins(self):
        for path in ('results/tf3001/lock.json', 'logs/tf3001.exit.json'):
            target = self.root / path
            original = target.read_bytes()
            target.write_bytes(original + b'\n')
            with self.assertRaisesRegex(ValueError, 'TF terminal'):
                evidence.parents(self.root, self.pins)
            target.write_bytes(original)

    def test_drift_and_conservation(self):
        pins = self.pins + ['tx3601', 'a' * 64, 'b' * 64, sha(self.blob)]
        full = evidence.parents(self.root, pins)
        doc = corpus.audit(self.root, *self.pins, self.blob, pins[-1], lambda: None)
        self.assertEqual(evidence.decision(doc, full, pins), 'documents_verified')
        stats = doc['replay']
        for key in ('support_drift', 'amplitude_drift'):
            with patch.dict(stats, {key: 1}):
                with self.assertRaisesRegex(ValueError, 'Drift'):
                    evidence.decision(doc, full, pins)
                stats['needs_review'] = True
                self.assertEqual(evidence.decision(doc, full, pins), 'review_drift')
        stats['distribution']['rare']['postings'] += 1
        with self.assertRaisesRegex(ValueError, 'DF bands'):
            evidence.decision(doc, full, pins)
