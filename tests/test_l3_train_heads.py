"""Prevent silent exchanges between identically shaped weight files."""

from hashlib import sha256
from io import BytesIO
from unittest import TestCase

import numpy as np

from l3_train_audit import PINS
from l3_train_heads import ALPHA, LEARNED, SPARSE, ledger, score_one, validate
from l3_train_pairs import SEEDS
from test_l3_lex_score import fixture
from test_l3_stream import ORDER, stream


def source():
    files, blobs, fits = {}, {}, {}
    for j, name in enumerate(reversed(LEARNED)):
        seed, protect, arm = name.split('-')
        w = np.zeros((128, 128))
        w[0, 0] = (j - 20) / 128
        buf = BytesIO()
        np.save(buf, w, allow_pickle=False)
        blobs[name + '.npy'] = buf.getvalue()
        files[name + '.npy'] = sha256(buf.getvalue()).hexdigest()
        files[name + '.json'] = sha256(b'[]').hexdigest()
        fits[name] = dict(seed=int(seed), protect=bool(int(protect)),
                          arm=arm, norm=abs(w[0, 0]))
    meta = dict(scale=dict(alpha=ALPHA, temperature=.04434809967191162), steps_per_fit=64,
                draw=PINS['ta3103'], features=PINS['tb3101'], files=files, fits=fits,
                schedules={str(s): str(i) for i, s in enumerate(SEEDS)})
    return meta, blobs


class Binding(TestCase):
    def test_lineage_and_role(self):
        for case in ('digest', 'role', 'support', 'missing', 'scale'):
            meta, files = source()
            first, other = [x + '.npy' for x in LEARNED[:2]]
            if case == 'digest':
                files[first] = files[other]
            if case == 'role':
                meta['fits'][LEARNED[0]]['protect'] = True
            if case == 'support':
                meta['fits'][LEARNED[0]]['norm'] = .9
            if case == 'missing':
                del meta['fits'][LEARNED[0]]
            if case == 'scale':
                meta['scale']['alpha'] *= 2
            with self.assertRaises(ValueError):
                validate(meta, files.__getitem__)

    def test_named_outcomes(self):
        meta, files = source()
        model = validate(meta, files.__getitem__)
        self.assertFalse(model.weights.flags.writeable)
        x = np.eye(128)[:2]
        inputs = ([0, 1], [1., 1.], x, x)
        idx = stream(np.eye(2, dtype=np.float16))
        lex = fixture(['z', 'z'])
        results = score_one(model, idx, lex, ORDER, inputs, ['z'], [1, 0], [0, 3])
        self.assertEqual(tuple(results), SPARSE)
        self.assertEqual(results[LEARNED[0]]['ndcg10'], 1.)
        self.assertLess(results[LEARNED[-1]]['ndcg10'], results['frozen']['ndcg10'])
        self.assertEqual(results['frozen']['transport'], 0.)
        self.assertEqual(results['bm25']['semantic_visits'], 0)
        self.assertEqual(results['sae']['lexical_visits'], 0)
        for i, name in enumerate(LEARNED):
            radius = abs(21 - i) / 128
            self.assertAlmostEqual(results[name]['relative_l2'], radius / 2)
            self.assertAlmostEqual(results[name]['transport'], radius / 4)
        sample = [(10, results['frozen']), (3, results['frozen'])]
        view = ledger(sample, np.array([10, 3]))
        np.testing.assert_array_equal(view.visits, [[2, 2], [2, 2]])
        with self.assertRaises(ValueError):
            ledger(sample[::-1], view.topics)
