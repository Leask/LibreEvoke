"""A score prior excludes all queries in the current block."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import l2_prior_run as runner
from l2_prior import compare, project


class TestPrior(unittest.TestCase):
    def test_entrypoint(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'results').mkdir()
            with (patch.object(runner.base, 'ROOT', root),
                  patch.dict('os.environ', CUDA_VISIBLE_DEVICES='-1'),
                  patch('sys.argv', ['test', 'probe']),
                  patch.object(runner, 'run', return_value=dict(checks=dict(ok=True))),
                  patch('builtins.print') as console):
                runner.main()
            out = root / 'results/probe'
            msg = json.loads(console.call_args.args[0])
            self.assertEqual(msg['receipt'], json.loads((out / 'done.json').read_text())['receipt'])
            self.assertFalse((out / 'failure.json').exists())

    def test_average(self):
        q = np.arange(24).reshape(8, 3)
        sizes = np.tile([2, 3], 4)
        d = np.arange(60).reshape(20, 3)
        all_scores = q @ d.T
        which = np.repeat(np.arange(8), sizes)
        t = all_scores[which, np.arange(len(d))]
        result = project(q, d, t, sizes, 2)
        for j, i in enumerate(which):
            others = np.arange(8) // 2 != i // 2
            prior = all_scores[others, j].mean()
            self.assertAlmostEqual(result['prior'][j], prior)
            self.assertAlmostEqual(result['centered'][j], t[j] - prior)
            self.assertAlmostEqual(result['wrong'][j], all_scores[(i + 4) % 8, j] - prior)

    def test_gate(self):
        a = np.tile([1., 0.], 16)
        z = -a
        data = dict(prior=z, wrong=z, centered=a, dense=z, zero=z)
        self.assertTrue(compare(data, a.astype(int), np.full(16, 2))['eligible'])
        data['dense'] = a
        self.assertFalse(compare(data, a.astype(int), np.full(16, 2))['eligible'])

    def test_bad_rotation(self):
        q = np.ones((6, 3))
        with self.assertRaises(ValueError):
            project(q, q, np.ones(6), np.ones(6, dtype=int), 2)
