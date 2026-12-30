"""Reject apparent order gains from a weak control or a hidden cost."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from l2_order_eval import decision
import l2_order_eval as evaluator


class TestOrderGates(unittest.TestCase):
    def setUp(self):
        x = np.full(16, .77)
        self.rows = {k: (x, x, x) for k in ('zero', 'C', 'Permute', 'Grade', 'dense', 'dense_mix')}
        self.rows['Order'] = (x, x + .003, x)
        self.fit = {k: dict(error=.4 if k == 'Order' else .5) for k in self.rows}
        self.result = dict(
            stats={k: dict(strict=.77, known_e_100=.77) for k in self.rows},
            work={k: dict(count=1000, mean=500, p95=800) for k in self.rows})

    def test_teacher_called_after_receipt(self):
        fake = dict(receipt='hash', lock='hash', checks='hash', config={'code': {}},
                    files=dict.fromkeys(evaluator.ARMS), control=evaluator.C_SHA,
                    previous=evaluator.U_SHA, shared='first', params=11264,
                    seed=evaluator.SEED, training_rows=[])
        with (patch.object(evaluator, 'prior'),
              patch.object(evaluator, 'read', return_value=fake),
              patch.object(evaluator, 'digest', return_value='hash'),
              patch.object(evaluator, 'controls', return_value=({}, 'first')),
              patch.object(evaluator.base, 'panel', return_value=(None, None, [], [])),
              patch.object(evaluator, 'artifacts', return_value=(None, None, {})),
              patch.object(evaluator, 'source', side_effect=ValueError('teacher reached')) as reader):
            with self.assertRaisesRegex(ValueError, 'teacher reached'):
                evaluator.evaluate(Path('missing-order-run'))
            reader.assert_called_once_with([], [])

    def test_identity(self):
        self.assertTrue(decision(self.result, self.rows, self.fit)['eligible'])
        self.rows['Permute'] = self.rows['Order']
        self.assertFalse(decision(self.result, self.rows, self.fit)['eligible'])

    def test_missed_fit(self):
        self.fit['Order']['error'] = .5
        d = decision(self.result, self.rows, self.fit)
        self.assertFalse(d['checks']['transfer_fit'])
        self.assertFalse(d['eligible'])

    def test_grade_ablated(self):
        self.rows['Grade'] = self.rows['Order']
        self.assertFalse(decision(self.result, self.rows, self.fit)['checks']['primary'])

    def test_movement_and_cost(self):
        self.result['stats']['Order']['known_e_100'] -= .003
        self.result['work']['Order']['p95'] += 17
        d = decision(self.result, self.rows, self.fit)
        self.assertFalse(d['checks']['retention'])
        self.assertFalse(d['checks']['cost'])
        self.assertFalse(d['eligible'])

    def test_changed_support(self):
        self.rows['Permute'] = tuple(np.full(16, np.nan) for _ in range(3))
        with self.assertRaises(ValueError):
            decision(self.result, self.rows, self.fit)


if __name__ == '__main__':
    unittest.main()
