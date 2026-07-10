from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np


SCRIPT = (
    Path(__file__).parents[1]
    / 'scripts'
    / 'evaluate_m1513_ssr_canary.py'
)
SPEC = importlib.util.spec_from_file_location('m1513_eval', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Sparse:
    def __init__(self, indices: list[list[int]]) -> None:
        self.indices = np.asarray(indices, dtype=np.int32)


class EvaluateM1513Test(unittest.TestCase):
    def test_posting_cost_detects_full_touch_feature(self) -> None:
        documents = [
            Sparse([[0, 1], [0, 2]]),
            Sparse([[0, 3], [0, 4]]),
        ]
        queries = [Sparse([[0, 5]])]

        metrics = MODULE.posting_cost_metrics(queries, documents, 8)

        self.assertEqual(metrics['max_df_ratio'], 1.0)
        self.assertEqual(metrics['mean_touched_document_ratio'], 1.0)
        self.assertEqual(metrics['total_postings'], 8)

    def test_gate_requires_ordering_and_cost(self) -> None:
        initial = {
            'ordering': {'pair_accuracy': 0.5, 'mean_margin': 0.0},
            'reconstruction': {'mse_k': 1.0},
            'cost': {},
        }
        trained = {
            'ordering': {'pair_accuracy': 0.6, 'mean_margin': 0.1},
            'reconstruction': {'mse_k': 0.9},
            'cost': {
                'max_df_ratio': 0.5,
                'mean_touched_document_ratio': 0.5,
            },
            'cost_coarse_k4': {
                'max_df_ratio': 0.5,
                'mean_touched_document_ratio': 0.5,
            },
        }

        decision = MODULE.decide(
            {'initial': initial, 'trained': trained}
        )

        self.assertTrue(decision['passed'])


if __name__ == '__main__':
    unittest.main()
