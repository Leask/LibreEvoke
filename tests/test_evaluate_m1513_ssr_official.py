from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SCRIPT = (
    Path(__file__).parents[1]
    / 'scripts'
    / 'evaluate_m1513_ssr_official.py'
)
SPEC = importlib.util.spec_from_file_location('m1513_official_eval', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def sparse(*rows: list[int]) -> SimpleNamespace:
    return SimpleNamespace(indices=np.asarray(rows, dtype=np.int64))


class EvaluateM1513OfficialTest(unittest.TestCase):
    def test_posting_cost_reports_touch_and_candidate_upper_bound(self) -> None:
        documents = [sparse([0, 1]), sparse([2, 3]), sparse([0, 4])]
        queries = [sparse([0]), sparse([2])]
        result = MODULE.posting_cost_metrics(
            queries,
            documents,
            8,
            ['q1', 'q2'],
            {'q1': {'d3'}, 'q2': {'d1', 'd2'}},
            ['d1', 'd2', 'd3'],
        )

        self.assertAlmostEqual(result['mean_touched_document_ratio'], 0.5)
        self.assertAlmostEqual(result['candidate_upper_bound'], 0.75)
        self.assertEqual(result['active_features'], 5)

    def test_decision_requires_safe_quality_gain(self) -> None:
        initial = {
            metric: 0.5 for metric in MODULE.QUALITY_METRICS
        }
        trained = dict(initial)
        trained['recall@100'] = 0.6
        cost = {
            'mean_touched_document_ratio': 0.8,
            'max_df_ratio': 0.7,
        }
        results = {
            'initial': {
                'datasets': {
                    'tiny': {'quality_exact_k32': initial},
                },
            },
            'trained': {
                'datasets': {
                    'tiny': {
                        'quality_exact_k32': trained,
                        'cost_coarse_k4': cost,
                    },
                },
            },
        }

        decision = MODULE.decide(results, 4)

        self.assertTrue(decision['passed'])
        self.assertEqual(decision['dataset_passes'], 1)


if __name__ == '__main__':
    unittest.main()
