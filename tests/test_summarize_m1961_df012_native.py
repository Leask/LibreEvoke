from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'summarize_m1961_df012_native.py'
)
SPEC = importlib.util.spec_from_file_location('summarize_m1961', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_row(*, row_loss: float = 0.0) -> dict:
    delta = {metric: 0.0 for metric in MODULE.ALL_METRICS}
    delta['recall_at_100'] = 0.001
    delta['map_at_100'] = row_loss
    metrics = {metric: 0.5 for metric in MODULE.ALL_METRICS}
    return {
        'baseline': metrics,
        'candidate': metrics,
        'cost': {
            'retained_nnz_ratio': 0.9,
            'retained_touch_stats': {'mean': 80.0, 'p95': 85.0},
            'retained_touches': 800,
            'source_touch_stats': {'mean': 100.0, 'p95': 100.0},
            'source_touches': 1000,
            'touch_reduction': {'mean': 0.2, 'p95': 0.15},
            'zero_query_count': 0,
        },
        'dataset': 'toy',
        'delta': delta,
        'identity_pass': True,
        'query_count': 10,
        'query_ids_sha256': 'query-hash',
    }


class SummarizeM1961Tests(unittest.TestCase):
    def test_joint_gate_passes_safe_pareto_row(self) -> None:
        gates = MODULE.evaluate_gates([make_row()])

        self.assertTrue(gates['cost_pass'])
        self.assertTrue(gates['quality_pass'])
        self.assertTrue(gates['overall_pass'])

    def test_joint_gate_rejects_row_level_harm(self) -> None:
        gates = MODULE.evaluate_gates([make_row(row_loss=-0.011)])

        self.assertFalse(gates['row_quality_floor_pass'])
        self.assertFalse(gates['overall_pass'])

    def test_report_identifies_train_free_fixed_policy(self) -> None:
        row = make_row()
        payload = {
            'contract': {'surface_name': 'tiny'},
            'dataset_count': 1,
            'gates': MODULE.evaluate_gates([row]),
            'macro': {
                'baseline': row['baseline'],
                'candidate': row['candidate'],
            },
            'rows': [row],
        }

        report = MODULE.render_report(payload)

        self.assertIn('deterministic, train-free query policy', report)
        self.assertIn('no alternate threshold is selected', report)


if __name__ == '__main__':
    unittest.main()
