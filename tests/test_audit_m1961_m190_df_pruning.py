from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy import sparse


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1961_m190_df_pruning.py'
)
SPEC = importlib.util.spec_from_file_location('audit_m1961', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AuditM1961Tests(unittest.TestCase):
    def test_query_statistics_filters_high_df_atoms(self) -> None:
        queries = sparse.csr_matrix(np.asarray([
            [3.0, 4.0, 0.0],
            [0.0, 1.0, 2.0],
        ]))
        document_frequency = np.asarray([90, 10, 5], dtype=np.int64)

        result = MODULE.query_statistics(
            queries,
            document_frequency,
            maximum_df=20,
        )

        self.assertEqual(result['zero_query_count'], 0)
        self.assertAlmostEqual(result['query_nnz']['mean'], 1.5)
        self.assertAlmostEqual(result['touches']['mean'], 12.5)
        self.assertAlmostEqual(
            result['l2_mass_retention']['p50'],
            (0.8 + 1.0) / 2.0,
        )

    def test_parse_thresholds_rejects_duplicates(self) -> None:
        with self.assertRaisesRegex(ValueError, 'unique'):
            MODULE.parse_thresholds('0.12,0.12')

    def test_macro_rows_counts_eligible_datasets(self) -> None:
        rows = [
            {'thresholds': [{
                'l1_mass_retention': {'mean': 0.9},
                'l2_mass_retention': {'mean': 0.95},
                'mean_touch_ratio': 0.8,
                'native_replay_warranted': True,
                'zero_query_count': 0,
            }]},
            {'thresholds': [{
                'l1_mass_retention': {'mean': 0.7},
                'l2_mass_retention': {'mean': 0.85},
                'mean_touch_ratio': 0.9,
                'native_replay_warranted': False,
                'zero_query_count': 1,
            }]},
        ]

        result = MODULE.macro_rows(rows, (0.12,))[0]

        self.assertEqual(result['eligible_dataset_count'], 1)
        self.assertAlmostEqual(result['mean_touch_ratio_macro'], 0.85)
        self.assertEqual(result['zero_query_count'], 1)


if __name__ == '__main__':
    unittest.main()
