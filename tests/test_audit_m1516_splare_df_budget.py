from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'audit_m1516_splare_df_budget.py'
SPEC = importlib.util.spec_from_file_location('m1516_df_budget', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class AuditM1516Test(unittest.TestCase):
    def test_df_cap_is_applied_before_topk_with_backfill(self) -> None:
        documents = MODULE.SparseMatrix(
            ids=['d1', 'd2', 'd3'],
            dimensions=np.asarray(
                [[0, 1], [0, 2], [3, 4]],
                dtype=np.int32,
            ),
            weights=np.asarray(
                [[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]],
                dtype=np.float32,
            ),
            raw_nonzero=np.asarray([2, 2, 2], dtype=np.int32),
        )
        queries = MODULE.SparseMatrix(
            ids=['q1'],
            dimensions=np.asarray([[0, 1]], dtype=np.int32),
            weights=np.asarray([[2.0, 1.0]], dtype=np.float32),
            raw_nonzero=np.asarray([2], dtype=np.int32),
        )
        source_df = MODULE.source_document_frequency(documents, 5)
        config = MODULE.BudgetConfig('tiny', 1, 1, 0.5, 0.0)
        index = MODULE.build_index(documents, source_df, config)

        ranking, costs, _, active = MODULE.rank_query(
            index,
            queries.dimensions[0],
            queries.weights[0],
            config,
            10,
        )

        self.assertFalse(index.allowed[0])
        self.assertEqual(index.total_postings, 3)
        self.assertEqual(ranking, ['d1'])
        self.assertEqual(costs['touched_docs'], 1)
        self.assertEqual(active, 1)

    def test_gate_rejects_quality_cost_tradeoff(self) -> None:
        rows = []
        baseline = {
            'ndcg_at_10': 1.0,
            'map_at_100': 1.0,
            'recall_at_100': 1.0,
            'mrr_at_20': 1.0,
            'candidate_upper_bound': 1.0,
            'touched_doc_ratio': 1.0,
            'empty_query_ratio': 0.0,
        }
        for dataset in ('a', 'b', 'c'):
            rows.append(
                {
                    'dataset': dataset,
                    'config': {'name': 'baseline_d400_q40'},
                    'summary': baseline,
                }
            )
            for config in MODULE.CONFIGS[1:]:
                summary = dict(baseline)
                summary['ndcg_at_10'] = 0.70
                summary['touched_doc_ratio'] = 0.25
                rows.append(
                    {
                        'dataset': dataset,
                        'config': {'name': config.name},
                        'summary': summary,
                    }
                )

        result = MODULE.gate(
            rows,
            ['a', 'b', 'c'],
            MODULE.CONFIGS,
            2,
        )

        self.assertEqual(
            result['decision'],
            'stop_df_budget_source_construction',
        )
        self.assertIsNone(result['selected'])

    def test_heldout_gate_accepts_locked_candidate(self) -> None:
        baseline = {
            'ndcg_at_10': 1.0,
            'map_at_100': 1.0,
            'recall_at_100': 1.0,
            'mrr_at_20': 1.0,
            'candidate_upper_bound': 1.0,
            'touched_doc_ratio': 1.0,
            'empty_query_ratio': 0.0,
        }
        candidate = dict(baseline)
        candidate['touched_doc_ratio'] = 0.4
        rows = [
            {
                'dataset': 'heldout',
                'config': {'name': 'baseline_d400_q40'},
                'summary': baseline,
            },
            {
                'dataset': 'heldout',
                'config': {'name': 'df15_d128_q32'},
                'summary': candidate,
            },
        ]

        result = MODULE.gate(
            rows,
            ['heldout'],
            MODULE.HELDOUT_DF15_CONFIGS,
            1,
        )

        self.assertEqual(result['selected']['config'], 'df15_d128_q32')


if __name__ == '__main__':
    unittest.main()
