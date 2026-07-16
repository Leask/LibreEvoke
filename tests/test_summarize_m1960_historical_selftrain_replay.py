from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse


SCRIPT = (
    Path(__file__).parents[1]
    / 'scripts'
    / 'summarize_m1960_historical_selftrain_replay.py'
)
SPEC = importlib.util.spec_from_file_location('m1960_summary', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class M1960SummaryTest(unittest.TestCase):
    def test_historical_audit_keeps_surfaces_separate(self) -> None:
        section = '\n'.join(MODULE.historical_audit_section())

        self.assertIn('not one comparable', section)
        self.assertIn('M130 raw SAE', section)
        self.assertIn('M190 latent+BM25 w=0.5', section)
        self.assertIn('unseen-corpus generalization', section)

    def test_report_labels_hybrid_as_diagnostic(self) -> None:
        payload = {
            'contract': {'matrix_path': 'matrix.json', 'surface_name': 'tiny'},
            'dataset_count': 1,
            'gates': {
                'bm25_principal_metric_wins': 4,
                'hybrid_over_raw_principal_metric_wins': 4,
                'hybrid_over_p2_principal_metric_wins': 4,
                'hybrid_rows_with_material_p2_harm': 0,
                'map_retention_vs_dense': 1.0,
                'quality_pass': True,
                'raw_map_retention_vs_dense': 1.0,
                'raw_recall_retention_vs_dense': 1.0,
                'raw_over_p2_principal_metric_wins': 0,
                'raw_rows_with_material_p2_harm': 1,
                'recall_retention_vs_dense': 1.0,
                'selftrained_backup_pass': True,
            },
            'macro': {
                method: {
                    metric: 1.0
                    for metric in MODULE.ALL_METRICS
                }
                for method in MODULE.METHODS
            },
            'rows': [{
                'cost': {
                    'document_count': 1,
                    'document_nnz': 1,
                    'index_bytes': 1,
                    'max_df_ratio': 1.0,
                    'query_postings_touched': {'mean': 1.0, 'p95': 1.0},
                },
                'dataset': 'tiny',
                'methods': {
                    method: {
                        **{
                            metric: 1.0
                            for metric in MODULE.ALL_METRICS
                        },
                        'query_latency_ms': {'p50': 1.0, 'p95': 1.0},
                    }
                    for method in MODULE.METHODS
                },
            }],
        }

        report = MODULE.render_report(payload)

        self.assertIn('not evidence for a single physical unified index', report)
        self.assertIn('Self-trained raw-backup gate', report)
        self.assertIn('does not displace P2.1', report)

    def test_report_labels_bmp_as_engine_gate(self) -> None:
        payload = {
            'contract': {'matrix_path': 'matrix.json', 'surface_name': 'tiny'},
            'dataset_count': 1,
            'gates': {
                'bm25_principal_metric_wins': 4,
                'hybrid_over_raw_principal_metric_wins': 4,
                'hybrid_over_p2_principal_metric_wins': 4,
                'hybrid_rows_with_material_p2_harm': 0,
                'map_retention_vs_dense': 1.0,
                'quality_pass': True,
                'raw_map_retention_vs_dense': 1.0,
                'raw_recall_retention_vs_dense': 1.0,
                'raw_over_p2_principal_metric_wins': 0,
                'raw_rows_with_material_p2_harm': 0,
                'recall_retention_vs_dense': 1.0,
                'selftrained_backup_pass': True,
            },
            'macro': {
                method: {metric: 1.0 for metric in MODULE.ALL_METRICS}
                for method in MODULE.METHODS
            },
            'rows': [{
                'cost': {
                    'document_count': 1,
                    'document_nnz': 1,
                    'index_bytes': 1,
                    'max_df_ratio': 1.0,
                    'query_postings_touched': {'mean': 1.0, 'p95': 1.0},
                },
                'dataset': 'tiny',
                'methods': {
                    method: {
                        **{metric: 1.0 for metric in MODULE.ALL_METRICS},
                        'query_latency_ms': {'p50': 1.0, 'p95': 1.0},
                    }
                    for method in MODULE.METHODS
                },
            }],
            'engine_diagnostic': {
                'decision': 'retain_raw',
                'gates': {'quantized_recall_retention': 1.0},
                'quality': {
                    'bmp_minus_float': {'recall_at_100': 0.0},
                },
                'exactness': {
                    'score_multiset_match_ratio': 1.0,
                    'strict_boundary_match_ratio': 1.0,
                },
                'latency': {'bmp': {'p50_ms': 1.0, 'p95_ms': 2.0}},
                'index': {'bytes_per_document': 100.0},
            },
        }

        report = MODULE.render_report(payload)

        self.assertIn('Exact BMP Engine Diagnostic', report)
        self.assertIn('not a reason to prune', report)

    def test_posting_touch_stats_use_complete_corpus_df(self) -> None:
        documents = sparse.csr_matrix(
            np.asarray(
                [
                    [1.0, 1.0, 0.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            )
        )
        queries = sparse.csr_matrix(
            np.asarray(
                [
                    [1.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            )
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sparse.save_npz(root / 'tiny.sae.documents.npz', documents)
            sparse.save_npz(root / 'tiny.sae.queries.npz', queries)
            stats = MODULE.posting_touch_stats(root, dataset='tiny')

        self.assertEqual(stats['maximum'], 3)
        self.assertAlmostEqual(stats['mean'], 2.5)
        self.assertAlmostEqual(stats['p50'], 2.5)
        self.assertAlmostEqual(stats['p95'], 2.95)


if __name__ == '__main__':
    unittest.main()
