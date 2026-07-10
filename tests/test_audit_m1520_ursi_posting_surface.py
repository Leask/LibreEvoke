from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'audit_m1520_ursi_posting_surface.py'
SPEC = importlib.util.spec_from_file_location('m1520_surface', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def row(row_id: str, keys: list[object], weights: list[float]):
    return MODULE.SparseRow(
        row_id=row_id,
        keys=tuple(MODULE.canonical_key(key) for key in keys),
        weights=tuple(weights),
    )


class AuditM1520URSISurfaceTest(unittest.TestCase):
    def test_exact_union_supports_routes_and_background(self) -> None:
        documents = [
            row('d1', [['c1', 0], '__background__'], [2.0, 10.0]),
            row('d2', [['c2', 1]], [1.0]),
            row('d3', [['c1', 0], ['c2', 1]], [1.0, 1.0]),
        ]
        queries = [
            row('q1', [['c1', 0], '__background__'], [1.0, 20.0]),
        ]

        result = MODULE.evaluate_surface(
            documents,
            queries,
            document_k=2,
            query_k=2,
            candidate_k=10,
        )

        self.assertEqual(result['index']['total_postings'], 4)
        self.assertAlmostEqual(result['index']['max_df_ratio'], 2 / 3)
        self.assertEqual(
            result['index']['background_per_document_mean'],
            1 / 3,
        )
        self.assertEqual(result['query_rows'][0]['touched_docs'], 2)
        self.assertEqual(result['query_rows'][0]['touched_postings'], 2)
        self.assertAlmostEqual(result['summary']['touch_ratio_mean'], 2 / 3)

    def test_residual_recovery_uses_dense_recoverable_bm25_misses(self) -> None:
        documents = [
            row('d1', ['noise'], [1.0]),
            row('d2', ['semantic'], [2.0]),
            row('d3', ['semantic'], [1.0]),
        ]
        queries = [row('q1', ['semantic'], [1.0])]
        qrels = {'q1': {'d2': 1.0, 'd3': 1.0}}
        bm25 = {'q1': ['d1', 'd3']}
        dense = {'q1': ['d2', 'd3']}

        result = MODULE.evaluate_surface(
            documents,
            queries,
            qrels=qrels,
            bm25_rankings=bm25,
            dense_rankings=dense,
            document_k=1,
            query_k=1,
            candidate_k=2,
        )
        residual = result['summary']['residual']

        self.assertEqual(residual['dense_recoverable_bm25_miss'], 1)
        self.assertEqual(residual['semantic_recovered_bm25_miss'], 1)
        self.assertEqual(residual['residual_recovery_micro'], 1.0)
        self.assertEqual(residual['unified_candidate_upper_bound_micro'], 1.0)

    def test_document_and_query_topk_are_applied_after_background(self) -> None:
        documents = [
            row('d1', ['__null__', 'a', 'b'], [100.0, 2.0, 1.0]),
            row('d2', ['b'], [3.0]),
        ]
        queries = [row('q1', ['__null__', 'a', 'b'], [100.0, 2.0, 1.0])]

        result = MODULE.evaluate_surface(
            documents,
            queries,
            document_k=1,
            query_k=1,
            candidate_k=10,
        )

        self.assertEqual(result['index']['total_postings'], 2)
        self.assertEqual(result['query_rows'][0]['candidate_count'], 1)
        self.assertEqual(result['query_rows'][0]['touched_docs'], 1)

    def test_parse_rejects_duplicate_keys_and_negative_impacts(self) -> None:
        with self.assertRaisesRegex(ValueError, 'duplicate posting keys'):
            MODULE.parse_sparse_row(
                {'id': 'x', 'keys': ['a', 'a'], 'weights': [1.0, 2.0]},
                Path('rows.jsonl'),
            )
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            MODULE.parse_sparse_row(
                {'id': 'x', 'keys': ['a'], 'weights': [-1.0]},
                Path('rows.jsonl'),
            )

    def test_parse_accepts_existing_atom_artifact_shape(self) -> None:
        parsed = MODULE.parse_sparse_row(
            {
                'id': 'd1',
                'atom_ids': [10, 20],
                'atom_impacts': [0.5, 0.25],
            },
            Path('atoms.jsonl'),
        )

        self.assertEqual(parsed.keys, ('10', '20'))
        self.assertEqual(parsed.weights, (0.5, 0.25))

    def test_qrels_do_not_change_posting_cost(self) -> None:
        documents = [row('d1', ['a'], [1.0]), row('d2', ['b'], [1.0])]
        queries = [row('q1', ['a'], [1.0])]
        without_qrels = MODULE.evaluate_surface(documents, queries)
        with_qrels = MODULE.evaluate_surface(
            documents,
            queries,
            qrels={'q1': {'d1': 1.0}},
        )

        self.assertEqual(without_qrels['index'], with_qrels['index'])
        self.assertEqual(
            without_qrels['summary']['touch_ratio_mean'],
            with_qrels['summary']['touch_ratio_mean'],
        )

    def test_native_beir15_ids_are_canonicalized_explicitly(
        self,
    ) -> None:
        path = Path(self.id().replace('.', '_') + '.jsonl')
        try:
            path.write_text(
                json.dumps(
                    {
                        'query_id': 'beir15:nfcorpus:q:q1',
                        'doc_ids': ['beir15:nfcorpus:d:d1'],
                    }
                )
                + '\n',
                encoding='utf-8',
            )

            rankings = MODULE.load_rankings(path, 'nfcorpus')

            self.assertEqual(rankings, {'q1': ['d1']})
        finally:
            path.unlink(missing_ok=True)


if __name__ == '__main__':
    unittest.main()
