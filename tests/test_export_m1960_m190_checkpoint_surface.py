from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse


SCRIPT = (
    Path(__file__).parents[1]
    / 'scripts'
    / 'export_m1960_m190_checkpoint_surface.py'
)
SPEC = importlib.util.spec_from_file_location('m1960_export', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeTensor:
    def __init__(self, values: list[float] | list[int]) -> None:
        self.values = np.asarray(values)

    def cpu(self) -> FakeTensor:
        return self

    def __array__(self, dtype: np.dtype | None = None) -> np.ndarray:
        return np.asarray(self.values, dtype=dtype)


class M1960ExportTest(unittest.TestCase):
    def test_bm25_math_matches_historical_formula(self) -> None:
        self.assertAlmostEqual(MODULE.query_tf(2.0, 8.0), 1.8)
        self.assertEqual(MODULE.query_tf(-1.0, 8.0), 0.0)
        expected = math.log(1.0 + (10 - 2 + 0.5) / (2 + 0.5))
        self.assertAlmostEqual(MODULE.bm25_idf(2, 10), expected)

    def test_vectors_to_csr_sorts_and_preserves_impacts(self) -> None:
        vectors = [
            SimpleNamespace(
                indices=FakeTensor([3, 1]),
                values=FakeTensor([0.3, 0.1]),
            ),
            SimpleNamespace(
                indices=FakeTensor([2]),
                values=FakeTensor([0.5]),
            ),
        ]
        matrix = MODULE.vectors_to_csr(vectors, feature_dim=5)

        self.assertEqual(matrix.shape, (2, 5))
        self.assertEqual(matrix.indices.tolist(), [1, 3, 2])
        np.testing.assert_allclose(matrix.data, [0.1, 0.3, 0.5])

    def test_latent_surface_preserves_support(self) -> None:
        documents = sparse.csr_matrix(
            np.asarray(
                [
                    [0.5, 0.0, 0.2],
                    [0.4, 0.3, 0.0],
                ],
                dtype=np.float32,
            )
        )
        queries = sparse.csr_matrix(
            np.asarray([[0.7, 0.0, 0.1]], dtype=np.float32)
        )

        latent_documents, latent_queries, df = (
            MODULE.build_latent_binary_surfaces(
                documents,
                queries,
                query_k3=8.0,
            )
        )

        self.assertEqual(df.tolist(), [2, 1, 1])
        self.assertEqual(
            latent_documents.indices.tolist(),
            documents.indices.tolist(),
        )
        self.assertEqual(
            latent_queries.indices.tolist(),
            queries.indices.tolist(),
        )
        expected_idf = MODULE.bm25_idf(2, 2)
        self.assertAlmostEqual(float(latent_documents[0, 0]), expected_idf)
        self.assertAlmostEqual(
            float(latent_queries[0, 0]),
            MODULE.query_tf(0.7, 8.0),
            places=6,
        )

    def test_positive_qrels_exclude_zero_relevance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'qrels.json'
            path.write_text(
                json.dumps({
                    'q1': {'d1': 1, 'd2': 0},
                    'q2': {'d3': 2},
                    'q3': {'d4': 0},
                }),
                encoding='utf-8',
            )

            query_ids, document_ids, pairs = (
                MODULE.read_positive_qrels(path)
            )

        self.assertEqual(query_ids, {'q1', 'q2'})
        self.assertEqual(document_ids, {'d1', 'd3'})
        self.assertEqual(pairs, 2)

    def test_query_jsonl_keeps_text_and_sparse_impacts(self) -> None:
        matrix = sparse.csr_matrix(
            np.asarray([[0.0, 0.4, 0.2]], dtype=np.float32)
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'queries.jsonl'
            MODULE.write_query_atoms(
                path,
                query_ids=['q1'],
                query_texts=['original query'],
                matrix=matrix,
                dataset='tiny',
                route='m1960_test',
            )
            row = json.loads(path.read_text(encoding='utf-8'))

        self.assertEqual(row['id'], 'q1')
        self.assertEqual(row['text'], 'original query')
        self.assertEqual(row['atom_ids'], [1, 2])
        np.testing.assert_allclose(row['atom_impacts'], [0.4, 0.2])


if __name__ == '__main__':
    unittest.main()
