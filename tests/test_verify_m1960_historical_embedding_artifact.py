from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / 'scripts'
    / 'verify_m1960_historical_embedding_artifact.py'
)
SPEC = importlib.util.spec_from_file_location('m1960_historical_verify', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class M1960HistoricalEmbeddingArtifactTest(unittest.TestCase):
    def make_artifact(self, root: Path) -> dict[str, Path]:
        documents = root / 'documents.jsonl'
        queries = root / 'queries.jsonl'
        qrels = root / 'quality_qrels.json'
        summary = root / 'official_prepare_summary.json'
        document_rows = [
            {
                'embedding': [float(index), 1.0, -1.0, 0.0],
                'id': f'beir15:tiny:d:{index}',
                'metadata': {'beir_dataset': 'tiny'},
                'text': f'document {index}',
            }
            for index in range(3)
        ]
        documents.write_text(
            ''.join(json.dumps(row) + '\n' for row in document_rows),
            encoding='utf-8',
        )
        query_rows = [
            {
                'embedding': [1.0, 2.0, 3.0, 4.0],
                'id': 'beir15:tiny:q:7',
                'metadata': {'beir_dataset': 'tiny'},
                'text': 'query',
            }
        ]
        queries.write_text(
            ''.join(json.dumps(row) + '\n' for row in query_rows),
            encoding='utf-8',
        )
        qrels.write_text(
            json.dumps({'beir15:tiny:q:7': {'beir15:tiny:d:1': 1.0}}),
            encoding='utf-8',
        )
        summary.write_text(
            json.dumps({
                'dataset': 'tiny',
                'doc_ids_in_materialized_root': 3,
                'embedded_query_dim': 4,
                'embedded_query_rows': 1,
                'linked_documents_jsonl': (
                    '/home/huoju/leask/runs/m150-beir-full-pplx/'
                    'tiny/documents.jsonl'
                ),
                'materialized_qrels': 1,
                'materialized_queries': 1,
                'missing_doc_qrels': 0,
                'missing_qrel_queries_after_embedding': 0,
                'missing_query_qrels': 0,
                'split': 'test',
            }),
            encoding='utf-8',
        )
        return {
            'documents': documents,
            'prepare_summary': summary,
            'qrels': qrels,
            'queries': queries,
        }

    def verify(self, paths: dict[str, Path]) -> dict[str, object]:
        query_id_digest = hashlib.sha256(
            b'beir15:tiny:q:7\0'
        ).hexdigest()
        return MODULE.verify_artifact(
            **paths,
            dataset='tiny',
            expected_document_rows=3,
            expected_document_size=paths['documents'].stat().st_size,
            expected_documents_sha256=MODULE.sha256_file(paths['documents']),
            expected_query_rows=1,
            expected_qrel_pairs=1,
            expected_query_id_digest=query_id_digest,
            expected_queries_sha256=MODULE.sha256_file(paths['queries']),
            expected_qrels_sha256=MODULE.sha256_file(paths['qrels']),
            embedding_dim=4,
            sample_every=1,
            progress_every=0,
        )

    def test_valid_artifact_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = self.make_artifact(Path(temporary))
            result = self.verify(paths)

        self.assertEqual(
            result['decision'],
            'accept_recovered_historical_artifact',
        )
        self.assertEqual(result['documents']['rows'], 3)
        self.assertEqual(result['documents']['qrel_document_rows_verified'], 1)

    def test_document_id_drift_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = self.make_artifact(Path(temporary))
            payload = paths['documents'].read_text(encoding='utf-8')
            paths['documents'].write_text(
                payload.replace('beir15:tiny:d:1', 'beir15:tiny:d:9'),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'embedding row id mismatch'):
                self.verify(paths)

    def test_embedding_dimension_drift_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = self.make_artifact(Path(temporary))
            rows = [
                json.loads(line)
                for line in paths['documents'].read_text().splitlines()
            ]
            rows[1]['embedding'] = [1.0, 2.0]
            paths['documents'].write_text(
                ''.join(json.dumps(row) + '\n' for row in rows),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'dimension mismatch'):
                self.verify(paths)

    def test_out_of_range_qrel_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = self.make_artifact(Path(temporary))
            paths['qrels'].write_text(
                json.dumps({
                    'beir15:tiny:q:7': {'beir15:tiny:d:99': 1.0},
                }),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'out of range'):
                self.verify(paths)


if __name__ == '__main__':
    unittest.main()
