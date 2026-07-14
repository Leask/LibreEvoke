from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from scripts.audit_m1918_checkpoint_surface import run


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload) + '\n', encoding='utf-8')


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def build_surface(tmp_path: Path) -> Namespace:
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.write_bytes(b'checkpoint')
    documents = tmp_path / 'documents.npz'
    queries = tmp_path / 'queries.npz'
    sparse.save_npz(
        documents,
        sparse.csr_matrix(
            (
                np.asarray([1.0], dtype=np.float32),
                np.asarray([7], dtype=np.int32),
                np.asarray([0, 1], dtype=np.int32),
            ),
            shape=(1, 30522),
        ),
    )
    sparse.save_npz(
        queries,
        sparse.csr_matrix(
            (
                np.asarray([2.0], dtype=np.float32),
                np.asarray([7], dtype=np.int32),
                np.asarray([0, 1], dtype=np.int32),
            ),
            shape=(1, 30522),
        ),
    )
    baseline_documents = tmp_path / 'baseline-documents.jsonl'
    candidate_documents = tmp_path / 'candidate-documents.jsonl'
    baseline_queries = tmp_path / 'baseline-queries.jsonl'
    candidate_queries = tmp_path / 'candidate-queries.jsonl'
    write_jsonl(
        baseline_documents,
        [{
            'id': 'beir15:fiqa:d:doc-1',
            'text': 'same document',
            'embedding': [1.0, 2.0],
        }],
    )
    write_jsonl(
        candidate_documents,
        [{'id': 'doc-1', 'text': 'same document'}],
    )
    write_jsonl(
        baseline_queries,
        [{'id': 'beir15:fiqa:q:q-1', 'text': 'same query'}],
    )
    write_jsonl(
        candidate_queries,
        [{'id': 'q-1', 'text': 'same query'}],
    )
    (baseline / 'fiqa.document_ids.txt').write_text(
        'doc-1\n',
        encoding='utf-8',
    )
    (baseline / 'fiqa.query_ids.txt').write_text('q-1\n', encoding='utf-8')
    write_json(
        baseline / 'manifest.json',
        {
            'dataset': 'fiqa',
            'documents': {'path': str(documents)},
            'queries': {'path': str(queries)},
            'source_documents': {'path': str(baseline_documents)},
            'source_queries': {'path': str(baseline_queries)},
            'cache_manifests': {
                kind: {
                    'input': {'size': 1},
                    'model_weights': {'size': 100},
                }
                for kind in ('documents', 'queries')
            },
        },
    )
    checkpoint_row = {
        'path': '/remote/checkpoint.pt',
        'size': checkpoint.stat().st_size,
        'mtime_ns': 1,
    }
    for kind in ('documents', 'queries'):
        write_json(
            tmp_path / f'{kind}.manifest.json',
            {
                'input': {'size': 2},
                'max_length': 256 if kind == 'documents' else 128,
                'model_weights': {'size': 100},
                'zero_special_token_dimensions': True,
                'checkpoint': checkpoint_row,
            },
        )
        manifest_path = tmp_path / f'{kind}.manifest.json'
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
        source = (
            candidate_documents if kind == 'documents' else candidate_queries
        )
        payload['input']['size'] = source.stat().st_size
        write_json(manifest_path, payload)
    return Namespace(
        dataset='fiqa',
        documents=documents,
        queries=queries,
        documents_manifest=tmp_path / 'documents.manifest.json',
        queries_manifest=tmp_path / 'queries.manifest.json',
        candidate_documents_source=candidate_documents,
        candidate_queries_source=candidate_queries,
        baseline_surface=baseline,
        checkpoint=checkpoint,
        output=tmp_path / 'audit.json',
    )


def test_run_accepts_semantically_equal_different_serializations(
    tmp_path: Path,
) -> None:
    args = build_surface(tmp_path)
    payload = run(args)

    assert payload['decision'] == 'validated_m1918_checkpoint_surface'
    assert payload['source_identity']['documents']['baseline']['rows'] == 1
    assert payload['surface_delta']['documents']['support_cosine_mean'] == 1.0


def test_run_rejects_changed_text(tmp_path: Path) -> None:
    args = build_surface(tmp_path)
    write_jsonl(
        args.candidate_documents_source,
        [{'id': 'doc-1', 'text': 'fake document'}],
    )

    with pytest.raises(ValueError, match='canonical content mismatch'):
        run(args)
