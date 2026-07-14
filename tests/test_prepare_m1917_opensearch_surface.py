from __future__ import annotations

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'prepare_m1917_opensearch_surface.py'
SPEC = importlib.util.spec_from_file_location('m1917_surface', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def test_packages_full_shape_surface(tmp_path: Path) -> None:
    documents_jsonl = tmp_path / 'documents.jsonl'
    queries_jsonl = tmp_path / 'queries.jsonl'
    qrels = tmp_path / 'quality_qrels.json'
    write_jsonl(documents_jsonl, [{'id': 'd1', 'text': 'document'}])
    write_jsonl(queries_jsonl, [{'id': 'q1', 'text': 'query'}])
    qrels.write_text(json.dumps({'q1': {'d1': 1.0}}), encoding='utf-8')
    documents = tmp_path / 'documents.npz'
    queries = tmp_path / 'queries.npz'
    sparse.save_npz(
        documents,
        sparse.csr_matrix(
            (np.asarray([0.5]), ([0], [1])),
            shape=(1, 30522),
        ),
    )
    sparse.save_npz(
        queries,
        sparse.csr_matrix(
            (np.asarray([0.7]), ([0], [1])),
            shape=(1, 30522),
        ),
    )
    document_manifest = tmp_path / 'documents.manifest.json'
    query_manifest = tmp_path / 'queries.manifest.json'
    document_manifest.write_text(json.dumps({
        'input': {'size': documents_jsonl.stat().st_size},
        'max_length': 256,
        'zero_special_token_dimensions': True,
    }), encoding='utf-8')
    query_manifest.write_text(json.dumps({
        'input': {'size': queries_jsonl.stat().st_size},
        'max_length': 128,
        'zero_special_token_dimensions': True,
    }), encoding='utf-8')
    output = tmp_path / 'output'
    result = MODULE.run(Namespace(
        dataset='fiqa',
        documents=documents,
        queries=queries,
        documents_manifest=document_manifest,
        queries_manifest=query_manifest,
        documents_jsonl=documents_jsonl,
        queries_jsonl=queries_jsonl,
        qrels=qrels,
        output_dir=output,
    ))
    assert result['document_count'] == 1
    assert result['query_count'] == 1
    assert (output / 'fiqa.document_ids.txt').read_text() == 'd1\n'
    assert (output / 'fiqa.query_ids.txt').read_text() == 'q1\n'
