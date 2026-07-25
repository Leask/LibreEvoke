from __future__ import annotations

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'materialize_m1972_compact_dense_payload',
    SCRIPTS / 'materialize_m1972_compact_dense_payload.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_embeddings(path: Path, rows: list[tuple[str, list[float]]]) -> None:
    path.write_text(
        ''.join(
            json.dumps({'id': row_id, 'embedding': vector}) + '\n'
            for row_id, vector in rows
        ),
        encoding='utf-8',
    )


def test_materialize_writes_id_bound_packed_payload(tmp_path: Path) -> None:
    documents = tmp_path / 'documents.jsonl'
    queries = tmp_path / 'queries.jsonl'
    document_ids = tmp_path / 'document_ids.txt'
    query_ids = tmp_path / 'query_ids.txt'
    basis = tmp_path / 'basis.npz'
    output = tmp_path / 'artifact'
    write_embeddings(
        documents,
        [('d0', [1.0, 0.0]), ('d1', [0.0, 2.0])],
    )
    write_embeddings(queries, [('q0', [1.0, 1.0])])
    document_ids.write_text('d0\nd1\n', encoding='utf-8')
    query_ids.write_text('q0\n', encoding='utf-8')
    np.savez(
        basis,
        basis=np.eye(2, dtype=np.float32),
        eigenvalues=np.asarray([2.0, 1.0], dtype=np.float64),
    )
    payload = MODULE.materialize(Namespace(
        dataset='toy',
        dense_documents=documents,
        dense_queries=queries,
        projection_basis=basis,
        expected_document_ids=document_ids,
        expected_query_ids=query_ids,
        dimensions=2,
        output_dir=output,
    ))
    assert payload['schema'] == MODULE.SCHEMA
    assert payload['counts'] == {'documents': 2, 'queries': 1}
    assert payload['quantization']['bytes_per_document'] == 5
    assert (output / 'document_codes.u4.bin').read_bytes() == bytes([0x7E, 0xE7])
    assert np.fromfile(
        output / 'document_scales.f32.bin',
        dtype='<f4',
    ).shape == (2,)
    query_values = np.fromfile(
        output / 'query_vectors.f32.bin',
        dtype='<f4',
    )
    assert np.allclose(query_values, [2 ** -0.5, 2 ** -0.5])


def test_materialize_rejects_mismatched_expected_order(tmp_path: Path) -> None:
    actual = ('d0', 'd1')
    expected = tmp_path / 'ids.txt'
    expected.write_text('d1\nd0\n', encoding='utf-8')
    try:
        MODULE.verify_expected_ids(actual, expected, label='document')
    except ValueError as exc:
        assert 'do not match' in str(exc)
    else:
        raise AssertionError('mismatched ID order was accepted')


def test_expected_id_set_mode_accepts_permutation(tmp_path: Path) -> None:
    expected = tmp_path / 'ids.txt'
    expected.write_text('d1\nd0\n', encoding='utf-8')
    identity = MODULE.verify_expected_ids(
        ('d0', 'd1'),
        expected,
        label='document',
        mode='set',
    )
    assert identity is not None
    assert identity['validation_mode'] == 'set'


def test_expected_id_set_mode_rejects_different_corpus(tmp_path: Path) -> None:
    expected = tmp_path / 'ids.txt'
    expected.write_text('d0\nd2\n', encoding='utf-8')
    try:
        MODULE.verify_expected_ids(
            ('d0', 'd1'),
            expected,
            label='document',
            mode='set',
        )
    except ValueError as exc:
        assert 'do not match' in str(exc)
    else:
        raise AssertionError('different ID set was accepted')
