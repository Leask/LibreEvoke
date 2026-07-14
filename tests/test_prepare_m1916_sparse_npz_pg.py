from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'prepare_m1916_sparse_npz_pg.py'
SPEC = importlib.util.spec_from_file_location('m1916_sparse_publish', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_prefixed_id_is_idempotent() -> None:
    prefix = 'beir15:fiqa:d:'
    assert MODULE.prefixed_id('42', prefix) == f'{prefix}42'
    assert MODULE.prefixed_id(f'{prefix}42', prefix) == f'{prefix}42'


def test_row_payload_sorts_indices_and_preserves_impacts() -> None:
    row = sparse.csr_matrix(
        (
            np.asarray([0.4, 0.2], dtype=np.float32),
            np.asarray([3, 1], dtype=np.int32),
            np.asarray([0, 2], dtype=np.int32),
        ),
        shape=(1, 5),
    )
    atom_ids, impacts = MODULE.row_payload(row)
    assert atom_ids == [1, 3]
    assert impacts == pytest.approx([0.2, 0.4])


@pytest.mark.parametrize('impact', [0.0, -0.1, float('nan')])
def test_row_payload_rejects_invalid_impacts(impact: float) -> None:
    row = sparse.csr_matrix(
        (
            np.asarray([impact]),
            np.asarray([1]),
            np.asarray([0, 1]),
        ),
        shape=(1, 3),
    )
    with pytest.raises(ValueError, match='non-positive impact'):
        MODULE.row_payload(row)


def test_write_queries_records_requested_route(tmp_path: Path) -> None:
    matrix = sparse.csr_matrix(
        np.asarray([[0.0, 0.5, 0.0]], dtype=np.float32),
    )
    output = tmp_path / 'queries.jsonl'
    MODULE.write_queries(
        matrix=matrix,
        query_ids=['q1'],
        output=output,
        prefix='prefix:',
        dataset='fiqa',
        route='opensearch_sparse_v2',
    )
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['id'] == 'prefix:q1'
    assert payload['metadata']['route'] == 'opensearch_sparse_v2'
