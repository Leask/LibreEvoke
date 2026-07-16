from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'prepare_m1962_m190_bmp_surface.py'
SPEC = importlib.util.spec_from_file_location('m1962_surface', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_normalize_qrels_adds_frozen_beir15_prefixes() -> None:
    actual = MODULE.normalize_qrels(
        {'q1': {'d1': 2}},
        dataset='fiqa',
        query_ids=('beir15:fiqa:q:q1',),
        document_ids=('beir15:fiqa:d:d1',),
    )

    assert actual == {
        'beir15:fiqa:q:q1': {'beir15:fiqa:d:d1': 2.0}
    }


def test_normalize_qrels_rejects_missing_positive_document() -> None:
    with pytest.raises(ValueError, match='missing documents'):
        MODULE.normalize_qrels(
            {'q1': {'d2': 1}},
            dataset='fiqa',
            query_ids=('beir15:fiqa:q:q1',),
            document_ids=('beir15:fiqa:d:d1',),
        )


def test_validate_sparse_surface_rejects_nonpositive_impact() -> None:
    documents = sparse.csr_matrix(
        np.asarray([[0.0, -1.0]], dtype=np.float32)
    )
    queries = sparse.csr_matrix(
        np.asarray([[0.0, 1.0]], dtype=np.float32)
    )

    with pytest.raises(ValueError, match='must be positive'):
        MODULE.validate_sparse_surface(
            documents,
            queries,
            document_count=1,
            query_count=1,
        )


def test_load_float_reference_reads_nested_native_summary(
    tmp_path: Path,
) -> None:
    path = tmp_path / 'summary.json'
    quality = {
        metric: float(index + 1) / 10.0
        for index, metric in enumerate(MODULE.QUALITY_METRICS)
    }
    path.write_text(
        json.dumps(
            {
                'dataset': 'fiqa',
                'summary': {'query_count': 2, **quality},
            }
        ),
        encoding='utf-8',
    )

    assert MODULE.load_float_reference(
        path,
        dataset='fiqa',
        query_count=2,
    ) == quality


def test_content_signature_is_location_independent(tmp_path: Path) -> None:
    path = tmp_path / 'payload.bin'
    path.write_bytes(b'payload')

    actual = MODULE.content_signature(path)

    assert set(actual) == {'size', 'sha256'}
    assert actual['size'] == 7


def test_prepare_staging_rejects_unowned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / 'surface'
    staging = tmp_path / 'surface.partial'
    staging.mkdir()
    (staging / 'unrelated.txt').write_text('keep', encoding='utf-8')

    with pytest.raises(RuntimeError, match='unowned'):
        MODULE.prepare_staging(output_dir)

    assert (staging / 'unrelated.txt').read_text(encoding='utf-8') == 'keep'
