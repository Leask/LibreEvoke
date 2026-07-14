from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "prepare_m1912_external_splare_bmp_surface.py"
SPEC = importlib.util.spec_from_file_location("m1912_surface", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_load_sparse_jsonl_sorts_dimensions(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    write_jsonl(
        path,
        [
            {
                "id": "d1",
                "dimensions": [3, 1],
                "weights": [0.5, 2.0],
            },
            {
                "id": "d2",
                "dimensions": [2],
                "weights": [1.5],
            },
        ],
    )

    row_ids, matrix = MODULE.load_sparse_jsonl(path, vocabulary_size=8)

    assert row_ids == ["d1", "d2"]
    assert matrix.shape == (2, 8)
    assert matrix.getrow(0).indices.tolist() == [1, 3]
    assert np.allclose(matrix.getrow(0).data, [2.0, 0.5])


def test_load_sparse_jsonl_rejects_duplicate_dimensions(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    write_jsonl(
        path,
        [
            {
                "id": "d1",
                "dimensions": [1, 1],
                "weights": [1.0, 2.0],
            }
        ],
    )

    with pytest.raises(ValueError, match="dimensions"):
        MODULE.load_sparse_jsonl(path, vocabulary_size=8)


def test_compact_shared_vocabulary_preserves_postings_and_scores() -> None:
    documents = sparse.csr_matrix(
        (
            np.asarray([2.0, 0.5, 1.5], dtype=np.float32),
            np.asarray([1, 7, 3], dtype=np.int32),
            np.asarray([0, 2, 3], dtype=np.int64),
        ),
        shape=(2, 8),
    )
    queries = sparse.csr_matrix(
        (
            np.asarray([4.0, 3.0], dtype=np.float32),
            np.asarray([1, 3], dtype=np.int32),
            np.asarray([0, 1, 2], dtype=np.int64),
        ),
        shape=(2, 8),
    )

    compact_documents, compact_queries, term_ids = (
        MODULE.compact_shared_vocabulary(documents, queries)
    )

    assert term_ids.tolist() == [1, 3, 7]
    assert compact_documents.shape == (2, 3)
    assert compact_queries.shape == (2, 3)
    assert compact_documents.nnz == documents.nnz
    assert compact_queries.nnz == queries.nnz
    assert np.allclose(
        (queries @ documents.T).toarray(),
        (compact_queries @ compact_documents.T).toarray(),
    )


def test_prepare_staging_restarts_owned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / "surface"
    staging = tmp_path / "surface.partial"
    staging.mkdir()
    (staging / "partial.json").write_text(
        json.dumps(
            {
                "schema": MODULE.PARTIAL_SCHEMA,
                "target": str(output_dir.resolve()),
            }
        ),
        encoding="utf-8",
    )
    discard = staging / "discard.npz"
    discard.write_text("partial", encoding="utf-8")

    actual = MODULE.prepare_staging(output_dir)

    assert actual == staging
    assert not discard.exists()


def test_prepare_staging_rejects_unowned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / "surface"
    staging = tmp_path / "surface.partial"
    staging.mkdir()
    (staging / "unrelated.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(RuntimeError, match="unowned"):
        MODULE.prepare_staging(output_dir)

    assert (staging / "unrelated.txt").read_text(encoding="utf-8") == "keep"
