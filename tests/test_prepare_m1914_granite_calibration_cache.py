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
SCRIPT = SCRIPTS / "prepare_m1914_granite_calibration_cache.py"
SPEC = importlib.util.spec_from_file_location("m1914_cache", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_load_teacher_rows_preserves_candidate_order(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(
        json.dumps(
            {
                "query": "query",
                "pos": "positive",
                "pos_score": 4.0,
                "negs": [f"negative-{index}" for index in range(8)],
                "neg_scores": list(range(8)),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = MODULE.load_teacher_rows(path, 1)
    assert rows[0]["documents"][0] == "positive"
    assert rows[0]["teacher_scores"] == [4.0, *map(float, range(8))]


def test_load_teacher_rows_rejects_incomplete_candidates(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(
        json.dumps(
            {
                "query": "query",
                "pos": "positive",
                "pos_score": 4.0,
                "negs": ["negative"],
                "neg_scores": [1.0],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid M1914 row"):
        MODULE.load_teacher_rows(path, 1)


def test_overlap_features_preserves_values_and_dimensions() -> None:
    queries = sparse.csr_matrix(
        ([2.0, 3.0], [1, 4], [0, 2]),
        shape=(1, 10),
        dtype=np.float32,
    )
    documents = sparse.csr_matrix(
        (
            [1.0, 5.0, 7.0, 11.0],
            [1, 2, 4, 8],
            [0, 2, 4, 4, 4, 4, 4, 4, 4, 4],
        ),
        shape=(9, 10),
        dtype=np.float32,
    )
    teacher = np.arange(9, dtype=np.float32)[None, :]
    result = MODULE.overlap_features(queries, documents, teacher)
    assert result["term_ids"][0, 0, :2].tolist() == [1, -1]
    assert result["query_values"][0, 0, 0] == 2.0
    assert result["document_values"][0, 0, 0] == 1.0
    assert result["term_ids"][0, 1, :2].tolist() == [4, -1]
    assert result["overlap_counts"].tolist() == [[1, 1, 0, 0, 0, 0, 0, 0, 0]]


def test_overlap_features_rejects_document_shape() -> None:
    queries = sparse.csr_matrix((1, 10), dtype=np.float32)
    documents = sparse.csr_matrix((8, 10), dtype=np.float32)
    teacher = np.zeros((1, 9), dtype=np.float32)
    with pytest.raises(ValueError, match="document row count"):
        MODULE.overlap_features(queries, documents, teacher)
