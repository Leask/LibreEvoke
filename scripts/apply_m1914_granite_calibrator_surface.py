#!/usr/bin/env python3
"""Apply the selected M1914 calibrator to a frozen Granite surface."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

import prepare_m1910_latent_terms_bmp_surface as native
import prepare_m1913_granite_sparse_bmp_surface as granite
from train_m1914_granite_fixed_support_calibrator import SCHEMA as TRAIN_SCHEMA


SCHEMA = "m1914_granite_calibrated_bmp_surface_v1"
PARTIAL_SCHEMA = "m1914_granite_calibrated_bmp_surface_partial_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-surface", type=Path, required=True)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-k", type=int, default=1_000)
    return parser.parse_args()


def load_calibrator(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("schema") != TRAIN_SCHEMA:
        raise ValueError("invalid M1914 calibration summary")
    if summary.get("decision") != "authorize_complete_fiqa_fixed_support_replay":
        raise ValueError("M1914 calibration is not authorized for FiQA")
    artifact_name = summary.get("selected_artifact")
    if not artifact_name:
        raise ValueError("M1914 selected calibrator is missing")
    artifact = np.load(root / artifact_name)
    branch = str(artifact["branch"].item())
    if branch != summary.get("selected_branch"):
        raise ValueError("M1914 selected branch mismatch")
    payload = {
        "branch": branch,
        "gamma_query": float(artifact["gamma_query"]),
        "gamma_document": float(artifact["gamma_document"]),
        "score_scale": float(artifact["score_scale"]),
        "term_log_scale": artifact["term_log_scale"].astype(np.float32),
    }
    if payload["term_log_scale"].shape != (granite.VOCABULARY_SIZE,):
        raise ValueError("M1914 term scale shape mismatch")
    return summary, payload


def transform_surface(
    matrix: sparse.csr_matrix,
    *,
    gamma: float,
    term_log_scale: np.ndarray,
    global_scale: float,
) -> sparse.csr_matrix:
    if not 0.5 <= gamma <= 2.0:
        raise ValueError("M1914 gamma is outside the contract")
    if not np.isfinite(term_log_scale).all():
        raise ValueError("M1914 term scales are not finite")
    if float(np.abs(term_log_scale).max(initial=0.0)) > 1.000001:
        raise ValueError("M1914 term scales exceed the contract")
    if not np.isfinite(global_scale) or global_scale <= 0.0:
        raise ValueError("M1914 global scale is invalid")
    transformed = matrix.copy().astype(np.float32)
    original_indices = transformed.indices.copy()
    original_indptr = transformed.indptr.copy()
    term_scale = np.exp(0.5 * term_log_scale[transformed.indices])
    transformed.data = (
        np.power(transformed.data, gamma, dtype=np.float32)
        * term_scale
        * np.float32(global_scale)
    ).astype(np.float32, copy=False)
    if (
        not np.array_equal(transformed.indices, original_indices)
        or not np.array_equal(transformed.indptr, original_indptr)
        or transformed.nnz != matrix.nnz
    ):
        raise RuntimeError("M1914 changed frozen support")
    if not np.isfinite(transformed.data).all() or np.any(transformed.data <= 0.0):
        raise RuntimeError("M1914 produced invalid active impacts")
    return transformed


def prepare_staging(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    staging = output_dir.with_name(f"{output_dir.name}.partial")
    marker = staging / "partial.json"
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unowned M1914 staging: {staging}") from exc
        if (
            payload.get("schema") != PARTIAL_SCHEMA
            or payload.get("target") != str(output_dir.resolve())
        ):
            raise RuntimeError(f"invalid M1914 staging marker: {marker}")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {"schema": PARTIAL_SCHEMA, "target": str(output_dir.resolve())},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return staging


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]


def write_surface(
    args: argparse.Namespace,
    *,
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    document_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    calibration_summary: Mapping[str, Any],
    calibrator: Mapping[str, Any],
) -> None:
    rankings = native.rank_sparse(
        documents,
        queries,
        document_ids,
        candidate_k=args.candidate_k,
    )
    quality = native.evaluate_quality(query_ids, rankings, qrels)
    staging = prepare_staging(args.output_dir)
    sparse.save_npz(staging / "fiqa.documents.npz", documents, compressed=True)
    sparse.save_npz(staging / "fiqa.queries.npz", queries, compressed=True)
    (staging / "fiqa.document_ids.txt").write_text(
        "\n".join(document_ids) + "\n",
        encoding="utf-8",
    )
    (staging / "fiqa.query_ids.txt").write_text(
        "\n".join(query_ids) + "\n",
        encoding="utf-8",
    )
    (staging / "fiqa.quality_qrels.json").write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    reference = {
        "schema": f"{SCHEMA}_float_reference_v1",
        "datasets": [{"dataset": "fiqa", "splade": {"quality": quality}}],
    }
    (staging / "float_reference.json").write_text(
        json.dumps(reference, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    term_log_scale = calibrator["term_log_scale"]
    payload = {
        "schema": SCHEMA,
        "parent": native.file_signature(args.parent_surface / "summary.json"),
        "calibration": {
            "summary": native.file_signature(
                args.calibration_root / "summary.json"
            ),
            "artifact": native.file_signature(
                args.calibration_root / calibration_summary["selected_artifact"]
            ),
            "branch": calibrator["branch"],
            "gamma_query": calibrator["gamma_query"],
            "gamma_document": calibrator["gamma_document"],
            "score_scale": calibrator["score_scale"],
            "nonzero_term_log_scales": int(np.count_nonzero(term_log_scale)),
            "maximum_absolute_term_log_scale": float(
                np.abs(term_log_scale).max(initial=0.0)
            ),
        },
        "surface": {
            "documents": granite.sparse_statistics(documents),
            "queries": granite.sparse_statistics(queries),
            "support_identity": 1.0,
        },
        "quality": quality,
        "selection_surface": "query_disjoint_msmarco_teacher_rows",
        "fiqa_used_for_selection": False,
        "support_changed": False,
    }
    (staging / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (staging / "partial.json").unlink()
    os.replace(staging, args.output_dir)


def main() -> None:
    args = parse_args()
    if args.candidate_k != 1_000:
        raise ValueError("M1914 candidate-k is locked to 1000")
    calibration_summary, calibrator = load_calibrator(args.calibration_root)
    documents = sparse.load_npz(args.parent_surface / "fiqa.documents.npz").tocsr()
    queries = sparse.load_npz(args.parent_surface / "fiqa.queries.npz").tocsr()
    document_ids = read_ids(args.parent_surface / "fiqa.document_ids.txt")
    query_ids = read_ids(args.parent_surface / "fiqa.query_ids.txt")
    qrels = json.loads(
        (args.parent_surface / "fiqa.quality_qrels.json").read_text(
            encoding="utf-8"
        )
    )
    calibrated_documents = transform_surface(
        documents,
        gamma=calibrator["gamma_document"],
        term_log_scale=calibrator["term_log_scale"],
        global_scale=1.0,
    )
    calibrated_queries = transform_surface(
        queries,
        gamma=calibrator["gamma_query"],
        term_log_scale=calibrator["term_log_scale"],
        global_scale=calibrator["score_scale"],
    )
    write_surface(
        args,
        documents=calibrated_documents,
        queries=calibrated_queries,
        document_ids=document_ids,
        query_ids=query_ids,
        qrels=qrels,
        calibration_summary=calibration_summary,
        calibrator=calibrator,
    )
    print(json.dumps({"output": str(args.output_dir)}, sort_keys=True))


if __name__ == "__main__":
    main()
