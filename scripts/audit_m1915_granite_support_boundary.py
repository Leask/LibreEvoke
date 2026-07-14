#!/usr/bin/env python3
"""Audit whether below-boundary Granite support contains heldout signal."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from scipy import sparse

import apply_m1914_granite_calibrator_surface as calibration
import prepare_m1910_latent_terms_bmp_surface as native
import prepare_m1913_granite_sparse_bmp_surface as granite
from prepare_m1914_granite_calibration_cache import (
    CANDIDATES_PER_ROW,
    load_teacher_rows,
    text_rows,
)


SCHEMA = "m1915_granite_support_boundary_audit_v1"
QUERY_EXPANDED = 100
DOCUMENT_EXPANDED = 384


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-rows", type=int, default=1_000)
    parser.add_argument("--query-batch-size", type=int, default=16)
    parser.add_argument("--document-batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--progress-every", type=int, default=1_000)
    return parser.parse_args()


def truncate_rows_by_value(
    matrix: sparse.csr_matrix,
    active_dims: int,
) -> sparse.csr_matrix:
    row_indices: list[np.ndarray] = []
    row_values: list[np.ndarray] = []
    indptr = [0]
    for row_index in range(matrix.shape[0]):
        row = matrix.getrow(row_index)
        if row.nnz > active_dims:
            selected = np.argpartition(row.data, -active_dims)[-active_dims:]
            indices = row.indices[selected]
            values = row.data[selected]
        else:
            indices = row.indices
            values = row.data
        order = np.argsort(indices)
        row_indices.append(indices[order].astype(np.int32, copy=False))
        row_values.append(values[order].astype(np.float32, copy=False))
        indptr.append(indptr[-1] + len(indices))
    result = sparse.csr_matrix(
        (
            np.concatenate(row_values),
            np.concatenate(row_indices),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=matrix.shape,
        dtype=np.float32,
    )
    result.sort_indices()
    return result


def candidate_scores(
    queries: sparse.csr_matrix,
    documents: sparse.csr_matrix,
) -> np.ndarray:
    if documents.shape[0] != queries.shape[0] * CANDIDATES_PER_ROW:
        raise ValueError("M1915 candidate shape mismatch")
    scores = np.zeros(
        (queries.shape[0], CANDIDATES_PER_ROW),
        dtype=np.float32,
    )
    for row_index in range(queries.shape[0]):
        candidates = documents[
            row_index * CANDIDATES_PER_ROW :
            (row_index + 1) * CANDIDATES_PER_ROW
        ]
        scores[row_index] = (candidates @ queries.getrow(row_index).T).toarray()[
            :, 0
        ]
    return scores


def score_metrics(student: np.ndarray, teacher: np.ndarray) -> dict[str, float]:
    student_tensor = torch.from_numpy(student).float()
    teacher_tensor = torch.from_numpy(teacher).float()
    kl = functional.kl_div(
        functional.log_softmax(student_tensor, dim=1),
        functional.softmax(teacher_tensor, dim=1),
        reduction="batchmean",
    )
    return {
        "positive_pairwise": float(
            (student_tensor[:, :1] > student_tensor[:, 1:]).float().mean()
        ),
        "teacher_top1_agreement": float(
            (
                student_tensor.argmax(dim=1) == teacher_tensor.argmax(dim=1)
            ).float().mean()
        ),
        "positive_top1": float(
            (student_tensor.argmax(dim=1) == 0).float().mean()
        ),
        "teacher_kl": float(kl),
    }


def branch_signal(
    metrics: Mapping[str, float],
    baseline: Mapping[str, float],
) -> bool:
    ranking_gain = (
        metrics["positive_pairwise"]
        >= baseline["positive_pairwise"] + 0.005
        or metrics["teacher_top1_agreement"]
        >= baseline["teacher_top1_agreement"] + 0.005
    )
    positive_safe = metrics["positive_top1"] >= baseline["positive_top1"] - 0.005
    return bool(ranking_gain and positive_safe)


def write_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# M1915 Granite Support Boundary Audit",
        "",
        f"Decision: **{payload['decision']}**",
        "",
        "| Surface | Query K | Document K | Pairwise | Teacher top1 | Positive top1 | KL | Signal |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in payload["surfaces"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['name']} | {row['query_active_dims']} | "
            f"{row['document_active_dims']} | "
            f"{metrics['positive_pairwise']:.6f} | "
            f"{metrics['teacher_top1_agreement']:.6f} | "
            f"{metrics['positive_top1']:.6f} | "
            f"{metrics['teacher_kl']:.6f} | {row['one_sided_signal']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.validation_rows != 1_000:
        raise ValueError("M1915A is locked to all M1518 validation rows")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    rows = load_teacher_rows(args.validation_data, args.validation_rows)
    query_rows, document_rows = text_rows(rows, "validation")
    device = torch.device(args.device)
    tokenizer, model = granite.load_model(args.model_path, device)
    expanded_queries = granite.encode_sparse_rows(
        query_rows,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.query_batch_size,
        max_length=granite.MAX_LENGTH,
        active_dims=QUERY_EXPANDED,
        progress_every=args.progress_every,
    )
    expanded_documents = granite.encode_sparse_rows(
        document_rows,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.document_batch_size,
        max_length=granite.MAX_LENGTH,
        active_dims=DOCUMENT_EXPANDED,
        progress_every=args.progress_every,
    )
    official_queries = truncate_rows_by_value(
        expanded_queries,
        granite.QUERY_ACTIVE_DIMS,
    )
    official_documents = truncate_rows_by_value(
        expanded_documents,
        granite.DOCUMENT_ACTIVE_DIMS,
    )
    calibration_summary, calibrator = calibration.load_calibrator(
        args.calibration_root
    )
    term_scales = calibrator["term_log_scale"]

    transformed_queries = {
        "official": calibration.transform_surface(
            official_queries,
            gamma=calibrator["gamma_query"],
            term_log_scale=term_scales,
            global_scale=calibrator["score_scale"],
        ),
        "expanded": calibration.transform_surface(
            expanded_queries,
            gamma=calibrator["gamma_query"],
            term_log_scale=term_scales,
            global_scale=calibrator["score_scale"],
        ),
    }
    transformed_documents = {
        "official": calibration.transform_surface(
            official_documents,
            gamma=calibrator["gamma_document"],
            term_log_scale=term_scales,
            global_scale=1.0,
        ),
        "expanded": calibration.transform_surface(
            expanded_documents,
            gamma=calibrator["gamma_document"],
            term_log_scale=term_scales,
            global_scale=1.0,
        ),
    }
    teacher = np.asarray(
        [row["teacher_scores"] for row in rows],
        dtype=np.float32,
    )
    definitions = (
        ("official", "official", "official"),
        ("query_expanded", "expanded", "official"),
        ("document_expanded", "official", "expanded"),
        ("both_expanded", "expanded", "expanded"),
    )
    surfaces = []
    for name, query_mode, document_mode in definitions:
        scores = candidate_scores(
            transformed_queries[query_mode],
            transformed_documents[document_mode],
        )
        metrics = score_metrics(scores, teacher)
        surfaces.append(
            {
                "name": name,
                "query_active_dims": int(
                    np.diff(transformed_queries[query_mode].indptr).max()
                ),
                "document_active_dims": int(
                    np.diff(transformed_documents[document_mode].indptr).max()
                ),
                "metrics": metrics,
                "one_sided_signal": False,
            }
        )
    baseline = surfaces[0]["metrics"]
    for row in surfaces[1:3]:
        row["one_sided_signal"] = branch_signal(row["metrics"], baseline)
    one_sided = [row["name"] for row in surfaces[1:3] if row["one_sided_signal"]]
    decision = (
        "authorize_m1915b_fixed_budget_canary"
        if one_sided
        else "stop_support_reallocation"
    )
    payload = {
        "schema": SCHEMA,
        "decision": decision,
        "surfaces": surfaces,
        "one_sided_signals": one_sided,
        "calibration": {
            "summary": native.file_signature(
                args.calibration_root / "summary.json"
            ),
            "selected_step": calibration_summary["selected_step"],
        },
        "validation": native.file_signature(args.validation_data),
        "beir_used": False,
        "training_performed": False,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_markdown(payload, args.output_dir / "summary.md")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
