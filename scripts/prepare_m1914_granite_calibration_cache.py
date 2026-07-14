#!/usr/bin/env python3
"""Build frozen Granite overlap features for M1914 calibration."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse

import prepare_m1910_latent_terms_bmp_surface as native
import prepare_m1913_granite_sparse_bmp_surface as granite
from build_m1520_ursi_codebook import TextRow


SCHEMA = "m1914_granite_calibration_cache_v1"
PARTIAL_SCHEMA = "m1914_granite_calibration_cache_partial_v1"
CANDIDATES_PER_ROW = 9
MAX_OVERLAP = granite.QUERY_ACTIVE_DIMS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=10_000)
    parser.add_argument("--validation-rows", type=int, default=1_000)
    parser.add_argument("--query-batch-size", type=int, default=16)
    parser.add_argument("--document-batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--progress-every", type=int, default=1_000)
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[m1914-cache] {message}", flush=True)


def load_teacher_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            payload = json.loads(line)
            query = str(payload.get("query") or "").strip()
            positive = str(payload.get("pos") or "").strip()
            negatives = [str(value).strip() for value in payload.get("negs", [])]
            negative_scores = list(payload.get("neg_scores", []))
            if (
                not query
                or not positive
                or len(negatives) != CANDIDATES_PER_ROW - 1
                or len(negative_scores) != CANDIDATES_PER_ROW - 1
            ):
                raise ValueError(f"invalid M1914 row in {path}")
            rows.append(
                {
                    "query": query,
                    "documents": [positive, *negatives],
                    "teacher_scores": [
                        float(payload["pos_score"]),
                        *(float(value) for value in negative_scores),
                    ],
                }
            )
            if len(rows) == expected:
                break
    if len(rows) != expected:
        raise ValueError(f"expected {expected} rows in {path}, found {len(rows)}")
    return rows


def text_rows(
    rows: Sequence[Mapping[str, Any]],
    split: str,
) -> tuple[list[TextRow], list[TextRow]]:
    queries = [
        TextRow(row_id=f"{split}:q:{index}", text=str(row["query"]))
        for index, row in enumerate(rows)
    ]
    documents = [
        TextRow(
            row_id=f"{split}:d:{row_index}:{candidate_index}",
            text=str(document),
        )
        for row_index, row in enumerate(rows)
        for candidate_index, document in enumerate(row["documents"])
    ]
    return queries, documents


def overlap_features(
    queries: sparse.csr_matrix,
    documents: sparse.csr_matrix,
    teacher_scores: np.ndarray,
) -> dict[str, np.ndarray]:
    rows = queries.shape[0]
    if documents.shape[0] != rows * CANDIDATES_PER_ROW:
        raise ValueError("M1914 document row count mismatch")
    if teacher_scores.shape != (rows, CANDIDATES_PER_ROW):
        raise ValueError("M1914 teacher score shape mismatch")

    term_ids = np.full(
        (rows, CANDIDATES_PER_ROW, MAX_OVERLAP),
        -1,
        dtype=np.int32,
    )
    query_values = np.zeros(term_ids.shape, dtype=np.float16)
    document_values = np.zeros(term_ids.shape, dtype=np.float16)
    overlap_counts = np.zeros((rows, CANDIDATES_PER_ROW), dtype=np.int16)

    for row_index in range(rows):
        query = queries.getrow(row_index)
        for candidate_index in range(CANDIDATES_PER_ROW):
            document = documents.getrow(
                row_index * CANDIDATES_PER_ROW + candidate_index
            )
            shared, query_positions, document_positions = np.intersect1d(
                query.indices,
                document.indices,
                assume_unique=True,
                return_indices=True,
            )
            count = len(shared)
            if count > MAX_OVERLAP:
                raise RuntimeError("M1914 overlap exceeds frozen query support")
            term_ids[row_index, candidate_index, :count] = shared
            query_values[row_index, candidate_index, :count] = query.data[
                query_positions
            ].astype(np.float16)
            document_values[row_index, candidate_index, :count] = document.data[
                document_positions
            ].astype(np.float16)
            overlap_counts[row_index, candidate_index] = count

    return {
        "term_ids": term_ids,
        "query_values": query_values,
        "document_values": document_values,
        "teacher_scores": teacher_scores.astype(np.float32),
        "overlap_counts": overlap_counts,
    }


def feature_statistics(features: Mapping[str, np.ndarray]) -> dict[str, float | int]:
    counts = features["overlap_counts"]
    query_values = features["query_values"].astype(np.float32)
    document_values = features["document_values"].astype(np.float32)
    baseline_scores = (query_values * document_values).sum(axis=2)
    return {
        "rows": int(counts.shape[0]),
        "pairs": int(counts.size),
        "mean_overlap": float(counts.mean()),
        "p95_overlap": float(np.quantile(counts, 0.95)),
        "zero_overlap_ratio": float(np.mean(counts == 0)),
        "baseline_positive_top1": float(
            np.mean(baseline_scores.argmax(axis=1) == 0)
        ),
        "teacher_positive_top1": float(
            np.mean(features["teacher_scores"].argmax(axis=1) == 0)
        ),
    }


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


def encode_split(
    rows: Sequence[Mapping[str, Any]],
    split: str,
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, float | int]]:
    queries, documents = text_rows(rows, split)
    log(f"encoding split={split} queries={len(queries)}")
    query_surface = granite.encode_sparse_rows(
        queries,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.query_batch_size,
        max_length=granite.MAX_LENGTH,
        active_dims=granite.QUERY_ACTIVE_DIMS,
        progress_every=args.progress_every,
    )
    log(f"encoding split={split} documents={len(documents)}")
    document_surface = granite.encode_sparse_rows(
        documents,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.document_batch_size,
        max_length=granite.MAX_LENGTH,
        active_dims=granite.DOCUMENT_ACTIVE_DIMS,
        progress_every=args.progress_every,
    )
    scores = np.asarray(
        [row["teacher_scores"] for row in rows],
        dtype=np.float32,
    )
    features = overlap_features(query_surface, document_surface, scores)
    return features, feature_statistics(features)


def main() -> None:
    args = parse_args()
    if args.train_rows != 10_000 or args.validation_rows != 1_000:
        raise ValueError("M1914 is locked to the complete M1518 split")
    device = torch.device(args.device)
    train_rows = load_teacher_rows(args.train_data, args.train_rows)
    validation_rows = load_teacher_rows(
        args.validation_data,
        args.validation_rows,
    )
    tokenizer, model = granite.load_model(args.model_path, device)
    train_features, train_statistics = encode_split(
        train_rows,
        "train",
        tokenizer=tokenizer,
        model=model,
        device=device,
        args=args,
    )
    validation_features, validation_statistics = encode_split(
        validation_rows,
        "validation",
        tokenizer=tokenizer,
        model=model,
        device=device,
        args=args,
    )

    staging = prepare_staging(args.output_dir)
    np.savez_compressed(staging / "train.npz", **train_features)
    np.savez_compressed(staging / "validation.npz", **validation_features)
    weight_path = args.model_path / "model.safetensors"
    payload = {
        "schema": SCHEMA,
        "model": {
            "id": granite.MODEL_ID,
            "revision": granite.MODEL_REVISION,
            "config": native.file_signature(args.model_path / "config.json"),
            "weights": native.file_signature(weight_path),
        },
        "inputs": {
            "train": native.file_signature(args.train_data),
            "validation": native.file_signature(args.validation_data),
        },
        "support": {
            "document_active_dims": granite.DOCUMENT_ACTIVE_DIMS,
            "query_active_dims": granite.QUERY_ACTIVE_DIMS,
            "vocabulary": granite.VOCABULARY_SIZE,
            "support_changed": False,
        },
        "statistics": {
            "train": train_statistics,
            "validation": validation_statistics,
        },
        "retrieval_labels_used": False,
        "beir_used": False,
    }
    (staging / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (staging / "partial.json").unlink()
    os.replace(staging, args.output_dir)
    log(f"wrote {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
