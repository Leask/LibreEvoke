#!/usr/bin/env python3
"""Build locked broad3 parent and calibrated Granite surfaces for M1914."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse

import apply_m1914_granite_calibrator_surface as calibration
import prepare_m1910_latent_terms_bmp_surface as native
import prepare_m1913_granite_sparse_bmp_surface as granite
from build_m1520_ursi_codebook import iter_text_rows


SCHEMA = "m1914_granite_fixed_support_transfer_v1"
PARTIAL_SCHEMA = "m1914_granite_fixed_support_transfer_partial_v1"
DATASETS = ("arguana", "nfcorpus", "scifact")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--document-batch-size", type=int, default=4)
    parser.add_argument("--query-batch-size", type=int, default=16)
    parser.add_argument("--candidate-k", type=int, default=1_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--progress-every", type=int, default=1_000)
    return parser.parse_args()


def prepare_staging(output_root: Path) -> Path:
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite {output_root}")
    staging = output_root.with_name(f"{output_root.name}.partial")
    marker = staging / "partial.json"
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unowned M1914 transfer staging: {staging}") from exc
        if (
            payload.get("schema") != PARTIAL_SCHEMA
            or payload.get("target") != str(output_root.resolve())
        ):
            raise RuntimeError(f"invalid M1914 transfer staging: {marker}")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {"schema": PARTIAL_SCHEMA, "target": str(output_root.resolve())},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return staging


def quality_delta(
    parent: Mapping[str, float],
    calibrated: Mapping[str, float],
) -> dict[str, float]:
    return {
        metric: float(calibrated[metric] - parent[metric])
        for metric in parent
        if metric in calibrated
    }


def macro_quality(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("M1914 transfer macro requires rows")
    return {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in rows[0]
    }


def write_surface(
    root: Path,
    *,
    dataset: str,
    mode: str,
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    document_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    quality: Mapping[str, float],
    metadata: Mapping[str, Any],
) -> None:
    root.mkdir(parents=True)
    sparse.save_npz(root / f"{dataset}.documents.npz", documents, compressed=True)
    sparse.save_npz(root / f"{dataset}.queries.npz", queries, compressed=True)
    (root / f"{dataset}.document_ids.txt").write_text(
        "\n".join(document_ids) + "\n",
        encoding="utf-8",
    )
    (root / f"{dataset}.query_ids.txt").write_text(
        "\n".join(query_ids) + "\n",
        encoding="utf-8",
    )
    (root / f"{dataset}.quality_qrels.json").write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    reference = {
        "schema": f"{SCHEMA}_float_reference_v1",
        "datasets": [{"dataset": dataset, "splade": {"quality": quality}}],
    }
    (root / "float_reference.json").write_text(
        json.dumps(reference, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    payload = {
        "schema": f"{SCHEMA}_surface_v1",
        "dataset": dataset,
        "mode": mode,
        "quality": quality,
        "surface": {
            "documents": granite.sparse_statistics(documents),
            "queries": granite.sparse_statistics(queries),
        },
        **metadata,
    }
    (root / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    datasets = tuple(value for value in args.datasets.split(",") if value)
    if datasets != DATASETS:
        raise ValueError("M1914 transfer datasets are locked to broad3")
    if args.candidate_k != 1_000:
        raise ValueError("M1914 transfer candidate-k is locked")
    calibration_summary, calibrator = calibration.load_calibrator(
        args.calibration_root
    )
    device = torch.device(args.device)
    tokenizer, model = granite.load_model(args.model_path, device)
    staging = prepare_staging(args.output_root)
    result_rows = []

    for dataset in datasets:
        root = args.data_root / dataset
        documents_path = root / "documents.input.jsonl"
        queries_path = root / "queries.input.jsonl"
        qrels_path = root / "quality_qrels.json"
        documents = native.canonicalize_text_rows(
            list(iter_text_rows(documents_path, allow_empty=True)),
            dataset=dataset,
            kind="d",
        )
        all_queries = native.canonicalize_text_rows(
            list(iter_text_rows(queries_path)),
            dataset=dataset,
            kind="q",
        )
        qrels = native.load_qrels(qrels_path, dataset)
        queries = [row for row in all_queries if row.row_id in qrels]
        if not documents or not queries:
            raise ValueError(f"empty M1914 transfer dataset: {dataset}")
        print(
            f"[m1914-transfer] dataset={dataset} documents={len(documents)} "
            f"queries={len(queries)}",
            flush=True,
        )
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
        document_ids = [row.row_id for row in documents]
        query_ids = [row.row_id for row in queries]
        parent_rankings = native.rank_sparse(
            document_surface,
            query_surface,
            document_ids,
            candidate_k=args.candidate_k,
        )
        parent_quality = native.evaluate_quality(query_ids, parent_rankings, qrels)
        calibrated_documents = calibration.transform_surface(
            document_surface,
            gamma=calibrator["gamma_document"],
            term_log_scale=calibrator["term_log_scale"],
            global_scale=1.0,
        )
        calibrated_queries = calibration.transform_surface(
            query_surface,
            gamma=calibrator["gamma_query"],
            term_log_scale=calibrator["term_log_scale"],
            global_scale=calibrator["score_scale"],
        )
        calibrated_rankings = native.rank_sparse(
            calibrated_documents,
            calibrated_queries,
            document_ids,
            candidate_k=args.candidate_k,
        )
        calibrated_quality = native.evaluate_quality(
            query_ids,
            calibrated_rankings,
            qrels,
        )
        common_metadata = {
            "model_revision": granite.MODEL_REVISION,
            "selection_surface": "query_disjoint_msmarco_teacher_rows",
            "dataset_used_for_selection": False,
            "qrels_usage": "evaluation_only_after_frozen_transform",
            "support_changed": False,
            "inputs": {
                "documents": native.file_signature(documents_path),
                "queries": native.file_signature(queries_path),
                "qrels": native.file_signature(qrels_path),
            },
        }
        write_surface(
            staging / dataset / "parent",
            dataset=dataset,
            mode="parent",
            documents=document_surface,
            queries=query_surface,
            document_ids=document_ids,
            query_ids=query_ids,
            qrels=qrels,
            quality=parent_quality,
            metadata=common_metadata,
        )
        write_surface(
            staging / dataset / "calibrated",
            dataset=dataset,
            mode="calibrated",
            documents=calibrated_documents,
            queries=calibrated_queries,
            document_ids=document_ids,
            query_ids=query_ids,
            qrels=qrels,
            quality=calibrated_quality,
            metadata={
                **common_metadata,
                "calibration_summary": native.file_signature(
                    args.calibration_root / "summary.json"
                ),
            },
        )
        result_rows.append(
            {
                "dataset": dataset,
                "parent": parent_quality,
                "calibrated": calibrated_quality,
                "delta": quality_delta(parent_quality, calibrated_quality),
            }
        )
        del parent_rankings, calibrated_rankings
        del document_surface, query_surface
        del calibrated_documents, calibrated_queries
        gc.collect()

    parent_macro = macro_quality([row["parent"] for row in result_rows])
    calibrated_macro = macro_quality(
        [row["calibrated"] for row in result_rows]
    )
    payload = {
        "schema": SCHEMA,
        "datasets": list(DATASETS),
        "rows": result_rows,
        "macro": {
            "parent": parent_macro,
            "calibrated": calibrated_macro,
            "delta": quality_delta(parent_macro, calibrated_macro),
        },
        "calibration": {
            "branch": calibrator["branch"],
            "gamma_query": calibrator["gamma_query"],
            "gamma_document": calibrator["gamma_document"],
            "score_scale": calibrator["score_scale"],
            "summary": native.file_signature(
                args.calibration_root / "summary.json"
            ),
            "selected_step": calibration_summary["selected_step"],
        },
        "datasets_used_for_selection": False,
        "support_changed": False,
    }
    (staging / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (staging / "partial.json").unlink()
    os.replace(staging, args.output_root)
    print(json.dumps(payload["macro"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
