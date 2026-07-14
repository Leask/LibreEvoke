#!/usr/bin/env python3
"""Compile frozen M1510 SPLARE postings into the exact BMP input surface."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


SCHEMA = "m1912_external_splare_bmp_surface_v2"
PARTIAL_SCHEMA = "m1912_external_splare_bmp_surface_partial_v2"
SOURCE_SCHEMA = "m1510_external_splare_control_v1"
VOCABULARY_SIZE = 65_536
DOCUMENT_COUNT = 57_638
QUERY_COUNT = 648
QUALITY_METRICS = (
    "ndcg_at_10",
    "map_at_100",
    "recall_at_100",
    "mrr_at_20",
    "candidate_upper_bound",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="fiqa")
    return parser.parse_args()


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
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
            raise RuntimeError(f"unowned M1912 staging: {staging}") from exc
        if payload.get("schema") != PARTIAL_SCHEMA or payload.get("target") != str(
            output_dir.resolve()
        ):
            raise RuntimeError(f"invalid M1912 staging marker: {marker}")
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {
                "schema": PARTIAL_SCHEMA,
                "target": str(output_dir.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return staging


def iter_jsonl(path: Path) -> Iterator[Mapping[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSONL row {path}:{line_number}") from exc


def load_sparse_jsonl(
    path: Path,
    *,
    vocabulary_size: int,
) -> tuple[list[str], sparse.csr_matrix]:
    row_ids: list[str] = []
    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    indptr = [0]
    seen_ids: set[str] = set()
    for row_number, row in enumerate(iter_jsonl(path), start=1):
        row_id = str(row.get("id") or "")
        dimensions = np.asarray(row.get("dimensions"), dtype=np.int64)
        weights = np.asarray(row.get("weights"), dtype=np.float32)
        if not row_id or row_id in seen_ids:
            raise ValueError(f"invalid or duplicate row id at {path}:{row_number}")
        if dimensions.ndim != 1 or weights.ndim != 1:
            raise ValueError(f"invalid sparse row shape at {path}:{row_number}")
        if len(dimensions) != len(weights) or not len(dimensions):
            raise ValueError(f"empty or misaligned row at {path}:{row_number}")
        if (
            int(dimensions.min()) < 0
            or int(dimensions.max()) >= vocabulary_size
            or len(np.unique(dimensions)) != len(dimensions)
        ):
            raise ValueError(f"invalid dimensions at {path}:{row_number}")
        if not np.all(np.isfinite(weights)) or float(weights.min()) <= 0.0:
            raise ValueError(f"invalid weights at {path}:{row_number}")
        order = np.argsort(dimensions)
        sorted_dimensions = dimensions[order].astype(np.int32, copy=False)
        sorted_weights = weights[order]
        row_ids.append(row_id)
        seen_ids.add(row_id)
        indices.append(sorted_dimensions)
        values.append(sorted_weights)
        indptr.append(indptr[-1] + len(sorted_dimensions))
    matrix = sparse.csr_matrix(
        (
            np.concatenate(values) if values else np.empty(0, dtype=np.float32),
            np.concatenate(indices) if indices else np.empty(0, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(row_ids), vocabulary_size),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return row_ids, matrix


def compact_shared_vocabulary(
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Remove only globally unused columns while preserving every posting."""
    if documents.shape[1] != queries.shape[1]:
        raise ValueError("document and query vocabularies differ")
    used_terms = np.union1d(documents.indices, queries.indices).astype(
        np.int32,
        copy=False,
    )
    if not len(used_terms):
        raise ValueError("cannot compact an empty sparse vocabulary")
    compact_documents = documents[:, used_terms].tocsr()
    compact_queries = queries[:, used_terms].tocsr()
    compact_documents.sort_indices()
    compact_queries.sort_indices()
    if compact_documents.nnz != documents.nnz or compact_queries.nnz != queries.nnz:
        raise RuntimeError("M1912 vocabulary compaction removed a nonzero posting")
    return compact_documents, compact_queries, used_terms


def load_float_reference(path: Path, dataset: str) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SOURCE_SCHEMA or payload.get("dataset") != dataset:
        raise ValueError(f"invalid M1510 reference: {path}")
    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError(f"missing M1510 summary: {path}")
    return {metric: float(summary[metric]) for metric in QUALITY_METRICS}


def validate_ids(
    document_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
) -> None:
    if len(document_ids) != DOCUMENT_COUNT or len(query_ids) != QUERY_COUNT:
        raise ValueError(
            f"unexpected FiQA shape documents={len(document_ids)} "
            f"queries={len(query_ids)}"
        )
    if set(query_ids) != set(qrels):
        raise ValueError("M1912 query IDs do not exactly match qrels")
    document_set = set(document_ids)
    missing = {
        document_id
        for documents in qrels.values()
        for document_id in documents
        if document_id not in document_set
    }
    if missing:
        raise ValueError(f"M1912 qrels reference missing documents: {len(missing)}")


def render(payload: Mapping[str, Any]) -> str:
    surface = payload["surface"]
    quality = payload["float_reference"]
    return "\n".join(
        [
            "# M1912 Frozen External SPLARE BMP Surface",
            "",
            "This surface reuses frozen M1510 postings without retraining.",
            "",
            f"- documents: `{surface['documents']}`",
            f"- queries: `{surface['queries']}`",
            f"- original vocabulary: `{surface['original_vocabulary']}`",
            f"- indexed vocabulary: `{surface['vocabulary']}`",
            f"- removed unused dimensions: `{surface['unused_vocabulary']}`",
            f"- document nnz: `{surface['document_nonzeros']}`",
            f"- query nnz: `{surface['query_nonzeros']}`",
            f"- float Recall@100: `{quality['recall_at_100']:.6f}`",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    if args.dataset != "fiqa":
        raise ValueError("M1912 is locked to complete official FiQA")
    documents_path = args.source_root / "documents.splare.jsonl"
    queries_path = args.source_root / "queries.splare.jsonl"
    eval_path = args.source_root / "eval.json"
    qrels = json.loads(args.qrels.read_text(encoding="utf-8"))
    document_ids, documents = load_sparse_jsonl(
        documents_path,
        vocabulary_size=VOCABULARY_SIZE,
    )
    query_ids, queries = load_sparse_jsonl(
        queries_path,
        vocabulary_size=VOCABULARY_SIZE,
    )
    validate_ids(document_ids, query_ids, qrels)
    quality = load_float_reference(eval_path, args.dataset)
    original_vocabulary = documents.shape[1]
    documents, queries, term_ids = compact_shared_vocabulary(documents, queries)
    if documents.shape[1] >= 65_536:
        raise ValueError("M1912 compact vocabulary still exceeds BMP u16 namespace")
    staging = prepare_staging(args.output_dir)
    sparse.save_npz(staging / "fiqa.documents.npz", documents, compressed=True)
    sparse.save_npz(staging / "fiqa.queries.npz", queries, compressed=True)
    np.save(staging / "fiqa.term_ids.npy", term_ids, allow_pickle=False)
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
        "datasets": [
            {
                "dataset": args.dataset,
                "splade": {"quality": quality},
            }
        ],
    }
    (staging / "float_reference.json").write_text(
        json.dumps(reference, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    payload = {
        "schema": SCHEMA,
        "source": "frozen_m1510_independent_splare_reproduction",
        "inputs": {
            "documents": file_signature(documents_path),
            "queries": file_signature(queries_path),
            "evaluation": file_signature(eval_path),
            "qrels": file_signature(args.qrels),
        },
        "surface": {
            "documents": documents.shape[0],
            "queries": queries.shape[0],
            "vocabulary": documents.shape[1],
            "original_vocabulary": original_vocabulary,
            "unused_vocabulary": original_vocabulary - documents.shape[1],
            "term_id_remap": "sorted_union_of_nonzero_document_and_query_dimensions",
            "document_nonzeros": int(documents.nnz),
            "query_nonzeros": int(queries.nnz),
            "document_mean_nonzero": documents.nnz / documents.shape[0],
            "query_mean_nonzero": queries.nnz / queries.shape[0],
        },
        "float_reference": quality,
        "qrels_usage": "evaluation_only_in_downstream_bmp_benchmark",
        "retraining_performed": False,
    }
    (staging / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (staging / "summary.md").write_text(render(payload), encoding="utf-8")
    (staging / "partial.json").unlink()
    os.replace(staging, args.output_dir)


if __name__ == "__main__":
    main()
