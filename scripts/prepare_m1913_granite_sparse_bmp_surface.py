#!/usr/bin/env python3
"""Encode the pinned Granite 30M sparse checkpoint for exact BMP."""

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
from build_m1520_ursi_codebook import TextRow, batched, iter_text_rows


SCHEMA = "m1913_granite_30m_sparse_bmp_surface_v1"
PARTIAL_SCHEMA = "m1913_granite_30m_sparse_bmp_surface_partial_v1"
MODEL_ID = "ibm-granite/granite-embedding-30m-sparse"
MODEL_REVISION = "ad82b1fd09541c998c8d45045d601c51fdb8a9b7"
VOCABULARY_SIZE = 50_265
DOCUMENT_ACTIVE_DIMS = 192
QUERY_ACTIVE_DIMS = 50
MAX_LENGTH = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="fiqa")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--document-active-dims", type=int, default=192)
    parser.add_argument("--query-active-dims", type=int, default=50)
    parser.add_argument("--document-max-length", type=int, default=512)
    parser.add_argument("--query-max-length", type=int, default=512)
    parser.add_argument("--document-batch-size", type=int, default=4)
    parser.add_argument("--query-batch-size", type=int, default=16)
    parser.add_argument("--candidate-k", type=int, default=1_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--progress-every", type=int, default=1_000)
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[m1913-surface] {message}", flush=True)


def prepare_staging(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    staging = output_dir.with_name(f"{output_dir.name}.partial")
    marker = staging / "partial.json"
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unowned M1913 staging: {staging}") from exc
        if (
            payload.get("schema") != PARTIAL_SCHEMA
            or payload.get("target") != str(output_dir.resolve())
        ):
            raise RuntimeError(f"invalid M1913 staging marker: {marker}")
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


def load_model(model_path: Path, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = (
        AutoModelForMaskedLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
        )
        .to(device)
        .eval()
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


def select_active_dimensions(
    pooled: torch.Tensor,
    active_dims: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0 < active_dims <= pooled.shape[1]:
        raise ValueError("active dimensions must be in the vocabulary range")
    values, indices = torch.topk(
        torch.abs(pooled),
        k=active_dims,
        dim=1,
    )
    selected = torch.gather(pooled, 1, indices)
    if not torch.equal(values, torch.abs(selected)):
        raise RuntimeError("M1913 top-k selection mismatch")
    return selected, indices


@torch.inference_mode()
def encode_sparse_rows(
    rows: Sequence[TextRow],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int,
    max_length: int,
    active_dims: int,
    progress_every: int,
) -> sparse.csr_matrix:
    row_indices: list[np.ndarray] = []
    row_values: list[np.ndarray] = []
    indptr = [0]
    completed = 0
    for batch in batched(rows, batch_size):
        encoded = tokenizer(
            [row.text for row in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in encoded.items()}
        logits = model(**inputs).logits
        mask = inputs["attention_mask"].unsqueeze(-1).to(logits.dtype)
        pooled = logits.mul(mask).relu_().log1p_().amax(dim=1)
        selected_values, selected_indices = select_active_dimensions(
            pooled,
            active_dims,
        )
        for values, indices in zip(
            selected_values.float().cpu(),
            selected_indices.cpu(),
            strict=True,
        ):
            keep = values > 0.0
            dimensions = indices[keep].numpy().astype(np.int32, copy=False)
            impacts = values[keep].numpy().astype(np.float32, copy=False)
            order = np.argsort(dimensions)
            row_indices.append(dimensions[order])
            row_values.append(impacts[order])
            indptr.append(indptr[-1] + int(keep.sum()))
        completed += len(batch)
        if completed % progress_every < len(batch) or completed == len(rows):
            log(f"encoded rows={completed}/{len(rows)} active_dims={active_dims}")
    matrix = sparse.csr_matrix(
        (
            np.concatenate(row_values)
            if row_values
            else np.empty(0, dtype=np.float32),
            np.concatenate(row_indices)
            if row_indices
            else np.empty(0, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(rows), VOCABULARY_SIZE),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return matrix


def sparse_statistics(matrix: sparse.csr_matrix) -> dict[str, float | int]:
    row_nonzeros = np.diff(matrix.indptr)
    frequencies = np.diff(matrix.tocsc().indptr)
    return {
        "rows": matrix.shape[0],
        "vocabulary": matrix.shape[1],
        "nonzeros": int(matrix.nnz),
        "mean_nonzero": float(row_nonzeros.mean()),
        "p95_nonzero": float(np.quantile(row_nonzeros, 0.95)),
        "active_vocabulary": int(np.count_nonzero(frequencies)),
        "max_df_ratio": float(frequencies.max() / matrix.shape[0]),
    }


def validate_args(args: argparse.Namespace) -> None:
    if args.dataset != "fiqa":
        raise ValueError("M1913 is locked to complete official FiQA")
    if args.model_id != MODEL_ID or args.model_revision != MODEL_REVISION:
        raise ValueError("M1913 model identity is locked")
    if (
        args.document_active_dims != DOCUMENT_ACTIVE_DIMS
        or args.query_active_dims != QUERY_ACTIVE_DIMS
    ):
        raise ValueError("M1913 active dimensions are locked to 192/50")
    if (
        args.document_max_length != MAX_LENGTH
        or args.query_max_length != MAX_LENGTH
    ):
        raise ValueError("M1913 max lengths are locked to 512")
    if args.candidate_k != 1_000:
        raise ValueError("M1913 candidate-k is locked to 1000")


def write_surface(
    args: argparse.Namespace,
    *,
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    document_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    documents_path: Path,
    queries_path: Path,
    qrels_path: Path,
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
        "datasets": [
            {
                "dataset": "fiqa",
                "splade": {"quality": quality},
            }
        ],
    }
    (staging / "float_reference.json").write_text(
        json.dumps(reference, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    weight_path = args.model_path / "model.safetensors"
    if not weight_path.is_file():
        weight_path = args.model_path / "pytorch_model.bin"
    payload = {
        "schema": SCHEMA,
        "model": {
            "id": args.model_id,
            "revision": args.model_revision,
            "config": native.file_signature(args.model_path / "config.json"),
            "weights": native.file_signature(weight_path),
        },
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "inputs": {
            "documents": native.file_signature(documents_path),
            "queries": native.file_signature(queries_path),
            "qrels": native.file_signature(qrels_path),
        },
        "surface": {
            "documents": sparse_statistics(documents),
            "queries": sparse_statistics(queries),
        },
        "quality": quality,
        "qrels_usage": "evaluation_only_after_frozen_encoding",
        "retraining_performed": False,
    }
    (staging / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (staging / "partial.json").unlink()
    os.replace(staging, args.output_dir)
    log(f"wrote {args.output_dir / 'summary.json'}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = torch.device(args.device)
    tokenizer, model = load_model(args.model_path, device)
    if int(model.config.vocab_size) != VOCABULARY_SIZE:
        raise ValueError("M1913 vocabulary size mismatch")
    root = args.data_root / args.dataset
    documents_path = root / "documents.input.jsonl"
    queries_path = root / "queries.input.jsonl"
    qrels_path = root / "quality_qrels.json"
    documents = native.canonicalize_text_rows(
        list(iter_text_rows(documents_path, allow_empty=True)),
        dataset=args.dataset,
        kind="d",
    )
    all_queries = native.canonicalize_text_rows(
        list(iter_text_rows(queries_path)),
        dataset=args.dataset,
        kind="q",
    )
    qrels = native.load_qrels(qrels_path, args.dataset)
    queries = [row for row in all_queries if row.row_id in qrels]
    if len(documents) != 57_638 or len(queries) != 648:
        raise ValueError(
            f"unexpected FiQA shape documents={len(documents)} "
            f"queries={len(queries)}"
        )
    document_surface = encode_sparse_rows(
        documents,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.document_batch_size,
        max_length=args.document_max_length,
        active_dims=args.document_active_dims,
        progress_every=args.progress_every,
    )
    query_surface = encode_sparse_rows(
        queries,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.query_batch_size,
        max_length=args.query_max_length,
        active_dims=args.query_active_dims,
        progress_every=args.progress_every,
    )
    write_surface(
        args,
        documents=document_surface,
        queries=query_surface,
        document_ids=[row.row_id for row in documents],
        query_ids=[row.row_id for row in queries],
        qrels=qrels,
        documents_path=documents_path,
        queries_path=queries_path,
        qrels_path=qrels_path,
    )


if __name__ == "__main__":
    main()
