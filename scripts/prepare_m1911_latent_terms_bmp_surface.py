#!/usr/bin/env python3
"""Encode a frozen M1911 Nomic SAE into the audited Latent Terms surface."""

from __future__ import annotations

import argparse
import json
import math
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
from train_m1911_latent_terms_sae import SCHEMA as CHECKPOINT_SCHEMA
from train_m1911_latent_terms_sae import TopKSAE, autocast_context


SCHEMA = "m1911_nomic_latent_terms_bmp_surface_v1"
MODEL_ID = "nomic-ai/nomic-embed-text-v1.5"
MODEL_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"
CODE_REVISION = "7710840340a098cfb869c4f65e87cf2b1b70caca"
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
PARTIAL_SCHEMA = "m1911_nomic_latent_terms_bmp_surface_partial_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="fiqa")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--code-revision", default=CODE_REVISION)
    parser.add_argument("--document-prefix", default=DOCUMENT_PREFIX)
    parser.add_argument("--query-prefix", default=QUERY_PREFIX)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--document-max-length", type=int, default=512)
    parser.add_argument("--query-max-length", type=int, default=128)
    parser.add_argument("--hidden-batch-size", type=int, default=8)
    parser.add_argument("--token-batch-size", type=int, default=512)
    parser.add_argument("--candidate-k", type=int, default=1_000)
    parser.add_argument("--bm25-k1", type=float, default=native.LOCKED_K1)
    parser.add_argument("--bm25-b", type=float, default=native.LOCKED_B)
    parser.add_argument("--progress-every", type=int, default=1_000)
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[m1911-surface] {message}", flush=True)


def prepare_staging(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    staging = output_dir.with_name(f"{output_dir.name}.partial")
    marker = staging / "partial.json"
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unowned M1911 surface staging: {staging}") from exc
        if (
            payload.get("schema") != PARTIAL_SCHEMA
            or payload.get("target") != str(output_dir.resolve())
        ):
            raise RuntimeError(f"invalid M1911 surface marker: {marker}")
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


def load_encoder(args: argparse.Namespace, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    common = {
        "revision": args.model_revision,
        "cache_dir": args.hf_cache,
        "local_files_only": True,
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, **common)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    encoder = (
        AutoModel.from_pretrained(
            args.model_id,
            code_revision=args.code_revision,
            trust_remote_code=True,
            dtype=dtype,
            **common,
        )
        .to(device)
        .eval()
    )
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return tokenizer, encoder


def load_checkpoint(
    path: Path,
    *,
    input_dim: int,
    device: torch.device,
) -> tuple[TopKSAE, Mapping[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"invalid M1911 checkpoint schema: {path}")
    config = payload.get("config")
    state_dict = payload.get("state_dict")
    if not isinstance(config, Mapping) or not isinstance(state_dict, Mapping):
        raise ValueError(f"invalid M1911 checkpoint payload: {path}")
    latent_dims = int(config["latent_dims"])
    active_k = int(config["active_k"])
    if latent_dims != native.LOCKED_LATENT_DIMS or active_k != native.LOCKED_ACTIVE_K:
        raise ValueError("M1911 requires the fixed 32768/TopK16 checkpoint")
    model = TopKSAE(
        input_dim,
        latent_dims,
        active_k,
        decoder_bias=torch.zeros(input_dim),
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, config


@torch.no_grad()
def encode_sparse_rows(
    rows: Sequence[TextRow],
    *,
    prefix: str,
    tokenizer: Any,
    encoder: Any,
    sae: TopKSAE,
    device: torch.device,
    hidden_batch_size: int,
    token_batch_size: int,
    max_length: int,
    progress_every: int,
) -> sparse.csr_matrix:
    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    indptr = [0]
    completed = 0
    for batch in batched(rows, hidden_batch_size):
        encoded = tokenizer(
            [f"{prefix}{row.text}" for row in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        special = encoded.pop("special_tokens_mask").bool()
        inputs = {key: value.to(device) for key, value in encoded.items()}
        with autocast_context(device):
            hidden = encoder(**inputs).last_hidden_state
        valid = encoded["attention_mask"].bool().to(device) & ~special.to(device)
        for row_index in range(len(batch)):
            states = hidden[row_index][valid[row_index]]
            pooled: dict[int, float] = {}
            for offset in range(0, len(states), token_batch_size):
                token_states = states[offset : offset + token_batch_size].float()
                with autocast_context(device):
                    active_values, active_indices = sae.select(
                        sae.pre_activations(token_states)
                    )
                for token_values, token_indices in zip(
                    active_values.cpu().tolist(),
                    active_indices.cpu().tolist(),
                    strict=True,
                ):
                    for atom, value in zip(
                        token_indices,
                        token_values,
                        strict=True,
                    ):
                        if value > 0.0:
                            pooled[int(atom)] = pooled.get(int(atom), 0.0) + float(
                                value
                            )
            ordered = sorted(
                (atom, math.sqrt(value))
                for atom, value in pooled.items()
                if value > 0.0
            )
            indices.append(
                np.asarray([atom for atom, _value in ordered], dtype=np.int32)
            )
            values.append(
                np.asarray([value for _atom, value in ordered], dtype=np.float32)
            )
            indptr.append(indptr[-1] + len(ordered))
        completed += len(batch)
        if completed % progress_every < len(batch) or completed == len(rows):
            log(f"encoded rows={completed}/{len(rows)} prefix={prefix.strip()}")
    matrix = sparse.csr_matrix(
        (
            np.concatenate(values) if values else np.empty(0, dtype=np.float32),
            np.concatenate(indices) if indices else np.empty(0, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(rows), native.LOCKED_LATENT_DIMS),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return matrix


def validate_args(args: argparse.Namespace) -> None:
    if args.dataset != "fiqa":
        raise ValueError("M1911 is locked to complete official FiQA")
    if args.bm25_k1 != native.LOCKED_K1 or args.bm25_b != native.LOCKED_B:
        raise ValueError("M1911 BM25 parameters are locked to k1=8,b=0.7")
    if args.candidate_k != 1_000:
        raise ValueError("M1911 candidate-k is locked to 1000")
    if args.document_prefix != DOCUMENT_PREFIX or args.query_prefix != QUERY_PREFIX:
        raise ValueError("M1911 Nomic retrieval prefixes are locked")


def main() -> None:
    args = parse_args()
    validate_args(args)
    staging = prepare_staging(args.output_dir)
    device = torch.device(args.device)
    tokenizer, encoder = load_encoder(args, device)
    sae, checkpoint_config = load_checkpoint(
        args.checkpoint,
        input_dim=int(encoder.config.hidden_size),
        device=device,
    )
    root = args.data_root / args.dataset
    documents_path = root / "documents.input.jsonl"
    queries_path = root / "queries.input.jsonl"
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
    qrels = native.load_qrels(root / "quality_qrels.json", args.dataset)
    queries = [row for row in all_queries if row.row_id in qrels]
    if len(documents) != 57_638 or len(queries) != 648:
        raise ValueError(
            f"unexpected FiQA shape documents={len(documents)} queries={len(queries)}"
        )
    raw_documents = encode_sparse_rows(
        documents,
        prefix=args.document_prefix,
        tokenizer=tokenizer,
        encoder=encoder,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        token_batch_size=args.token_batch_size,
        max_length=args.document_max_length,
        progress_every=args.progress_every,
    )
    raw_queries = encode_sparse_rows(
        queries,
        prefix=args.query_prefix,
        tokenizer=tokenizer,
        encoder=encoder,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        token_batch_size=args.token_batch_size,
        max_length=args.query_max_length,
        progress_every=args.progress_every,
    )
    document_ids = [row.row_id for row in documents]
    query_ids = [row.row_id for row in queries]
    full = native.write_surface(
        "full",
        raw_documents=raw_documents,
        queries=raw_queries,
        document_ids=document_ids,
        query_ids=query_ids,
        qrels=qrels,
        output_dir=staging,
        candidate_k=args.candidate_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
        removed=np.empty(0, dtype=np.int32),
    )
    pruned_documents, pruned_queries, removed = native.prune_high_df(
        raw_documents,
        raw_queries,
        fraction=0.01,
    )
    prune1 = native.write_surface(
        "prune1",
        raw_documents=pruned_documents,
        queries=pruned_queries,
        document_ids=document_ids,
        query_ids=query_ids,
        qrels=qrels,
        output_dir=staging,
        candidate_k=args.candidate_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
        removed=removed,
    )
    full["path"] = str((args.output_dir / "full").resolve())
    prune1["path"] = str((args.output_dir / "prune1").resolve())
    payload = {
        "schema": SCHEMA,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "checkpoint_config": dict(checkpoint_config),
        "inputs": {
            "checkpoint": native.file_signature(args.checkpoint),
            "documents": native.file_signature(documents_path),
            "queries": native.file_signature(queries_path),
            "qrels": native.file_signature(root / "quality_qrels.json"),
        },
        "surface": {
            "documents": len(documents),
            "queries": len(queries),
            "latent_dims": native.LOCKED_LATENT_DIMS,
            "active_k": native.LOCKED_ACTIVE_K,
        },
        "surfaces": [full, prune1],
        "qrels_usage": "evaluation_only_after_frozen_encoding",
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
