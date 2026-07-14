#!/usr/bin/env python3
"""Build a pinned Nomic token-state cache for the M1911 SAE reproduction."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCHEMA = "m1911_nomic_activation_cache_v1"
MODEL_ID = "nomic-ai/nomic-embed-text-v1.5"
MODEL_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"
CODE_REVISION = "7710840340a098cfb869c4f65e87cf2b1b70caca"
DOCUMENT_PREFIX = "search_document: "
PARTIAL_SCHEMA = "m1911_nomic_activation_cache_partial_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-path", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--code-revision", default=CODE_REVISION)
    parser.add_argument("--document-prefix", default=DOCUMENT_PREFIX)
    parser.add_argument("--train-tokens", type=int, default=9_600_000)
    parser.add_argument("--validation-tokens", type=int, default=200_000)
    parser.add_argument("--validation-permyriad", type=int, default=250)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--encoder-batch-size", type=int, default=8)
    parser.add_argument("--source-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--progress-every", type=int, default=100_000)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[m1911-cache] {message}", flush=True)


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def stable_bucket(index: int, text: str, modulus: int = 10_000) -> int:
    payload = f"{index}\0{text}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % modulus


def iter_corpus_texts(path: Path, batch_size: int) -> Iterator[str]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as parquet

        source = parquet.ParquetFile(path)
        for batch in source.iter_batches(
            batch_size=batch_size,
            columns=["text"],
        ):
            for text in batch.column(0).to_pylist():
                if isinstance(text, str) and text.strip():
                    yield text
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            text = payload.get("text")
            if isinstance(text, str) and text.strip():
                yield text


def passage_ids(
    tokenizer: Any,
    text: str,
    *,
    prefix: str,
    max_length: int,
) -> list[list[int]]:
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    content_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    content_size = max_length - len(prefix_ids) - special_count
    if content_size <= 0:
        raise ValueError("prefix leaves no room for content tokens")
    passages = []
    for offset in range(0, len(content_ids), content_size):
        combined = prefix_ids + content_ids[offset : offset + content_size]
        passages.append(tokenizer.build_inputs_with_special_tokens(combined))
    if not passages:
        passages.append(tokenizer.build_inputs_with_special_tokens(prefix_ids))
    return passages


def pad_passages(tokenizer: Any, rows: Sequence[Sequence[int]]) -> Any:
    encoded = tokenizer.pad(
        {
            "input_ids": [list(row) for row in rows],
            "attention_mask": [[1] * len(row) for row in rows],
        },
        padding=True,
        return_tensors="pt",
    )
    special = [
        tokenizer.get_special_tokens_mask(
            list(row),
            already_has_special_tokens=True,
        )
        for row in rows
    ]
    width = int(encoded["input_ids"].shape[1])
    special = [row + [1] * (width - len(row)) for row in special]
    return encoded, torch.tensor(special, dtype=torch.bool)


def activation_token_count(tokenizer: Any, token_ids: Sequence[int]) -> int:
    special = tokenizer.get_special_tokens_mask(
        list(token_ids),
        already_has_special_tokens=True,
    )
    if len(special) != len(token_ids):
        raise ValueError("special-token mask does not match passage length")
    return len(token_ids) - sum(bool(value) for value in special)


def load_tokenizer(args: argparse.Namespace) -> Any:
    from transformers import AutoTokenizer

    common = {
        "revision": args.model_revision,
        "cache_dir": args.hf_cache,
        "local_files_only": True,
    }
    return AutoTokenizer.from_pretrained(args.model_id, **common)


def load_model(args: argparse.Namespace, device: torch.device) -> Any:
    from transformers import AutoModel

    common = {
        "revision": args.model_revision,
        "cache_dir": args.hf_cache,
        "local_files_only": True,
    }
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = (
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
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def audit_split_capacity(
    args: argparse.Namespace,
    tokenizer: Any,
    *,
    train_target: int,
    validation_target: int,
) -> dict[str, Any]:
    """Prove both activation quotas are reachable before loading the model."""
    counts = {"train": 0, "validation": 0}
    source_rows = 0
    passage_count = 0
    reached_targets = False
    for source_index, text in enumerate(
        iter_corpus_texts(args.corpus_path, args.source_batch_size)
    ):
        source_rows += 1
        split = (
            "validation"
            if stable_bucket(source_index, text) < args.validation_permyriad
            else "train"
        )
        for ids in passage_ids(
            tokenizer,
            text,
            prefix=args.document_prefix,
            max_length=args.max_length,
        ):
            counts[split] += activation_token_count(tokenizer, ids)
            passage_count += 1
        if (
            counts["train"] >= train_target
            and counts["validation"] >= validation_target
        ):
            reached_targets = True
            break
    log(
        "capacity preflight "
        f"train={counts['train']}/{train_target} "
        f"validation={counts['validation']}/{validation_target} "
        f"source_rows={source_rows} passages={passage_count}"
    )
    if not reached_targets:
        raise RuntimeError(
            "corpus split cannot satisfy activation targets before model load: "
            f"{counts}"
        )
    return {
        "train_tokens_observed": counts["train"],
        "validation_tokens_observed": counts["validation"],
        "train_target": train_target,
        "validation_target": validation_target,
        "source_rows_scanned": source_rows,
        "passages_scanned": passage_count,
        "full_corpus_scanned": False,
    }


def open_cache(path: Path, rows: int, columns: int) -> np.memmap:
    return np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float16,
        shape=(rows, columns),
    )


def prepare_staging(output_dir: Path) -> Path:
    """Create a restart-safe staging directory owned by this experiment."""
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    staging = output_dir.with_name(f"{output_dir.name}.partial")
    marker = staging / "partial.json"
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unowned M1911 staging directory: {staging}") from exc
        if payload.get("schema") != PARTIAL_SCHEMA or payload.get("target") != str(
            output_dir.resolve()
        ):
            raise RuntimeError(f"invalid M1911 staging marker: {marker}")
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


@torch.inference_mode()
def collect(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    tokenizer = load_tokenizer(args)
    train_target = 32_768 if args.smoke else args.train_tokens
    validation_target = 4_096 if args.smoke else args.validation_tokens
    split_capacity = audit_split_capacity(
        args,
        tokenizer,
        train_target=train_target,
        validation_target=validation_target,
    )
    staging = prepare_staging(args.output_dir)
    model = load_model(args, device)
    hidden_size = int(model.config.hidden_size)
    train_path = staging / "train.f16.npy"
    validation_path = staging / "validation.f16.npy"
    train_cache = open_cache(train_path, train_target, hidden_size)
    validation_cache = open_cache(
        validation_path,
        validation_target,
        hidden_size,
    )
    counts = {"train": 0, "validation": 0}
    offsets: list[dict[str, Any]] = []
    pending: list[tuple[str, int, int, list[int]]] = []
    source_rows = 0
    passage_count = 0
    next_progress = args.progress_every

    def flush() -> None:
        nonlocal pending, next_progress
        if not pending:
            return
        encoded, special = pad_passages(
            tokenizer,
            [item[3] for item in pending],
        )
        inputs = {key: value.to(device) for key, value in encoded.items()}
        hidden = model(**inputs).last_hidden_state.float().cpu()
        valid = encoded["attention_mask"].bool() & ~special
        for row_index, (split, source_index, chunk, _ids) in enumerate(pending):
            target = train_target if split == "train" else validation_target
            available = target - counts[split]
            values = hidden[row_index][valid[row_index]][:available]
            if not len(values):
                continue
            start = counts[split]
            end = start + len(values)
            cache = train_cache if split == "train" else validation_cache
            cache[start:end] = values.numpy().astype(np.float16, copy=False)
            counts[split] = end
            if split == "validation":
                offsets.append(
                    {
                        "source_index": source_index,
                        "chunk": chunk,
                        "start": start,
                        "end": end,
                    }
                )
        pending = []
        total = counts["train"] + counts["validation"]
        if total >= next_progress:
            log(
                f"tokens train={counts['train']}/{train_target} "
                f"validation={counts['validation']}/{validation_target}"
            )
            next_progress += args.progress_every

    for source_index, text in enumerate(
        iter_corpus_texts(args.corpus_path, args.source_batch_size)
    ):
        source_rows += 1
        split = (
            "validation"
            if stable_bucket(source_index, text) < args.validation_permyriad
            else "train"
        )
        target = train_target if split == "train" else validation_target
        if counts[split] >= target:
            continue
        for chunk, ids in enumerate(
            passage_ids(
                tokenizer,
                text,
                prefix=args.document_prefix,
                max_length=args.max_length,
            )
        ):
            pending.append((split, source_index, chunk, ids))
            passage_count += 1
            if len(pending) >= args.encoder_batch_size:
                flush()
            if counts[split] >= target:
                break
        if (
            counts["train"] >= train_target
            and counts["validation"] >= validation_target
        ):
            break
    flush()
    train_cache.flush()
    validation_cache.flush()
    if counts["train"] < train_target or counts["validation"] < validation_target:
        raise RuntimeError(f"corpus exhausted before activation targets: {counts}")
    payload = {
        "schema": SCHEMA,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "artifacts": {
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "code_revision": args.code_revision,
            "corpus": file_signature(args.corpus_path),
        },
        "surface": {
            "hidden_size": hidden_size,
            "source_rows": source_rows,
            "passages": passage_count,
            "train_tokens": counts["train"],
            "validation_tokens": counts["validation"],
            "dtype": "float16",
            "training_token_presentations_at_three_epochs": (counts["train"] * 3),
        },
        "split_capacity": split_capacity,
        "validation_offsets": offsets,
    }
    (staging / "metadata.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (staging / "partial.json").unlink()
    os.replace(staging, args.output_dir)
    log(f"wrote {args.output_dir / 'metadata.json'}")
    return payload


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_permyriad < 10_000:
        raise ValueError("validation-permyriad must be in (0, 10000)")
    if args.encoder_batch_size <= 0 or args.max_length <= 8:
        raise ValueError("invalid encoder batch size or max length")
    collect(args)


if __name__ == "__main__":
    main()
