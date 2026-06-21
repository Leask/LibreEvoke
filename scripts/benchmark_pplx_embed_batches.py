#!/usr/bin/env python3
"""Benchmark SentenceTransformer embedding batch sizes on a JSONL text file."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model-id", default="perplexity-ai/pplx-embed-v1-0.6B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--max-text-chars", type=int, default=6000)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--sample-rows", type=int, default=512)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 24, 32])
    parser.add_argument("--warmup-batch-size", type=int, default=8)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def read_texts(path: Path, text_field: str, limit: int, max_text_chars: int) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get(text_field) or "")
            if max_text_chars > 0:
                text = text[:max_text_chars]
            texts.append(text)
            if len(texts) >= limit:
                break
    return texts


def main() -> int:
    args = parse_args()

    from sentence_transformers import SentenceTransformer
    import torch

    texts = read_texts(
        args.input,
        args.text_field,
        args.sample_rows,
        args.max_text_chars,
    )
    if not texts:
        raise ValueError(f"no texts loaded from {args.input}")

    model = SentenceTransformer(
        args.model_id,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    if args.max_seq_length > 0:
        model.max_seq_length = args.max_seq_length

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.encode(
        texts[: min(len(texts), args.warmup_batch_size)],
        batch_size=args.warmup_batch_size,
        show_progress_bar=False,
        normalize_embeddings=False,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    results: list[dict[str, Any]] = []
    for batch_size in args.batch_sizes:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        ok = True
        error = None
        try:
            embeddings = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=False,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rows = len(embeddings)
        except Exception as exc:  # noqa: BLE001 - benchmark reports failures.
            ok = False
            error = repr(exc)
            rows = 0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        elapsed = max(time.monotonic() - started, 1e-9)
        peak_mb = None
        if torch.cuda.is_available():
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        results.append(
            {
                "batch_size": batch_size,
                "elapsed_s": round(elapsed, 3),
                "ok": ok,
                "peak_cuda_allocated_mb": peak_mb,
                "rows": rows,
                "rows_per_s": round(rows / elapsed, 3) if ok else 0.0,
                "error": error,
            }
        )
        print(json.dumps(results[-1], sort_keys=True), flush=True)

    print(
        json.dumps(
            {
                "input": str(args.input),
                "model_id": args.model_id,
                "sample_rows": len(texts),
                "max_seq_length": args.max_seq_length,
                "max_text_chars": args.max_text_chars,
                "results": results,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
