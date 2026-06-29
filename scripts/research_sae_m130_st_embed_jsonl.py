#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Embed JSONL text rows with SentenceTransformer. This is the '
            'M130 fallback path for models that do not load reliably in TEI.'
        ),
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument(
        '--encode-buffer-size',
        type=int,
        default=0,
        help=(
            'Rows to pass to one SentenceTransformer.encode call. Values larger '
            'than --batch-size let SentenceTransformer bucket/sort a wider text '
            'set while still using --batch-size for GPU microbatches. 0 means '
            'use --batch-size.'
        ),
    )
    parser.add_argument('--device', default=None)
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--text-field', default='text')
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument(
        '--line-start',
        type=int,
        default=1,
        help='1-based inclusive input line to start embedding from.',
    )
    parser.add_argument(
        '--line-end',
        type=int,
        default=0,
        help='1-based inclusive input line to stop at; 0 means no limit.',
    )
    parser.add_argument(
        '--max-seq-length',
        type=int,
        default=0,
        help=(
            'Optional SentenceTransformer max_seq_length override. This keeps '
            'long-document corpora from creating very large attention tensors.'
        ),
    )
    parser.add_argument(
        '--max-text-chars',
        type=int,
        default=0,
        help='Optional UTF-8 text character cap before embedding.',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Append only rows whose id is not already present in output.',
    )
    parser.add_argument(
        '--resume-prefix-lines',
        action='store_true',
        help=(
            'Fast resume for deterministic prefix outputs: append from input '
            'line count(output)+1 instead of parsing existing output ids. Use '
            'only when output rows are known to be a prefix of input rows.'
        ),
    )
    parser.add_argument(
        '--progress-every',
        type=int,
        default=1000,
        help='Print progress every N embedded rows.',
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> int:
    args = parse_args()
    if args.line_start < 1:
        raise ValueError('--line-start must be >= 1')
    if args.line_end and args.line_end < args.line_start:
        raise ValueError('--line-end must be 0 or >= --line-start')
    if args.batch_size < 1:
        raise ValueError('--batch-size must be >= 1')
    if args.encode_buffer_size < 0:
        raise ValueError('--encode-buffer-size must be >= 0')

    # Import lazily so the rest of the research tooling does not depend on
    # sentence-transformers unless this embedding path is used.
    from sentence_transformers import SentenceTransformer

    args.output.parent.mkdir(parents=True, exist_ok=True)
    prefix_resume_lines = 0
    if args.resume_prefix_lines:
        prefix_resume_lines = count_lines(args.output)
        print(
            f'resume_prefix_lines existing_lines {prefix_resume_lines}',
            flush=True,
        )
    existing_ids = (
        set()
        if args.resume_prefix_lines
        else read_existing_ids(args.output) if args.resume else set()
    )
    open_mode = 'a' if args.resume or args.resume_prefix_lines else 'w'
    model = SentenceTransformer(
        args.model_id,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    if args.max_seq_length > 0:
        model.max_seq_length = args.max_seq_length
    written = 0
    skipped = prefix_resume_lines
    started_at = time.monotonic()
    last_report = 0
    encode_buffer_size = max(args.batch_size, args.encode_buffer_size or args.batch_size)

    with args.output.open(open_mode, encoding='utf-8') as output:
        batch: list[dict[str, Any]] = []
        for line_no, row in enumerate(read_jsonl(args.input), start=1):
            if prefix_resume_lines and line_no <= prefix_resume_lines:
                continue
            if line_no < args.line_start:
                continue
            if args.line_end and line_no > args.line_end:
                break
            if str(row[args.id_field]) in existing_ids:
                skipped += 1
                continue
            batch.append(row)
            if len(batch) < encode_buffer_size:
                continue
            written += write_batch(args=args, model=model, batch=batch, output=output)
            if written - last_report >= max(1, args.progress_every):
                elapsed = max(time.monotonic() - started_at, 1e-9)
                print(
                    'embedded '
                    f'{written} skipped {skipped} '
                    f'elapsed_s {elapsed:.1f} rows_per_s {written / elapsed:.2f}',
                    flush=True,
                )
                last_report = written
            batch = []
        if batch:
            written += write_batch(args=args, model=model, batch=batch, output=output)

    elapsed = max(time.monotonic() - started_at, 1e-9)
    print(
        json.dumps(
            {
                'embedded': written,
                'elapsed_s': round(elapsed, 3),
                'line_end': args.line_end,
                'line_start': args.line_start,
                'output': str(args.output),
                'rows_per_s': round(written / elapsed, 3),
                'resume': bool(args.resume),
                'skipped': skipped,
            },
        ),
    )
    return 0


def read_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for row in read_jsonl(path):
        row_id = row.get('id')
        if row_id is not None:
            ids.add(str(row_id))
    return ids


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding='utf-8') as handle:
        return sum(1 for line in handle if line.strip())


def write_batch(
    *,
    args: argparse.Namespace,
    model: Any,
    batch: list[dict[str, Any]],
    output: Any,
) -> int:
    texts = [
        truncate_text(str(row.get(args.text_field) or ''), args.max_text_chars)
        for row in batch
    ]
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=args.normalize,
        show_progress_bar=False,
    )
    for row, embedding in zip(batch, embeddings):
        values = embedding.tolist()
        output.write(
            json.dumps(
                {
                    'id': str(row[args.id_field]),
                    'text': truncate_text(
                        str(row.get(args.text_field) or ''),
                        args.max_text_chars,
                    ),
                    'embedding': values,
                    'metadata': row.get('metadata') or {},
                },
                sort_keys=True,
            )
            + '\n'
        )
    return len(batch)


def truncate_text(text: str, max_text_chars: int) -> str:
    if max_text_chars <= 0 or len(text) <= max_text_chars:
        return text
    return text[:max_text_chars]


if __name__ == '__main__':
    raise SystemExit(main())
