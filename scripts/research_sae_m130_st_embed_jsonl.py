#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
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
    parser.add_argument('--device', default=None)
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--text-field', default='text')
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def main() -> int:
    args = parse_args()

    # Import lazily so the rest of the research tooling does not depend on
    # sentence-transformers unless this embedding path is used.
    from sentence_transformers import SentenceTransformer

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(
        args.model_id,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    written = 0

    with args.output.open('w', encoding='utf-8') as output:
        batch: list[dict[str, Any]] = []
        for row in read_jsonl(args.input):
            batch.append(row)
            if len(batch) < args.batch_size:
                continue
            written += write_batch(args=args, model=model, batch=batch, output=output)
            print(f'embedded {written}', flush=True)
            batch = []
        if batch:
            written += write_batch(args=args, model=model, batch=batch, output=output)

    print(json.dumps({'embedded': written, 'output': str(args.output)}))
    return 0


def write_batch(
    *,
    args: argparse.Namespace,
    model: Any,
    batch: list[dict[str, Any]],
    output: Any,
) -> int:
    texts = [str(row.get(args.text_field) or '') for row in batch]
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
                    'text': str(row.get(args.text_field) or ''),
                    'embedding': values,
                    'metadata': row.get('metadata') or {},
                },
                sort_keys=True,
            )
            + '\n'
        )
    return len(batch)


if __name__ == '__main__':
    raise SystemExit(main())
