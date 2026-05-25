#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Iterable
from urllib import request

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Embed JSONL text rows through one or more TEI endpoints.',
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', action='append', required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--text-field', default='text')
    parser.add_argument('--normalize', action='store_true')
    parser.add_argument('--timeout-sec', type=float, default=120.0)
    parser.add_argument('--retry', type=int, default=3)
    parser.add_argument('--sleep-sec', type=float, default=2.0)
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Append only rows whose id is not already present in output.',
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


def post_embed(
    *,
    endpoint: str,
    texts: list[str],
    normalize: bool,
    timeout_sec: float,
) -> list[list[float]]:
    payload = json.dumps(
        {
            'inputs': texts,
            'normalize': normalize,
        },
    ).encode('utf-8')
    req = request.Request(
        endpoint.rstrip('/') + '/embed',
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with request.urlopen(req, timeout=timeout_sec) as response:
        data = json.loads(response.read().decode('utf-8'))
    if not isinstance(data, list):
        raise ValueError(f'Unexpected TEI response: {type(data).__name__}')
    return data


def embed_with_retry(
    *,
    endpoints: list[str],
    endpoint_index: int,
    texts: list[str],
    normalize: bool,
    timeout_sec: float,
    retry: int,
    sleep_sec: float,
) -> tuple[list[list[float]], int]:
    last_error: Exception | None = None
    for attempt in range(max(1, retry)):
        endpoint = endpoints[(endpoint_index + attempt) % len(endpoints)]
        try:
            return (
                post_embed(
                    endpoint=endpoint,
                    texts=texts,
                    normalize=normalize,
                    timeout_sec=timeout_sec,
                ),
                (endpoint_index + attempt + 1) % len(endpoints),
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(sleep_sec)
    raise RuntimeError(f'All TEI endpoints failed: {last_error}') from last_error


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    endpoints = [value.rstrip('/') for value in args.endpoint]
    endpoint_index = 0
    written = 0
    skipped = 0
    existing_ids = read_existing_ids(args.output) if args.resume else set()
    open_mode = 'a' if args.resume else 'w'

    with args.output.open(open_mode, encoding='utf-8') as output:
        batch: list[dict[str, Any]] = []
        for row in read_jsonl(args.input):
            if str(row[args.id_field]) in existing_ids:
                skipped += 1
                continue
            batch.append(row)
            if len(batch) < args.batch_size:
                continue
            endpoint_index = write_batch(
                args=args,
                endpoints=endpoints,
                endpoint_index=endpoint_index,
                batch=batch,
                output=output,
            )
            written += len(batch)
            if written % max(1, args.progress_every) == 0:
                print(
                    f'embedded {written} skipped {skipped}',
                    flush=True,
                )
            batch = []
        if batch:
            endpoint_index = write_batch(
                args=args,
                endpoints=endpoints,
                endpoint_index=endpoint_index,
                batch=batch,
                output=output,
            )
            written += len(batch)
    print(
        json.dumps(
            {
                'embedded': written,
                'output': str(args.output),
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


def write_batch(
    *,
    args: argparse.Namespace,
    endpoints: list[str],
    endpoint_index: int,
    batch: list[dict[str, Any]],
    output: Any,
) -> int:
    texts = [str(row.get(args.text_field) or '') for row in batch]
    embeddings, next_index = embed_with_retry(
        endpoints=endpoints,
        endpoint_index=endpoint_index,
        texts=texts,
        normalize=args.normalize,
        timeout_sec=args.timeout_sec,
        retry=args.retry,
        sleep_sec=args.sleep_sec,
    )
    if len(embeddings) != len(batch):
        raise ValueError(
            f'Embedding count mismatch: {len(embeddings)} != {len(batch)}',
        )
    for row, embedding in zip(batch, embeddings):
        output.write(
            json.dumps(
                {
                    'id': str(row[args.id_field]),
                    'text': str(row.get(args.text_field) or ''),
                    'embedding': embedding,
                    'metadata': row.get('metadata') or {},
                },
                sort_keys=True,
            )
            + '\n'
        )
    return next_index


if __name__ == '__main__':
    raise SystemExit(main())
