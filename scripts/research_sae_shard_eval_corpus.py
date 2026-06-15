#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Split an evaluation corpus by query id while keeping the full '
            'document corpus shared through symlinks.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def symlink_force(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def main() -> int:
    args = parse_args()
    if args.num_shards <= 0:
        raise ValueError('--num-shards must be positive')

    corpus_root = args.corpus_root.resolve()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    queries = read_jsonl(corpus_root / 'queries.jsonl')
    query_inputs_path = corpus_root / 'queries.input.jsonl'
    query_inputs = (
        {str(row['id']): row for row in read_jsonl(query_inputs_path)}
        if query_inputs_path.exists()
        else {}
    )
    qrels = json.loads(
        (corpus_root / 'quality_qrels.json').read_text(encoding='utf-8'),
    )

    buckets: list[list[dict[str, object]]] = [
        [] for _index in range(args.num_shards)
    ]
    for index, row in enumerate(queries):
        buckets[index % args.num_shards].append(row)

    manifest_rows: list[dict[str, object]] = []
    for shard_index, rows in enumerate(buckets):
        shard_dir = output_root / f'shard-{shard_index:03d}'
        shard_dir.mkdir(parents=True, exist_ok=True)
        symlink_force(corpus_root / 'documents.jsonl', shard_dir / 'documents.jsonl')
        documents_input_path = corpus_root / 'documents.input.jsonl'
        if documents_input_path.exists():
            symlink_force(
                documents_input_path,
                shard_dir / 'documents.input.jsonl',
            )

        query_ids = {str(row['id']) for row in rows}
        write_jsonl(shard_dir / 'queries.jsonl', rows)
        if query_inputs:
            input_rows = [
                query_inputs[query_id]
                for query_id in query_ids
                if query_id in query_inputs
            ]
            write_jsonl(shard_dir / 'queries.input.jsonl', input_rows)
        shard_qrels = {
            query_id: value
            for query_id, value in qrels.items()
            if str(query_id) in query_ids
        }
        write_json(shard_dir / 'quality_qrels.json', shard_qrels)
        manifest_rows.append({
            'path': str(shard_dir),
            'queries': len(rows),
            'qrels_queries': len(shard_qrels),
            'shard': shard_index,
        })

    write_json(output_root / 'shard_manifest.json', {
        'corpus_root': str(corpus_root),
        'num_shards': args.num_shards,
        'queries': len(queries),
        'shards': manifest_rows,
    })
    print(f'wrote query shards -> {output_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
