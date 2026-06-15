#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Create deterministic query-id shards for Stage-B row building. '
            'The document corpus is never sampled here; only qrel-backed '
            'queries are split so each distributed worker owns an explicit '
            'query set.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--qrel-split', action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--query-pool-size', type=int, default=0)
    parser.add_argument(
        '--query-selection-mode',
        choices=('sorted', 'random'),
        default='sorted',
    )
    parser.add_argument('--seed', type=int, default=1609)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def read_qrels(
    *,
    beir_root: Path,
    dataset: str,
    splits: list[str],
) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for split in splits:
        path = beir_root / dataset / 'qrels' / f'{split}.tsv'
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(encoding='utf-8') as handle:
            header = next(handle, '').rstrip('\n').split('\t')
            if header[:3] != ['query-id', 'corpus-id', 'score']:
                raise ValueError(f'invalid qrels header: {path}')
            for line in handle:
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 3:
                    continue
                raw_query_id, raw_doc_id, score_text = parts[:3]
                score = float(score_text)
                if score <= 0.0:
                    continue
                query_id = f'beir15:{dataset}:q:{raw_query_id}'
                doc_id = f'beir15:{dataset}:d:{raw_doc_id}'
                current = qrels.setdefault(query_id, {}).get(doc_id)
                if current is None or score > current:
                    qrels[query_id][doc_id] = score
    return qrels


def select_query_ids(
    query_ids: list[str],
    *,
    max_queries: int,
    query_pool_size: int,
    mode: str,
    rng: random.Random,
) -> list[str]:
    limit = len(query_ids)
    if max_queries > 0 or query_pool_size > 0:
        requested = max(max_queries, query_pool_size)
        if requested > 0:
            limit = min(limit, requested)
    selected = sorted(query_ids)
    if mode == 'random':
        rng.shuffle(selected)
    elif mode != 'sorted':
        raise ValueError(f'unsupported query selection mode: {mode}')
    return selected[:limit]


def write_query_ids(path: Path, query_ids: list[str]) -> None:
    path.write_text(''.join(f'{query_id}\n' for query_id in query_ids))


def main() -> int:
    args = parse_args()
    if args.num_shards <= 0:
        raise ValueError('--num-shards must be positive')
    if args.max_queries < 0 or args.query_pool_size < 0:
        raise ValueError('query limits must be non-negative')

    qrels = read_qrels(
        beir_root=args.beir_root,
        dataset=args.dataset,
        splits=list(args.qrel_split),
    )
    rng = random.Random(args.seed)
    selected = select_query_ids(
        list(qrels),
        max_queries=args.max_queries,
        query_pool_size=args.query_pool_size,
        mode=args.query_selection_mode,
        rng=rng,
    )
    if not selected:
        raise ValueError('no qrel-backed queries selected')

    args.output_root.mkdir(parents=True, exist_ok=True)
    buckets: list[list[str]] = [[] for _index in range(args.num_shards)]
    for index, query_id in enumerate(selected):
        buckets[index % args.num_shards].append(query_id)

    shard_rows: list[dict[str, Any]] = []
    for shard_index, query_ids in enumerate(buckets):
        shard_dir = args.output_root / f'shard-{shard_index:03d}'
        shard_dir.mkdir(parents=True, exist_ok=True)
        write_query_ids(shard_dir / 'query_ids.txt', query_ids)
        qrel_count = sum(len(qrels[query_id]) for query_id in query_ids)
        shard_rows.append(
            {
                'path': str(shard_dir),
                'qrels': qrel_count,
                'queries': len(query_ids),
                'shard': shard_index,
            },
        )

    manifest = {
        'beir_root': str(args.beir_root),
        'dataset': args.dataset,
        'max_queries': args.max_queries,
        'num_shards': args.num_shards,
        'qrel_splits': list(args.qrel_split),
        'qrels': sum(len(values) for values in qrels.values()),
        'query_pool_size': args.query_pool_size,
        'query_selection_mode': args.query_selection_mode,
        'seed': args.seed,
        'selected_qrels': sum(len(qrels[query_id]) for query_id in selected),
        'selected_queries': len(selected),
        'shards': shard_rows,
    }
    write_json(args.output_root / 'query_shard_manifest.json', manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
