#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from research_sae_build_streaming_dense_qrels_rows import (
    load_selected_queries,
    stream_dense_rankings,
)
from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Compute dense full-corpus metrics for the same validation splits '
            'used by the M307 posting-scorer surface.'
        ),
    )
    parser.add_argument('--validation-root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=8192)
    parser.add_argument('--query-batch-size', type=int, default=128)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'cuda':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_split_cache(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)


def split_cache_path(output_json: Path, split_name: str) -> Path:
    return output_json.with_name(f'{output_json.stem}.{split_name}.json')


def read_summary(summary_path: Path) -> dict[str, Any]:
    payload = load_json(summary_path)
    args = payload.get('args') or {}
    for key in ('dataset_root', 'qrels_path'):
        if not args.get(key):
            raise ValueError(f'{summary_path} missing args.{key}')
    return payload


def evaluate_split(
    *,
    summary_path: Path,
    top_k: int,
    doc_batch_size: int,
    query_batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    summary = read_summary(summary_path)
    args = summary['args']
    dataset_root = Path(args['dataset_root'])
    qrels_path = Path(args['qrels_path'])
    qrels = load_json(qrels_path)
    query_ids, _texts, query_embeddings = load_selected_queries(
        dataset_root / 'queries.jsonl',
        set(qrels),
    )
    rankings = stream_dense_rankings(
        documents_path=dataset_root / 'documents.jsonl',
        query_embeddings=query_embeddings,
        top_k=top_k,
        doc_batch_size=doc_batch_size,
        query_batch_size=query_batch_size,
        device=device,
    )
    relevant = [set(qrels[query_id]) for query_id in query_ids]
    return {
        'dataset': str(summary['dataset']),
        'query_count': len(query_ids),
        'dense': evaluate_rankings(rankings, relevant),
    }


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    split_results: dict[str, dict[str, Any]] = {}

    for summary_path in sorted(
        args.validation_root.glob('*/posting_surface_summary.json'),
    ):
        split_name = summary_path.parent.name
        cache_path = split_cache_path(args.output_json, split_name)
        if cache_path.exists():
            payload = load_json(cache_path)
            split_results[split_name] = payload
            print(
                f'[m307_dense_compare] reuse {split_name} '
                f"recall@100={payload['dense']['recall@100']:.6f}",
                flush=True,
            )
            continue
        payload = evaluate_split(
            summary_path=summary_path,
            top_k=args.top_k,
            doc_batch_size=args.doc_batch_size,
            query_batch_size=args.query_batch_size,
            device=device,
        )
        write_split_cache(cache_path, payload)
        split_results[split_name] = payload
        metrics = payload['dense']
        print(
            f'[m307_dense_compare] {split_name} '
            f"queries={payload['query_count']} "
            f"recall@100={metrics['recall@100']:.6f} "
            f"mrr@20={metrics['mrr@20']:.6f} "
            f"ndcg@10={metrics['ndcg@10']:.6f} "
            f"map@100={metrics['map@100']:.6f}",
            flush=True,
        )

    metric_names = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
    query_count = sum(row['query_count'] for row in split_results.values())
    if query_count <= 0:
        raise ValueError(f'no split results under {args.validation_root}')
    dense_macro = {
        metric: sum(
            row['dense'][metric] * row['query_count']
            for row in split_results.values()
        ) / query_count
        for metric in metric_names
    }
    output = {
        'config': {
            'validation_root': str(args.validation_root),
            'top_k': args.top_k,
            'doc_batch_size': args.doc_batch_size,
            'query_batch_size': args.query_batch_size,
            'device': str(device),
        },
        'query_count': query_count,
        'splits': split_results,
        'dense_macro': dense_macro,
    }
    write_json(args.output_json, output)
    print(
        '[m307_dense_compare] macro '
        + json.dumps(dense_macro, sort_keys=True),
        flush=True,
    )
    print(f'[m307_dense_compare] wrote {args.output_json}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
