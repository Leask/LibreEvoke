#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from research_sae_common import read_json, write_json
from research_sae_m1020_token_hidden_posting_sae import (
    load_qrels,
    load_rows,
)
from research_sae_m1030_direct_posting_objective import split_query_ids
from research_sae_m1050_broad_atom_posting_terms import normalize_qrel_doc_ids
from research_sae_m110_full_corpus_index_eval import evaluate_rankings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Score an exported dense/scorer ranking JSON.',
    )
    parser.add_argument('--rankings-json', type=Path, required=True)
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--row-name', default='exported_rankings')
    parser.add_argument('--seed', type=int, default=1050)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    return parser.parse_args()


def metric_aliases(metrics: dict[str, float]) -> dict[str, float]:
    return {
        'recall_at_100': float(metrics.get('recall@100', 0.0)),
        'mrr_at_20': float(metrics.get('mrr@20', 0.0)),
        'ndcg_at_10': float(metrics.get('ndcg@10', 0.0)),
        'map_at_100': float(metrics.get('map@100', 0.0)),
    }


def average_metric_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {
            'recall_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'map_at_100': 0.0,
        }
    return {
        key: sum(row[key] for row in rows) / len(rows)
        for key in rows[0]
    }


def query_ids_for_dataset(
    dataset: str,
    *,
    datasets_root: Path,
    seed: int,
    train_query_fraction: float,
) -> tuple[list[str], list[str], list[str], dict[str, set[str]]]:
    root = datasets_root / dataset
    doc_rows = load_rows(root / 'documents.input.jsonl')
    qrels = normalize_qrel_doc_ids(load_qrels(root / 'quality_qrels.json'),
                                  doc_rows)
    query_rows = load_rows(root / 'queries.input.jsonl')
    query_ids = [
        str(row.get('id'))
        for row in query_rows
        if str(row.get('id')) in qrels
    ]
    train_ids, heldout_ids = split_query_ids(
        query_ids,
        fraction=train_query_fraction,
        seed=seed + len(dataset),
    )
    return query_ids, train_ids, heldout_ids, qrels


def rankings_for_ids(
    raw_rankings: dict[str, Any],
    query_ids: list[str],
) -> list[list[tuple[str, float]]]:
    rankings = []
    for query_id in query_ids:
        rows = raw_rankings.get(query_id, [])
        rankings.append([
            (str(row['doc_id']), float(row.get('score', 0.0)))
            for row in rows
        ])
    return rankings


def score_split(
    raw_rankings: dict[str, Any],
    query_ids: list[str],
    qrels: dict[str, set[str]],
) -> dict[str, float]:
    rankings = rankings_for_ids(raw_rankings, query_ids)
    relevant = [qrels[query_id] for query_id in query_ids]
    return metric_aliases(evaluate_rankings(rankings, relevant))


def score_dataset(
    dataset: str,
    dataset_payload: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    all_ids, train_ids, heldout_ids, qrels = query_ids_for_dataset(
        dataset,
        datasets_root=args.datasets_root,
        seed=args.seed,
        train_query_fraction=args.train_query_fraction,
    )
    raw_rankings = dataset_payload['rankings']
    rows = {
        args.row_name: {
            'all': score_split(raw_rankings, all_ids, qrels),
            'train': score_split(raw_rankings, train_ids, qrels),
            'heldout': score_split(raw_rankings, heldout_ids, qrels),
        },
    }
    return {
        'queries': len(all_ids),
        'train_queries': len(train_ids),
        'heldout_queries': len(heldout_ids),
        'metadata': {
            key: value
            for key, value in dataset_payload.items()
            if key != 'rankings'
        },
        'rows': rows,
    }


def aggregate_rows(
    dataset_results: dict[str, Any],
    row_name: str,
) -> dict[str, Any]:
    output: dict[str, Any] = {row_name: {}}
    for split in ('all', 'train', 'heldout'):
        output[row_name][split] = average_metric_rows([
            result['rows'][row_name][split]
            for result in dataset_results.values()
        ])
    return output


def main() -> int:
    args = parse_args()
    payload = read_json(args.rankings_json)
    dataset_results = {
        dataset: score_dataset(dataset, dataset_payload, args=args)
        for dataset, dataset_payload in payload['datasets'].items()
    }
    output = {
        'schema': 'ii42_m326_exported_rankings_metrics_v1',
        'source_rankings_json': str(args.rankings_json),
        'datasets_root': str(args.datasets_root),
        'row_name': args.row_name,
        'aggregate_rows': aggregate_rows(dataset_results, args.row_name),
        'dataset_results': dataset_results,
    }
    write_json(args.output_json, output)
    print(f'[m326-score] wrote {args.output_json}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
