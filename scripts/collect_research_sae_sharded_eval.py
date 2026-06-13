#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Collect query-sharded M110 eval outputs.',
    )
    parser.add_argument('--shard-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--write-rankings', action='store_true')
    return parser.parse_args()


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def weighted_metrics(
    payloads: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    weights = [
        int(payload['data']['queries_with_embedding_and_relevance'])
        for payload in payloads
    ]
    total = sum(weights)
    if total <= 0:
        raise ValueError('no queries found in shard payloads')

    model_names = sorted({
        model
        for payload in payloads
        for model in payload.get('metrics', {})
    })
    output: dict[str, dict[str, float]] = {}
    for model in model_names:
        metric_names = sorted({
            metric
            for payload in payloads
            for metric in payload.get('metrics', {}).get(model, {})
        })
        output[model] = {}
        for metric in metric_names:
            numerator = 0.0
            denominator = 0
            for payload, weight in zip(payloads, weights):
                value = payload.get('metrics', {}).get(model, {}).get(metric)
                if value is None:
                    continue
                numerator += float(value) * weight
                denominator += weight
            if denominator:
                output[model][metric] = numerator / denominator
    return output


def sum_numeric(values: list[Any]) -> Any:
    if all(isinstance(value, (int, float)) for value in values):
        return float(sum(float(value) for value in values))
    return values[-1] if values else None


def merge_diagnostics(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    groups = sorted({
        group
        for payload in payloads
        for group in payload.get('diagnostics', {})
    })
    for group in groups:
        keys = sorted({
            key
            for payload in payloads
            for key in payload.get('diagnostics', {}).get(group, {})
        })
        output[group] = {}
        for key in keys:
            values = [
                payload.get('diagnostics', {}).get(group, {}).get(key)
                for payload in payloads
                if key in payload.get('diagnostics', {}).get(group, {})
            ]
            output[group][key] = sum_numeric(values)
    return output


def main() -> int:
    args = parse_args()
    payload_paths = sorted(
        args.shard_root.glob('shard-*/eval/m110_full_corpus_index_eval.json'),
    )
    if not payload_paths:
        raise FileNotFoundError(
            f'no shard eval payloads under {args.shard_root}',
        )
    payloads = [
        json.loads(path.read_text(encoding='utf-8'))
        for path in payload_paths
    ]
    query_count = sum(
        int(payload['data']['queries_with_embedding_and_relevance'])
        for payload in payloads
    )
    doc_count = max(
        int(payload['data']['documents_with_embeddings'])
        for payload in payloads
    )
    output = {
        'config': {
            'collector': 'collect_research_sae_sharded_eval',
            'shard_root': str(args.shard_root),
            'shards': len(payloads),
            'source_config': payloads[0].get('config', {}),
        },
        'data': {
            'documents_with_embeddings': doc_count,
            'queries_with_embedding_and_relevance': query_count,
            'top_k': payloads[0]['data']['top_k'],
        },
        'diagnostics': merge_diagnostics(payloads),
        'elapsed_seconds': sum(
            float(payload.get('elapsed_seconds', 0.0))
            for payload in payloads
        ),
        'metrics': weighted_metrics(payloads),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm110_full_corpus_index_eval.json', output)

    if args.write_rankings:
        rankings_path = args.output_dir / 'm110_full_corpus_rankings.jsonl'
        with rankings_path.open('w', encoding='utf-8') as output_handle:
            for payload_path in payload_paths:
                shard_rankings = (
                    payload_path.parent / 'm110_full_corpus_rankings.jsonl'
                )
                if not shard_rankings.exists():
                    continue
                with shard_rankings.open(encoding='utf-8') as input_handle:
                    for line in input_handle:
                        output_handle.write(line)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
