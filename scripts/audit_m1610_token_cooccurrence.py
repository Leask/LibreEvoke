#!/usr/bin/env python3
"""Audit qrels-free posting co-occurrence expansion for locked M1610B keys."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1610_token_query_budget import load_model, load_tokens
from train_m1600_balanced_discrete_posting import resolve_device
from train_m1610_contextual_token_source import (
    evaluate_routes,
    load_dense_pool,
    parse_read_ratios,
    route_tokens,
)


SCHEMA = 'm1610_token_cooccurrence_audit_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense-cache-dir', type=Path, required=True)
    parser.add_argument('--token-cache-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--query-topk', type=int, default=2)
    parser.add_argument('--document-topk', type=int, default=2)
    parser.add_argument('--neighbors', default='4,8,16,32')
    parser.add_argument('--read-ratios', default='0.075,0.15')
    return parser.parse_args()


def parse_neighbors(raw: str) -> tuple[int, ...]:
    values = tuple(int(value.strip()) for value in raw.split(',') if value)
    if not values or any(value <= 0 for value in values):
        raise ValueError('neighbor counts must be positive')
    return values


def build_neighbors(
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    *,
    max_neighbors: int,
) -> dict[int, list[tuple[int, float]]]:
    df: dict[int, int] = defaultdict(int)
    cooccurrence: dict[tuple[int, int], int] = defaultdict(int)
    for keys, _weights in document_routes:
        unique = sorted(set(int(value) for value in keys.tolist()))
        for key in unique:
            df[key] += 1
        for left, right in itertools.combinations(unique, 2):
            cooccurrence[(left, right)] += 1
    scored: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (left, right), count in cooccurrence.items():
        denominator = math.sqrt(df[left] * df[right])
        score = count / max(denominator, 1.0)
        scored[left].append((right, score))
        scored[right].append((left, score))
    output = {}
    for key, values in scored.items():
        values.sort(key=lambda item: (-item[1], item[0]))
        output[key] = values[:max_neighbors]
    return output


def expand_routes(
    query_routes: list[tuple[np.ndarray, np.ndarray]],
    neighbors: dict[int, list[tuple[int, float]]],
    *,
    per_key: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    output = []
    for keys, weights in query_routes:
        expanded: dict[int, float] = {
            int(key): float(weight) + 1.0
            for key, weight in zip(keys.tolist(), weights.tolist())
        }
        for key, weight in zip(keys.tolist(), weights.tolist()):
            for neighbor, affinity in neighbors.get(int(key), ())[:per_key]:
                score = float(weight) * float(affinity)
                expanded[neighbor] = max(expanded.get(neighbor, 0.0), score)
        ordered = sorted(
            expanded.items(),
            key=lambda item: (-item[1], item[0]),
        )
        output.append(
            (
                np.asarray([item[0] for item in ordered], dtype=np.int32),
                np.asarray([item[1] for item in ordered], dtype=np.float32),
            )
        )
    return output


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1610B Posting Co-occurrence Audit',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Neighbors/key | Cap | O@10 | O@100 | O@256 | Reads | Query keys |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for count, rows in summary['policies'].items():
        for ratio, row in rows.items():
            lines.append(
                f'| {count} | {ratio}x | '
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{row['posting_read_ratio']:.6f}x | "
                f"{row['query_keys_mean']:.2f} |"
            )
    lines.extend(
        [
            '',
            '## Gate',
            '',
            '```json',
            json.dumps(summary['gate'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    counts = parse_neighbors(args.neighbors)
    ratios = parse_read_ratios(args.read_ratios)
    device = resolve_device(args.device)
    dense = load_dense_pool(args.dense_cache_dir / 'validation.npz')
    tokens = load_tokens(args.token_cache_dir / 'validation.npz')
    model = load_model(args.checkpoint, device=device)
    document_routes = route_tokens(
        model,
        tokens.document_states,
        tokens.document_mask,
        topk=args.document_topk,
        device=device,
    )
    query_routes = route_tokens(
        model,
        tokens.query_states,
        tokens.query_mask,
        topk=args.query_topk,
        device=device,
    )
    neighbors = build_neighbors(
        document_routes,
        max_neighbors=max(counts),
    )
    policies = {}
    for count in counts:
        expanded = expand_routes(query_routes, neighbors, per_key=count)
        policies[str(count)] = evaluate_routes(
            dense,
            expanded,
            document_routes,
            key_count=model.keys,
            read_ratios=ratios,
        )
    passing = []
    target_ratio = f'{max(ratios):.3f}'
    for count, rows in policies.items():
        target = rows[target_ratio]
        if (
            target['dense_overlap_at_100'] >= 0.95
            and target['dense_overlap_at_256'] >= 0.90
            and target['posting_read_ratio'] <= max(ratios)
        ):
            passing.append(int(count))
    gate = {
        'deterministic_dense_equivalence': bool(passing),
        'passing_neighbor_counts': passing,
        'max_read_ratio': max(ratios),
    }
    decision = (
        'authorize_cooccurrence_source_replication'
        if passing
        else 'stop_token_cooccurrence_source'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'query_topk': args.query_topk,
            'document_topk': args.document_topk,
            'neighbor_counts': counts,
            'read_ratios': ratios,
            'checkpoint': str(args.checkpoint),
        },
        'policies': policies,
        'gate': gate,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    print(json.dumps({'decision': decision, 'gate': gate}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
