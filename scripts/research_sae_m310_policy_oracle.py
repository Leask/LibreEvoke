#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from research_sae_m310_policy_sweep import score_policy
from research_sae_m310_surface_taxonomy import (
    additive_fusion,
    rank,
    ranking_metrics,
    read_jsonl,
    source_scores_for_row,
    surface_files,
    write_json,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Estimate M310 query-level policy-selection headroom.',
    )
    parser.add_argument('--surface-root', type=Path, action='append')
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def iter_rows(roots: Sequence[Path]) -> Iterable[tuple[Path, dict[str, Any]]]:
    for root in roots:
        for path in surface_files(root):
            for row in read_jsonl(path):
                yield path, row


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
        for metric in METRICS
    }


def objective(row: dict[str, float]) -> float:
    return (
        float(row.get('ndcg@10', 0.0))
        + 0.5 * float(row.get('map@100', 0.0))
        + 0.25 * float(row.get('mrr@20', 0.0))
        + 0.25 * float(row.get('recall@100', 0.0))
    )


def build_policy_scores(
    *,
    bm25_scores: Sequence[float],
    sae_scores: Sequence[float],
    source_scores: dict[str, Sequence[float]],
) -> dict[str, Sequence[float]]:
    latent = source_scores['latent_binary_bm25']
    policies: dict[str, Sequence[float]] = {
        'bm25': bm25_scores,
        'sae': sae_scores,
        'latent_binary_bm25': latent,
        'bm25_plus_latent_binary_bm25_additive_w0p35': additive_fusion(
            primary=latent,
            secondary=bm25_scores,
            weight=0.35,
        ),
        'bm25_plus_latent_binary_bm25_additive_w0p5': additive_fusion(
            primary=latent,
            secondary=bm25_scores,
            weight=0.5,
        ),
    }
    for latent_weight, bm25_weight, sae_weight, name in (
        (1.0, 0.75, 1.0, 'lin_latent1_bm250p75_sae1'),
        (1.25, 0.75, 0.5, 'lin_latent1p25_bm250p75_sae0p5'),
    ):
        policies[name] = score_policy(
            {
                'kind': 'linear',
                'latent': latent_weight,
                'bm25': bm25_weight,
                'sae': sae_weight,
            },
            bm25=bm25_scores,
            sae=sae_scores,
            latent=latent,
        )
    return policies


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not args.surface_root:
        raise ValueError('at least one --surface-root is required')

    rows_by_policy: dict[str, list[dict[str, float]]] = defaultdict(list)
    oracle_rows: list[dict[str, float]] = []
    oracle_counts: Counter[str] = Counter()
    dataset_rows: Counter[str] = Counter()
    dataset_oracle_counts: dict[str, Counter[str]] = defaultdict(Counter)
    diagnostics = {
        'rows': 0,
        'candidates': 0,
        'candidate_hit': 0,
    }

    for path, row in iter_rows(args.surface_root):
        candidates = row.get('candidates') or []
        relevant = set(str(value) for value in row.get('relevant') or [])
        if not candidates or not relevant:
            continue
        dataset = str(row.get('dataset') or path.parent.name)
        row_path = f'{dataset}:{row.get("query_id")}:{diagnostics["rows"]}'
        doc_ids, source_scores = source_scores_for_row(
            row,
            args=args,
            row_path=row_path,
        )
        bm25_scores = source_scores['bm25']
        sae_scores = source_scores['sae']
        policies = build_policy_scores(
            bm25_scores=bm25_scores,
            sae_scores=sae_scores,
            source_scores=source_scores,
        )

        diagnostics['rows'] += 1
        diagnostics['candidates'] += len(candidates)
        diagnostics['candidate_hit'] += int(bool(relevant.intersection(doc_ids)))
        dataset_rows[dataset] += 1

        per_row: dict[str, dict[str, float]] = {}
        for name, scores in policies.items():
            ranked = rank(doc_ids, scores, top_k=args.top_k)
            metrics = ranking_metrics(
                [doc_id for doc_id, _score in ranked],
                relevant,
            )
            rows_by_policy[name].append(metrics)
            per_row[name] = metrics
        winner = max(per_row, key=lambda name: objective(per_row[name]))
        oracle_counts[winner] += 1
        dataset_oracle_counts[dataset][winner] += 1
        oracle_rows.append(per_row[winner])

    metrics = {
        name: average(rows)
        for name, rows in sorted(rows_by_policy.items())
    }
    metrics['oracle_best_of_policy_set'] = average(oracle_rows)
    best_fixed_name = max(
        (name for name in metrics if name != 'oracle_best_of_policy_set'),
        key=lambda name: objective(metrics[name]),
    )
    return {
        'config': {
            'surface_root': [str(path) for path in args.surface_root],
            'top_k': args.top_k,
            'k1': args.k1,
            'b': args.b,
            'query_k3': args.query_k3,
            'strict': bool(args.strict),
        },
        'diagnostics': {
            **diagnostics,
            'candidate_hit_rate': (
                diagnostics['candidate_hit'] / max(1, diagnostics['rows'])
            ),
            'dataset_rows': dict(sorted(dataset_rows.items())),
        },
        'metrics': metrics,
        'best_fixed_policy': best_fixed_name,
        'best_fixed_metrics': metrics[best_fixed_name],
        'oracle_counts': dict(sorted(oracle_counts.items())),
        'dataset_oracle_counts': {
            dataset: dict(sorted(counter.items()))
            for dataset, counter in sorted(dataset_oracle_counts.items())
        },
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M310 Policy Oracle',
        '',
        f"Best fixed policy: `{payload['best_fixed_policy']}`",
        '',
        '## Metrics',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(
        payload['metrics'].items(),
        key=lambda item: objective(item[1]),
        reverse=True,
    ):
        lines.append(
            '| '
            + ' | '.join([
                f'`{name}`',
                f"{row.get('recall@100', 0.0):.4f}",
                f"{row.get('mrr@20', 0.0):.4f}",
                f"{row.get('ndcg@10', 0.0):.4f}",
                f"{row.get('map@100', 0.0):.4f}",
                f'{objective(row):.4f}',
            ])
            + ' |',
        )
    lines.extend([
        '',
        '## Oracle Counts',
        '',
        '| Policy | Query Count |',
        '| --- | ---: |',
    ])
    for name, count in sorted(
        payload['oracle_counts'].items(),
        key=lambda item: (-item[1], item[0]),
    ):
        lines.append(f'| `{name}` | {count} |')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    # source_scores_for_row also exposes legacy M310 fusion policies and
    # expects this argparse field to exist.
    args.fusion_bm25_weights = '0.35,0.50'
    payload = evaluate(args)
    write_json(args.output_json, payload)
    if args.output_md is not None:
        write_markdown(args.output_md, payload)
    print(json.dumps({
        'best_fixed_policy': payload['best_fixed_policy'],
        'best_fixed_metrics': payload['best_fixed_metrics'],
        'oracle_metrics': payload['metrics']['oracle_best_of_policy_set'],
        'oracle_counts': payload['oracle_counts'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
