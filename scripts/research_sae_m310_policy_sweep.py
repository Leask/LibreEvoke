#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from research_sae_m310_surface_taxonomy import (
    atom_scores,
    minmax,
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
        description='Sweep runtime-safe M310 scoring policies.',
    )
    parser.add_argument('--train-surface-root', type=Path, action='append')
    parser.add_argument('--validation-surface-root', type=Path, action='append')
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument('--bm25-weights', default='0,0.1,0.2,0.35,0.5,0.75,1')
    parser.add_argument('--sae-weights', default='0,0.1,0.2,0.35,0.5,0.75,1')
    parser.add_argument('--latent-weights', default='0.75,1,1.25')
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def parse_floats(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not values:
        raise ValueError('empty float list')
    return values


def iter_rows(roots: Sequence[Path] | None) -> Iterable[tuple[Path, dict[str, Any]]]:
    if not roots:
        return
    for root in roots:
        for path in surface_files(root):
            for row in read_jsonl(path):
                yield path, row


def policy_grid(args: argparse.Namespace) -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = []
    for bw in parse_floats(args.bm25_weights):
        for sw in parse_floats(args.sae_weights):
            for lw in parse_floats(args.latent_weights):
                name = (
                    f'lin_latent{lw:g}_bm25{bw:g}_sae{sw:g}'
                    .replace('.', 'p')
                )
                policies.append({
                    'name': name,
                    'kind': 'linear',
                    'bm25': bw,
                    'sae': sw,
                    'latent': lw,
                })
    for bw in parse_floats(args.bm25_weights):
        name = f'max_semantic_bm25{bw:g}'.replace('.', 'p')
        policies.append({
            'name': name,
            'kind': 'max_semantic',
            'bm25': bw,
        })
    return policies


def score_policy(
    policy: dict[str, Any],
    *,
    bm25: Sequence[float],
    sae: Sequence[float],
    latent: Sequence[float],
) -> list[float]:
    bm25_norm = minmax(bm25)
    sae_norm = minmax(sae)
    latent_norm = minmax(latent)
    if policy['kind'] == 'linear':
        return [
            policy['latent'] * latent_value
            + policy['bm25'] * bm25_value
            + policy['sae'] * sae_value
            for bm25_value, sae_value, latent_value in zip(
                bm25_norm,
                sae_norm,
                latent_norm,
            )
        ]
    if policy['kind'] == 'max_semantic':
        return [
            max(latent_value, sae_value) + policy['bm25'] * bm25_value
            for bm25_value, sae_value, latent_value in zip(
                bm25_norm,
                sae_norm,
                latent_norm,
            )
        ]
    raise ValueError(f'unknown policy kind: {policy}')


def add_metrics(
    sums: dict[str, dict[str, float]],
    counts: dict[str, int],
    *,
    name: str,
    metrics: dict[str, float],
) -> None:
    row = sums[name]
    for metric in METRICS:
        row[metric] += float(metrics.get(metric, 0.0))
    counts[name] += 1


def finish_metrics(
    sums: dict[str, dict[str, float]],
    counts: dict[str, int],
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for name, row in sorted(sums.items()):
        count = max(1, counts[name])
        output[name] = {
            metric: row[metric] / count
            for metric in METRICS
        }
    return output


def evaluate_roots(
    roots: Sequence[Path] | None,
    *,
    args: argparse.Namespace,
    policies: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    metric_sums: dict[str, dict[str, float]] = defaultdict(
        lambda: {metric: 0.0 for metric in METRICS},
    )
    metric_counts: dict[str, int] = defaultdict(int)
    diagnostics = {
        'rows': 0,
        'candidates': 0,
        'candidate_hit': 0,
    }
    per_dataset_rows: dict[str, int] = defaultdict(int)

    for path, row in iter_rows(roots):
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
        diagnostics['rows'] += 1
        diagnostics['candidates'] += len(candidates)
        diagnostics['candidate_hit'] += int(bool(relevant.intersection(doc_ids)))
        per_dataset_rows[dataset] += 1

        for name in ('bm25', 'sae', 'latent_binary_bm25', 'posting_score'):
            ranked = rank(doc_ids, source_scores[name], top_k=args.top_k)
            metrics = ranking_metrics(
                [doc_id for doc_id, _score in ranked],
                relevant,
            )
            add_metrics(metric_sums, metric_counts, name=name, metrics=metrics)

        bm25 = source_scores['bm25']
        sae = source_scores['sae']
        latent = source_scores['latent_binary_bm25']
        for policy in policies:
            scores = score_policy(
                policy,
                bm25=bm25,
                sae=sae,
                latent=latent,
            )
            ranked = rank(doc_ids, scores, top_k=args.top_k)
            metrics = ranking_metrics(
                [doc_id for doc_id, _score in ranked],
                relevant,
            )
            add_metrics(
                metric_sums,
                metric_counts,
                name=policy['name'],
                metrics=metrics,
            )

    return {
        'diagnostics': {
            **diagnostics,
            'candidate_hit_rate': (
                diagnostics['candidate_hit'] / max(1, diagnostics['rows'])
            ),
            'per_dataset_rows': dict(sorted(per_dataset_rows.items())),
        },
        'metrics': finish_metrics(metric_sums, metric_counts),
    }


def objective(row: dict[str, float]) -> float:
    return (
        float(row.get('ndcg@10', 0.0))
        + 0.5 * float(row.get('map@100', 0.0))
        + 0.25 * float(row.get('mrr@20', 0.0))
        + 0.25 * float(row.get('recall@100', 0.0))
    )


def best_policy(metrics: dict[str, dict[str, float]]) -> tuple[str, dict[str, float]]:
    name = max(metrics, key=lambda key: objective(metrics[key]))
    return name, metrics[name]


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M310 Policy Sweep',
        '',
        f"Best train policy: `{payload['best_train_policy']}`",
        f"Best validation policy: `{payload['best_validation_policy']}`",
        '',
        '## Validation Top Policies',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    validation = payload['validation']['metrics']
    ranked = sorted(
        validation.items(),
        key=lambda item: objective(item[1]),
        reverse=True,
    )[:30]
    for name, row in ranked:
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    # source_scores_for_row also exposes the legacy M310 fusion policies.
    # The policy sweep below does not use those rows, but the helper expects
    # this argparse field to exist.
    args.fusion_bm25_weights = '0.35,0.50'
    policies = policy_grid(args)
    train = evaluate_roots(args.train_surface_root, args=args, policies=policies)
    validation = evaluate_roots(
        args.validation_surface_root,
        args=args,
        policies=policies,
    )
    best_train_name, best_train_row = best_policy(train['metrics'])
    best_validation_name, best_validation_row = best_policy(validation['metrics'])
    payload = {
        'config': {
            'train_surface_root': [
                str(path) for path in args.train_surface_root or []
            ],
            'validation_surface_root': [
                str(path) for path in args.validation_surface_root or []
            ],
            'top_k': args.top_k,
            'policy_count': len(policies),
        },
        'train': train,
        'validation': validation,
        'best_train_policy': best_train_name,
        'best_train_metrics': best_train_row,
        'best_validation_policy': best_validation_name,
        'best_validation_metrics': best_validation_row,
        'best_train_policy_validation_metrics': (
            validation['metrics'].get(best_train_name)
        ),
    }
    write_json(args.output_json, payload)
    if args.output_md is not None:
        write_markdown(args.output_md, payload)
    print(json.dumps({
        'best_train_policy': best_train_name,
        'best_train_metrics': best_train_row,
        'best_train_policy_validation_metrics': (
            validation['metrics'].get(best_train_name)
        ),
        'best_validation_policy': best_validation_name,
        'best_validation_metrics': best_validation_row,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
