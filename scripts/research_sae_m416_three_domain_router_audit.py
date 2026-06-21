#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Sequence

from research_sae_m415_profile_router_audit import (
    EPS,
    METRICS,
    average,
    build_query_rows,
    build_rules,
    evaluate_rule,
    objective,
    read_case_ids,
    read_rankings,
    write_json,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run q32/q48 profile router audit over multiple datasets.',
    )
    parser.add_argument(
        '--pair',
        action='append',
        required=True,
        help='dataset=baseline_rankings.jsonl,new_rankings.jsonl',
    )
    parser.add_argument(
        '--cases',
        action='append',
        default=[],
        help='Optional dataset=cases.jsonl for diagnostic case ids.',
    )
    parser.add_argument('--policy', default='bm25_latent_bm25_score_fusion')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--topn', type=int, default=40)
    return parser.parse_args()


def parse_mapping(values: Sequence[str]) -> dict[str, str]:
    output: dict[str, str] = {}
    for value in values:
        if '=' not in value:
            raise ValueError(f'expected dataset=value mapping: {value}')
        key, mapped = value.split('=', 1)
        key = key.strip()
        mapped = mapped.strip()
        if not key or not mapped:
            raise ValueError(f'invalid mapping: {value}')
        output[key] = mapped
    return output


def parse_pairs(values: Sequence[str]) -> dict[str, tuple[Path, Path]]:
    output: dict[str, tuple[Path, Path]] = {}
    for value in values:
        if '=' not in value or ',' not in value:
            raise ValueError(
                f'expected dataset=baseline_rankings,new_rankings: {value}',
            )
        dataset, rest = value.split('=', 1)
        baseline, new = rest.split(',', 1)
        dataset = dataset.strip()
        if not dataset:
            raise ValueError(f'missing dataset in pair: {value}')
        output[dataset] = (Path(baseline.strip()), Path(new.strip()))
    return output


def metric_deltas(row: dict[str, Any], baseline: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(row['metrics'][metric]) - float(baseline[metric])
        for metric in METRICS
    }


def summarize_dataset_baselines(rows_by_dataset: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for dataset, rows in sorted(rows_by_dataset.items()):
        baseline = average([row['baseline_metrics'] for row in rows])
        new = average([row['new_metrics'] for row in rows])
        summary[dataset] = {
            'baseline_metrics': baseline,
            'baseline_objective': objective(baseline),
            'new_metrics': new,
            'new_objective': objective(new),
            'query_count': len(rows),
        }
    return summary


def evaluate_per_dataset(
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    policy_name: str,
    selectors: dict[str, Any],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    selector = selectors[policy_name]
    for dataset, rows in sorted(rows_by_dataset.items()):
        output[dataset] = evaluate_rule(
            rows,
            name=policy_name,
            selector=selector,
        )
    return output


def build_markdown(payload: dict[str, Any], *, topn: int) -> str:
    lines = [
        '# M416 Three-Domain Profile Router Audit',
        '',
        '## Summary',
        '',
        f"- Common queries: {payload['common_query_count']}",
        f"- Policy: `{payload['policy']}`",
        '',
        '## Top Aggregate Routing Policies',
        '',
        '| Policy | Objective | NDCG@10 | MRR@20 | MAP@100 | Recall@100 | q48 selected |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['policy_metrics'][:topn]:
        metrics = row['metrics']
        lines.append(
            '| '
            + ' | '.join([
                f"`{row['policy']}`",
                f"{row['objective']:.6f}",
                f"{metrics['ndcg@10']:.6f}",
                f"{metrics['mrr@20']:.6f}",
                f"{metrics['map@100']:.6f}",
                f"{metrics['recall@100']:.6f}",
                f"{row['selected_new_ratio']:.3f}",
            ])
            + ' |',
        )

    lines.extend([
        '',
        '## Aggregate All-Four Beat Baseline',
        '',
        '| Policy | Delta objective | Delta NDCG | Delta MRR | Delta MAP | Delta Recall | q48 selected |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    if payload['aggregate_all_four_beat_baseline']:
        for row in payload['aggregate_all_four_beat_baseline'][:topn]:
            metrics = row['metrics']
            baseline = payload['baseline_metrics']
            lines.append(
                '| '
                + ' | '.join([
                    f"`{row['policy']}`",
                    f"{row['objective'] - payload['baseline_objective']:+.6f}",
                    f"{metrics['ndcg@10'] - baseline['ndcg@10']:+.6f}",
                    f"{metrics['mrr@20'] - baseline['mrr@20']:+.6f}",
                    f"{metrics['map@100'] - baseline['map@100']:+.6f}",
                    f"{metrics['recall@100'] - baseline['recall@100']:+.6f}",
                    f"{row['selected_new_ratio']:.3f}",
                ])
                + ' |',
            )
    else:
        lines.append('| none |  |  |  |  |  |  |')

    lines.extend([
        '',
        '## Primary Router Per Dataset',
        '',
        '| Dataset | Baseline obj | Router obj | Delta obj | NDCG delta | MRR delta | MAP delta | Recall delta | q48 selected |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    primary = payload['primary_policy']
    for dataset, row in payload['primary_policy_per_dataset'].items():
        baseline = payload['per_dataset'][dataset]['baseline_metrics']
        metrics = row['metrics']
        lines.append(
            '| '
            + ' | '.join([
                f'`{dataset}`',
                f"{payload['per_dataset'][dataset]['baseline_objective']:.6f}",
                f"{row['objective']:.6f}",
                f"{row['objective'] - payload['per_dataset'][dataset]['baseline_objective']:+.6f}",
                f"{metrics['ndcg@10'] - baseline['ndcg@10']:+.6f}",
                f"{metrics['mrr@20'] - baseline['mrr@20']:+.6f}",
                f"{metrics['map@100'] - baseline['map@100']:+.6f}",
                f"{metrics['recall@100'] - baseline['recall@100']:+.6f}",
                f"{row['selected_new_ratio']:.3f}",
            ])
            + ' |',
        )
    lines.extend([
        '',
        f'Primary policy: `{primary}`',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    pairs = parse_pairs(args.pair)
    case_paths = parse_mapping(args.cases)
    rows: list[dict[str, Any]] = []
    rows_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for dataset, (baseline_path, new_path) in sorted(pairs.items()):
        case_ids = read_case_ids(Path(case_paths[dataset])) if dataset in case_paths else set()
        dataset_rows = build_query_rows(
            read_rankings(baseline_path),
            read_rankings(new_path),
            case_ids=case_ids,
            policy=args.policy,
        )
        for row in dataset_rows:
            row['dataset'] = dataset
            row['dataset_query_id'] = f"{dataset}:{row['query_id']}"
        rows.extend(dataset_rows)
        rows_by_dataset[dataset].extend(dataset_rows)

    rules = build_rules(rows, has_cases=any(row['is_case'] for row in rows))
    selectors = {name: selector for name, selector in rules}
    policy_metrics = sorted(
        [
            evaluate_rule(rows, name=name, selector=selector)
            for name, selector in rules
        ],
        key=lambda row: float(row['objective']),
        reverse=True,
    )
    baseline_metrics = next(
        row['metrics'] for row in policy_metrics
        if row['policy'] == 'always_baseline_q32'
    )
    new_metrics = next(
        row['metrics'] for row in policy_metrics
        if row['policy'] == 'always_new_q48'
    )
    aggregate_all_four = [
        row for row in policy_metrics
        if (
            row['policy'] != 'always_baseline_q32'
            and all(
                float(row['metrics'][metric]) >= float(baseline_metrics[metric]) - EPS
                for metric in METRICS
            )
        )
    ]
    primary_policy = 'q48_if_q32_q48_overlap3_ge0p4'
    if primary_policy not in selectors:
        raise KeyError(f'missing primary policy: {primary_policy}')
    per_dataset = summarize_dataset_baselines(rows_by_dataset)
    primary_per_dataset = evaluate_per_dataset(
        rows_by_dataset,
        primary_policy,
        selectors,
    )
    payload = {
        'aggregate_all_four_beat_baseline': aggregate_all_four,
        'baseline_metrics': baseline_metrics,
        'baseline_objective': objective(baseline_metrics),
        'common_query_count': len(rows),
        'config': {
            'cases': case_paths,
            'pairs': {
                dataset: {
                    'baseline': str(paths[0]),
                    'new': str(paths[1]),
                }
                for dataset, paths in sorted(pairs.items())
            },
            'policy': str(args.policy),
        },
        'new_metrics': new_metrics,
        'new_objective': objective(new_metrics),
        'per_dataset': per_dataset,
        'policy': str(args.policy),
        'policy_metrics': policy_metrics,
        'primary_policy': primary_policy,
        'primary_policy_deltas': metric_deltas(
            next(row for row in policy_metrics if row['policy'] == primary_policy),
            baseline_metrics,
        ),
        'primary_policy_per_dataset': primary_per_dataset,
    }
    summary_path = args.output_root / 'm416_three_domain_router_audit_summary.json'
    rows_path = args.output_root / 'm416_three_domain_router_audit_rows.jsonl'
    md_path = args.output_root / 'm416_three_domain_router_audit.md'
    write_json(summary_path, payload)
    write_jsonl(rows_path, rows)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_markdown(payload, topn=args.topn), encoding='utf-8')
    print(json.dumps({
        'baseline_metrics': baseline_metrics,
        'best_policy': policy_metrics[0],
        'new_metrics': new_metrics,
        'output_md': str(md_path),
        'output_rows': str(rows_path),
        'output_summary': str(summary_path),
        'primary_policy': next(row for row in policy_metrics if row['policy'] == primary_policy),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
