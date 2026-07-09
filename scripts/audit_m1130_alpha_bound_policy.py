#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from audit_m1111_profile_choice_oracle import aggregate, delta
from audit_m1122_query_tradeoff import (
    FEATURES,
    load_data,
    metric_delta,
    metrics_for_alpha,
    parse_alphas,
    feature_row,
)
from research_sae_common import write_json


INFERENCE_FEATURES = tuple(
    feature for feature in FEATURES
    if not feature.startswith('best_pos_')
    and feature not in {
        'lex_top1_label',
        'atom_top1_label',
        'positive_candidate_count',
    }
)


METRICS = (
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
    'recall_at_100',
)


@dataclass(frozen=True)
class QueryRow:
    dataset: str
    query_key: str
    query_id: str
    metrics_by_alpha: dict[float, dict[str, float]]
    features: dict[str, float]


@dataclass(frozen=True)
class Policy:
    name: str
    low_alpha: float
    high_alpha: float
    feature: str | None = None
    op: str | None = None
    threshold: float | None = None

    def alpha(self, row: QueryRow) -> float:
        if self.feature is None:
            return self.high_alpha
        value = row.features[self.feature]
        assert self.op is not None
        assert self.threshold is not None
        if self.op == 'ge':
            use_high = value >= self.threshold
        elif self.op == 'le':
            use_high = value <= self.threshold
        else:
            raise ValueError(f'unknown op: {self.op}')
        return self.high_alpha if use_high else self.low_alpha

    def as_dict(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'low_alpha': self.low_alpha,
            'high_alpha': self.high_alpha,
            'feature': self.feature,
            'op': self.op,
            'threshold': self.threshold,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1130 global alpha-bound policy audit.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--train-split', default='train')
    parser.add_argument('--eval-split', default='heldout')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--alphas',
        default='0,0.25,0.3,0.5,0.6,0.75',
        help='Comma-separated additive atom alphas.',
    )
    parser.add_argument(
        '--min-policy-fraction',
        type=float,
        default=0.05,
        help='Minimum train-query fraction on each side of a feature policy.',
    )
    return parser.parse_args()


def build_rows(
    *,
    candidate_glob: str,
    query_glob: str,
    split: str,
    alphas: Sequence[float],
    top_k: int,
) -> list[QueryRow]:
    query_meta, candidates = load_data(candidate_glob, query_glob)
    rows: list[QueryRow] = []
    for query_key, meta in sorted(query_meta.items()):
        if meta.get('split') != split:
            continue
        candidate_rows = candidates.get(query_key, [])
        metrics_by_alpha = {}
        for alpha in alphas:
            metrics, _ranked = metrics_for_alpha(
                candidate_rows,
                meta,
                alpha=alpha,
                top_k=top_k,
            )
            metrics_by_alpha[alpha] = metrics
        rows.append(
            QueryRow(
                dataset=str(meta['dataset']),
                query_key=query_key,
                query_id=str(meta['query_id']),
                metrics_by_alpha=metrics_by_alpha,
                features=feature_row(candidate_rows),
            )
        )
    return rows


def metric_score(metrics: Mapping[str, float]) -> tuple[float, float, float, float]:
    return (
        float(metrics['map_at_100']),
        float(metrics['ndcg_at_10']),
        float(metrics['mrr_at_20']),
        float(metrics['recall_at_100']),
    )


def quantiles(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    sorted_values = sorted(values)
    result = []
    for numerator in range(1, 10):
        index = round((len(sorted_values) - 1) * numerator / 10)
        result.append(float(sorted_values[index]))
    return sorted(set(result))


def candidate_policies(
    rows: Sequence[QueryRow],
    alphas: Sequence[float],
) -> list[Policy]:
    policies = [
        Policy(
            name=f'fixed_alpha_{alpha:.2f}',
            low_alpha=alpha,
            high_alpha=alpha,
        )
        for alpha in alphas
    ]
    for feature in INFERENCE_FEATURES:
        thresholds = quantiles([row.features[feature] for row in rows])
        for threshold in thresholds:
            for low_alpha in alphas:
                for high_alpha in alphas:
                    if high_alpha <= low_alpha:
                        continue
                    for op in ('ge', 'le'):
                        policies.append(
                            Policy(
                                name=(
                                    f'{feature}_{op}_{threshold:.6g}_'
                                    f'{low_alpha:.2f}_{high_alpha:.2f}'
                                ),
                                low_alpha=low_alpha,
                                high_alpha=high_alpha,
                                feature=feature,
                                op=op,
                                threshold=threshold,
                            )
                        )
    return policies


def evaluate_policy(
    rows: Sequence[QueryRow],
    policy: Policy,
) -> dict[str, Any]:
    by_dataset_rows: dict[str, list[dict[str, float]]] = {}
    alpha_counts: dict[str, int] = {}
    for row in rows:
        alpha = policy.alpha(row)
        alpha_counts[f'{alpha:.6f}'] = alpha_counts.get(f'{alpha:.6f}', 0) + 1
        by_dataset_rows.setdefault(row.dataset, []).append(
            row.metrics_by_alpha[alpha]
        )
    by_dataset = {
        dataset: aggregate(dataset_rows)
        for dataset, dataset_rows in sorted(by_dataset_rows.items())
    }
    macro = aggregate([by_dataset[dataset] for dataset in sorted(by_dataset)])
    return {
        'policy': policy.as_dict(),
        'alpha_counts': dict(sorted(alpha_counts.items())),
        'macro': macro,
        'by_dataset': by_dataset,
    }


def evaluate_oracle(rows: Sequence[QueryRow]) -> dict[str, Any]:
    by_dataset_rows: dict[str, list[dict[str, float]]] = {}
    alpha_counts: dict[str, int] = {}
    for row in rows:
        alpha = max(row.metrics_by_alpha, key=lambda item: metric_score(
            row.metrics_by_alpha[item],
        ))
        alpha_counts[f'{alpha:.6f}'] = alpha_counts.get(f'{alpha:.6f}', 0) + 1
        by_dataset_rows.setdefault(row.dataset, []).append(
            row.metrics_by_alpha[alpha]
        )
    by_dataset = {
        dataset: aggregate(dataset_rows)
        for dataset, dataset_rows in sorted(by_dataset_rows.items())
    }
    macro = aggregate([by_dataset[dataset] for dataset in sorted(by_dataset)])
    return {
        'policy': {
            'name': 'query_metric_oracle',
            'note': 'qrels-only ceiling, not deployable',
        },
        'alpha_counts': dict(sorted(alpha_counts.items())),
        'macro': macro,
        'by_dataset': by_dataset,
    }


def dataset_damage(
    row: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    damaged = {}
    for dataset, metrics in row['by_dataset'].items():
        diff = delta(metrics, baseline['by_dataset'][dataset])
        if any(float(diff[metric]) < -1.0e-12 for metric in METRICS):
            damaged[dataset] = diff
    return {
        'count': len(damaged),
        'datasets': damaged,
    }


def row_delta(
    row: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, float]:
    return metric_delta(row['macro'], baseline['macro'])


def select_best_policy(
    train_rows: Sequence[QueryRow],
    policies: Sequence[Policy],
) -> tuple[Policy, dict[str, Any]]:
    if not policies:
        raise ValueError('at least one policy is required')
    best_policy = policies[0]
    best_eval = evaluate_policy(train_rows, best_policy)
    for policy in policies[1:]:
        policy_eval = evaluate_policy(train_rows, policy)
        if metric_score(policy_eval['macro']) > metric_score(best_eval['macro']):
            best_policy = policy
            best_eval = policy_eval
    return best_policy, best_eval


def filter_non_degenerate_policies(
    rows: Sequence[QueryRow],
    policies: Sequence[Policy],
    *,
    min_fraction: float,
) -> list[Policy]:
    if not rows:
        return list(policies)
    minimum = max(1, round(len(rows) * min_fraction))
    filtered = []
    for policy in policies:
        counts: dict[str, int] = {}
        for row in rows:
            alpha = policy.alpha(row)
            counts[f'{alpha:.6f}'] = counts.get(f'{alpha:.6f}', 0) + 1
        if len(counts) < 2:
            continue
        if min(counts.values()) < minimum:
            continue
        filtered.append(policy)
    return filtered


def fixed_baselines(
    rows: Sequence[QueryRow],
    alphas: Sequence[float],
) -> dict[str, dict[str, Any]]:
    return {
        f'fixed_alpha_{alpha:.2f}': evaluate_policy(
            rows,
            Policy(
                name=f'fixed_alpha_{alpha:.2f}',
                low_alpha=alpha,
                high_alpha=alpha,
            ),
        )
        for alpha in alphas
    }


def attach_comparisons(
    rows: Mapping[str, dict[str, Any]],
    baseline_names: Sequence[str],
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for name, row in rows.items():
        comparisons = {}
        for baseline_name in baseline_names:
            baseline = rows[baseline_name]
            comparisons[baseline_name] = {
                'macro_delta': row_delta(row, baseline),
                'dataset_damage': dataset_damage(row, baseline),
            }
        payload[name] = {
            **row,
            'comparisons': comparisons,
        }
    return payload


def render_metric_row(metrics: Mapping[str, float]) -> str:
    return (
        f'{metrics["recall_at_100"]:.6f} | '
        f'{metrics["mrr_at_20"]:.6f} | '
        f'{metrics["ndcg_at_10"]:.6f} | '
        f'{metrics["map_at_100"]:.6f}'
    )


def render_delta_row(metrics: Mapping[str, float]) -> str:
    return (
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f}'
    )


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    selected = payload['selected_feature_policy']
    selected_eval = payload['eval_policies'][selected['name']]
    fixed_060 = payload['eval_policies'].get('fixed_alpha_0.60')
    lines = [
        '# ii42 M1130 Alpha-Bound Policy Audit',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## Train-Selected Policies',
        '',
        f'- Fixed alpha by train score: '
        f'`{payload["selected_fixed_policy"]["name"]}`',
        f'- Feature policy by train score: `{selected["name"]}`',
        '',
        '### Feature Policy',
        '',
        '```json',
        str(selected).replace("'", '"'),
        '```',
        '',
        '## Eval Macro',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Alpha counts |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for name in payload['eval_policy_order']:
        row = payload['eval_policies'][name]
        counts = ', '.join(
            f'{alpha}:{count}' for alpha, count in row['alpha_counts'].items()
        )
        lines.append(
            f'| `{name}` | {render_metric_row(row["macro"])} | {counts} |'
        )

    lines.extend([
        '',
        '## Selected Policy Deltas',
        '',
        '| Baseline | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 | '
        'Damaged datasets |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for baseline in payload['baseline_names']:
        comparison = selected_eval['comparisons'][baseline]
        lines.append(
            f'| `{baseline}` | '
            f'{render_delta_row(comparison["macro_delta"])} | '
            f'{comparison["dataset_damage"]["count"]} |'
        )

    if fixed_060 is not None:
        comparison = selected_eval['comparisons']['fixed_alpha_0.60']
        damaged = comparison['dataset_damage']['datasets']
        lines.extend([
            '',
            '## Selected Damage Versus Fixed Alpha 0.60',
            '',
            '| Dataset | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for dataset, metrics in sorted(damaged.items()):
            lines.append(f'| `{dataset}` | {render_delta_row(metrics)} |')

    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    alphas = parse_alphas(args.alphas)
    train_rows = build_rows(
        candidate_glob=args.candidate_glob,
        query_glob=args.query_glob,
        split=args.train_split,
        alphas=alphas,
        top_k=args.top_k,
    )
    eval_rows = build_rows(
        candidate_glob=args.candidate_glob,
        query_glob=args.query_glob,
        split=args.eval_split,
        alphas=alphas,
        top_k=args.top_k,
    )
    policies = candidate_policies(train_rows, alphas)
    fixed_policies = [policy for policy in policies if policy.feature is None]
    feature_policies = [
        policy for policy in policies
        if policy.feature is not None
    ]
    non_degenerate_feature_policies = filter_non_degenerate_policies(
        train_rows,
        feature_policies,
        min_fraction=args.min_policy_fraction,
    )
    selected_fixed_policy, selected_fixed_train = select_best_policy(
        train_rows,
        fixed_policies,
    )
    selected_feature_policy, selected_feature_train = select_best_policy(
        train_rows,
        non_degenerate_feature_policies,
    )
    train_fixed = fixed_baselines(train_rows, alphas)
    eval_fixed = fixed_baselines(eval_rows, alphas)
    train_feature_policy = evaluate_policy(train_rows, selected_feature_policy)
    eval_feature_policy = evaluate_policy(eval_rows, selected_feature_policy)
    train_oracle = evaluate_oracle(train_rows)
    eval_oracle = evaluate_oracle(eval_rows)
    train_rows_by_name = {
        **train_fixed,
        selected_feature_policy.name: train_feature_policy,
        'query_metric_oracle': train_oracle,
    }
    eval_rows_by_name = {
        **eval_fixed,
        selected_feature_policy.name: eval_feature_policy,
        'query_metric_oracle': eval_oracle,
    }
    baseline_names = [
        name for name in ('fixed_alpha_0.00', 'fixed_alpha_0.50',
                         'fixed_alpha_0.60')
        if name in eval_rows_by_name
    ]
    eval_policies = attach_comparisons(eval_rows_by_name, baseline_names)
    train_policies = attach_comparisons(train_rows_by_name, baseline_names)
    fixed_060 = eval_policies.get('fixed_alpha_0.60')
    selected = eval_policies[selected_feature_policy.name]
    selected_delta_060 = (
        selected['comparisons']['fixed_alpha_0.60']['macro_delta']
        if fixed_060 is not None
        else {metric: 0.0 for metric in METRICS}
    )
    improves_fixed_060 = all(
        selected_delta_060[metric] > 1.0e-12
        for metric in METRICS
    )
    verdict = (
        'promote_feature_policy_candidate'
        if improves_fixed_060
        else 'reject_feature_policy_keep_fixed_band'
    )
    interpretation = (
        'The selected global feature policy improves every macro metric over '
        'fixed alpha 0.60 on heldout, so it is a candidate for a broader '
        'native replay.'
        if improves_fixed_060
        else 'The selected global inference-time feature policy does not beat '
        'the fixed alpha 0.60 heldout operating point on all macro metrics. '
        'This means M1129 should currently be kept as a bounded fixed-alpha '
        'band result, not promoted into another selector-training loop.'
    )
    eval_policy_order = [
        name for name in (
            'fixed_alpha_0.00',
            'fixed_alpha_0.25',
            'fixed_alpha_0.50',
            'fixed_alpha_0.60',
            'fixed_alpha_0.75',
            selected_feature_policy.name,
            'query_metric_oracle',
        )
        if name in eval_policies
    ]
    eval_policy_order = list(dict.fromkeys(eval_policy_order))
    return {
        'schema': 'm1130_alpha_bound_policy_v1',
        'train_split': args.train_split,
        'eval_split': args.eval_split,
        'top_k': args.top_k,
        'alphas': alphas,
        'inference_features': INFERENCE_FEATURES,
        'train_query_count': len(train_rows),
        'eval_query_count': len(eval_rows),
        'candidate_policy_count': len(policies),
        'feature_policy_count': len(feature_policies),
        'non_degenerate_feature_policy_count': len(
            non_degenerate_feature_policies
        ),
        'min_policy_fraction': args.min_policy_fraction,
        'selected_fixed_policy': selected_fixed_policy.as_dict(),
        'selected_fixed_train_macro': selected_fixed_train['macro'],
        'selected_feature_policy': selected_feature_policy.as_dict(),
        'selected_feature_train_macro': selected_feature_train['macro'],
        'baseline_names': baseline_names,
        'train_policies': train_policies,
        'eval_policies': eval_policies,
        'eval_policy_order': eval_policy_order,
        'verdict': verdict,
        'interpretation': interpretation,
    }


def main() -> int:
    args = parse_args()
    payload = build_payload(args)
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
