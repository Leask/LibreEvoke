#!/usr/bin/env python3
"""M770 proposal quality audit for rank-trace policy failures."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
    METRICS,
    TRACE_FEATURES,
    build_trace_rows,
    utility,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


CONTEXT_FEATURES = (
    'accepted_train_count',
    'best_train_count',
    'ctx_margin_at_10',
    'ctx_margin_at_20',
    'ctx_margin_at_50',
    'ctx_margin_at_100',
    'ctx_margin_at_128',
    'ctx_margin_at_256',
    'ctx_margin_delta_at_10',
    'ctx_margin_delta_at_20',
    'ctx_margin_delta_at_50',
    'ctx_margin_delta_at_100',
    'ctx_margin_delta_at_128',
    'ctx_margin_delta_at_256',
    'ctx_overlap_at_10',
    'ctx_overlap_at_20',
    'ctx_overlap_at_50',
    'ctx_overlap_at_100',
    'ctx_overlap_at_128',
    'ctx_overlap_at_256',
    'ctx_score_mean_delta',
    'ctx_score_std_delta',
    'ctx_threshold_delta_at_10',
    'ctx_threshold_delta_at_20',
    'ctx_threshold_delta_at_50',
    'ctx_threshold_delta_at_100',
    'ctx_threshold_delta_at_128',
    'ctx_threshold_delta_at_256',
    'ctx_top_mean_delta_at_10',
    'ctx_top_mean_delta_at_20',
    'ctx_top_mean_delta_at_50',
    'ctx_top_mean_delta_at_100',
    'ctx_top_mean_delta_at_128',
    'ctx_top_mean_delta_at_256',
    'scale',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy-json', required=True, type=Path)
    parser.add_argument(
        '--surface',
        action='append',
        required=True,
        help='name,scale_rows,query_rows',
    )
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=7701)
    parser.add_argument(
        '--m764-guard-feature',
        default='trace_position_keep_at_128',
    )
    parser.add_argument('--m764-guard-mode', default='le')
    parser.add_argument('--m764-guard-threshold', type=float, default=0.4765625)
    parser.add_argument(
        '--m768-guard-feature',
        default='trace_spearman_at_256',
    )
    parser.add_argument('--m768-guard-mode', default='ge')
    parser.add_argument(
        '--m768-guard-threshold',
        type=float,
        default=0.9999327649347676,
    )
    parser.add_argument('--title', default='M770 Proposal Quality Audit')
    return parser.parse_args()


def parse_surface(raw: str) -> dict[str, Any]:
    parts = raw.split(',', 2)
    if len(parts) != 3:
        raise ValueError(f'bad --surface, expected name,scale,query: {raw}')
    name, scale_rows, query_rows = parts
    return {
        'name': name,
        'query_rows': Path(query_rows),
        'scale_rows': Path(scale_rows),
    }


def guard_pass(row: dict[str, Any], feature: str, mode: str, threshold: float) -> bool:
    value = float(row[feature])
    if mode == 'le':
        return value <= threshold
    if mode == 'ge':
        return value >= threshold
    raise ValueError(f'unsupported guard mode: {mode}')


def metric_deltas(row: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        metric: float(row.get(metric, 0.0)) - float(baseline.get(metric, 0.0))
        for metric in METRICS
    }


def row_label(delta: dict[str, float]) -> dict[str, bool]:
    no_dense_spend = delta['dense_overlap_at_100'] >= -1.0e-12
    no_ub_spend = delta['candidate_upper_bound'] >= -1.0e-12
    ranking_nonnegative = (
        delta['map_at_100'] >= -1.0e-12
        and delta['ndcg_at_10'] >= -1.0e-12
        and delta['mrr_at_20'] >= -1.0e-12
    )
    ranking_positive = (
        delta['map_at_100'] > 1.0e-12
        or delta['ndcg_at_10'] > 1.0e-12
        or delta['mrr_at_20'] > 1.0e-12
    )
    return {
        'dense_spend': not no_dense_spend,
        'query_strict_safe': no_dense_spend and no_ub_spend and ranking_nonnegative,
        'query_strict_positive': (
            no_dense_spend
            and no_ub_spend
            and ranking_nonnegative
            and ranking_positive
        ),
        'query_utility_positive': utility(delta) > 1.0e-12,
    }


def load_surface(
    *,
    args: argparse.Namespace,
    policy_payload: dict[str, Any],
    surface: dict[str, Any],
) -> dict[str, Any]:
    scale_rows = iter_jsonl(surface['scale_rows'])
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    split_rows = {}
    for split in (args.train_split, args.eval_split):
        selected, trace_rows = build_trace_rows(
            args=args,
            policy_payload=policy_payload,
            scale_rows=scale_rows,
            split=split,
        )
        rows = []
        for key, row in selected.items():
            task, query_id = key
            baseline = query_rows[(task, query_id, split, 'm549_frozen')]
            delta = metric_deltas(row, baseline)
            features = {
                feature: float(row[feature])
                for feature in CONTEXT_FEATURES
                if feature in row and row[feature] is not None
            }
            features.update(trace_rows[key])
            labels = row_label(delta)
            labels.update({
                'm764_keep': guard_pass(
                    features,
                    args.m764_guard_feature,
                    args.m764_guard_mode,
                    args.m764_guard_threshold,
                ),
                'm768_keep': guard_pass(
                    features,
                    args.m768_guard_feature,
                    args.m768_guard_mode,
                    args.m768_guard_threshold,
                ),
            })
            rows.append({
                'delta': delta,
                'dim': int(row['dim']),
                'direction': float(row['direction']),
                'features': features,
                'labels': labels,
                'query_id': query_id,
                'scale': float(row['scale']),
                'split': split,
                'task': task,
            })
        split_rows[split] = rows
    return {
        **surface,
        'rows': split_rows,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    task_counts: dict[str, Counter[str]] = defaultdict(Counter)
    signature_counts: dict[str, Counter[str]] = defaultdict(Counter)
    intersections = Counter()
    for row in rows:
        labels = row['labels']
        counts['selected'] += 1
        task = row['task']
        signature = f"{row['dim']}:{row['direction']:+.0f}"
        task_counts[task]['selected'] += 1
        signature_counts[signature]['selected'] += 1
        for label, value in labels.items():
            if bool(value):
                counts[label] += 1
                task_counts[task][label] += 1
                signature_counts[signature][label] += 1
        for left, right in (
            ('m764_keep', 'query_strict_positive'),
            ('m768_keep', 'query_strict_positive'),
            ('m768_keep', 'query_utility_positive'),
            ('m768_keep', 'query_strict_safe'),
        ):
            if labels.get(left) and labels.get(right):
                intersections[f'{left}__and__{right}'] += 1
    return {
        'counts': dict(counts),
        'intersections': dict(intersections),
        'signature_counts': {
            key: dict(value)
            for key, value in sorted(
                signature_counts.items(),
                key=lambda item: item[1].get('query_strict_positive', 0),
                reverse=True,
            )[:25]
        },
        'task_counts': {
            key: dict(value)
            for key, value in sorted(task_counts.items())
        },
    }


def feature_values(
    rows: list[dict[str, Any]],
    feature: str,
    label: str,
) -> tuple[list[float], list[float]]:
    pos = []
    neg = []
    for row in rows:
        if feature not in row['features']:
            continue
        target = pos if row['labels'].get(label) else neg
        target.append(float(row['features'][feature]))
    return pos, neg


def mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def variance(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mu = mean(values)
    return sum((value - mu) ** 2 for value in values) / (len(values) - 1)


def feature_separation(
    rows: list[dict[str, Any]],
    *,
    label: str,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    features = sorted({key for row in rows for key in row['features']})
    output = []
    for feature in features:
        pos, neg = feature_values(rows, feature, label)
        if len(pos) < 3 or len(neg) < 3:
            continue
        pos_mean = mean(pos)
        neg_mean = mean(neg)
        pooled = math.sqrt((variance(pos) + variance(neg)) / 2.0)
        effect = 0.0 if pooled <= 0.0 else (pos_mean - neg_mean) / pooled
        output.append({
            'effect': effect,
            'feature': feature,
            'negative_mean': neg_mean,
            'negative_n': len(neg),
            'positive_mean': pos_mean,
            'positive_n': len(pos),
        })
    output.sort(key=lambda row: abs(float(row['effect'])), reverse=True)
    return output[:top_n]


def aggregate_surfaces(surfaces: list[dict[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'splits': {},
        'surfaces': {},
    }
    for surface in surfaces:
        surface_payload = {}
        for split, rows in surface['rows'].items():
            surface_payload[split] = summarize_rows(rows)
            payload['splits'].setdefault(split, []).extend(rows)
        payload['surfaces'][surface['name']] = surface_payload
    payload['aggregate'] = {
        split: summarize_rows(rows)
        for split, rows in payload['splits'].items()
    }
    payload['feature_separation'] = {
        split: {
            'm768_keep': feature_separation(rows, label='m768_keep'),
            'query_strict_positive': feature_separation(
                rows,
                label='query_strict_positive',
            ),
            'query_utility_positive': feature_separation(
                rows,
                label='query_utility_positive',
            ),
        }
        for split, rows in payload['splits'].items()
    }
    del payload['splits']
    return payload


def rate(counts: dict[str, int], key: str) -> float:
    return float(counts.get(key, 0)) / max(1.0, float(counts.get('selected', 0)))


def make_decision(payload: dict[str, Any]) -> str:
    test_counts = payload['aggregate']['test']['counts']
    keep_rate = rate(test_counts, 'm768_keep')
    positive_rate = rate(test_counts, 'query_strict_positive')
    if positive_rate < 0.05:
        return (
            'M770 finds sparse safe-positive proposal mass; rebuild proposal '
            'generation before more policy tuning.'
        )
    if keep_rate < 0.05:
        return (
            'M770 finds safe-positive proposal mass, but the robust '
            'rank-trace guard is too conservative; do not tune thresholds, '
            'test a richer native online accept/fallback.'
        )
    return (
        'M770 finds enough guarded proposal mass for an online native '
        'accept/fallback smoke.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M770 audits whether the current proposal generator leaves enough',
        'safe-positive rows for further policy work.',
        '',
        '## Aggregate Counts',
        '',
        '| Split | Selected | M764 Keep | M768 Keep | Strict Safe | '
        'Strict Positive | M768+Strict Positive | Utility Positive | '
        'Dense Spend |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for split in ('dev', 'test'):
        counts = payload['aggregate'][split]['counts']
        intersections = payload['aggregate'][split]['intersections']
        lines.append(
            '| {split} | {selected} | {m764} | {m768} | {strict_safe} | '
            '{strict_pos} | {m768_strict_pos} | {utility_pos} | '
            '{dense_spend} |'.format(
                split=split,
                selected=counts.get('selected', 0),
                m764=counts.get('m764_keep', 0),
                m768=counts.get('m768_keep', 0),
                strict_safe=counts.get('query_strict_safe', 0),
                strict_pos=counts.get('query_strict_positive', 0),
                m768_strict_pos=intersections.get(
                    'm768_keep__and__query_strict_positive',
                    0,
                ),
                utility_pos=counts.get('query_utility_positive', 0),
                dense_spend=counts.get('dense_spend', 0),
            )
        )
    lines.extend([
        '',
        '## Surface Counts',
        '',
        '| Surface | Split | Selected | M768 Keep | Strict Positive | '
        'Utility Positive | Dense Spend |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for surface_name, surface in payload['surfaces'].items():
        for split in ('dev', 'test'):
            counts = surface[split]['counts']
            lines.append(
                '| {surface} | {split} | {selected} | {m768} | '
                '{strict_pos} | {utility_pos} | {dense_spend} |'.format(
                    surface=surface_name,
                    split=split,
                    selected=counts.get('selected', 0),
                    m768=counts.get('m768_keep', 0),
                    strict_pos=counts.get('query_strict_positive', 0),
                    utility_pos=counts.get('query_utility_positive', 0),
                    dense_spend=counts.get('dense_spend', 0),
                )
            )
    lines.extend([
        '',
        '## Top Test Task Counts',
        '',
        '| Task | Selected | M768 Keep | Strict Positive | Dense Spend |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    task_counts = payload['aggregate']['test']['task_counts']
    for task, counts in task_counts.items():
        lines.append(
            '| {task} | {selected} | {m768} | {strict_pos} | '
            '{dense_spend} |'.format(
                task=task,
                selected=counts.get('selected', 0),
                m768=counts.get('m768_keep', 0),
                strict_pos=counts.get('query_strict_positive', 0),
                dense_spend=counts.get('dense_spend', 0),
            )
        )
    lines.extend([
        '',
        '## Strongest Test Feature Separation',
        '',
        '### M768 Keep',
        '',
        '| Feature | Effect | Positive Mean | Negative Mean |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in payload['feature_separation']['test']['m768_keep'][:10]:
        lines.append(
            '| {feature} | {effect:+.3f} | {pos:.6g} | {neg:.6g} |'.format(
                feature=row['feature'],
                effect=float(row['effect']),
                pos=float(row['positive_mean']),
                neg=float(row['negative_mean']),
            )
        )
    lines.extend([
        '',
        '### Query Strict Positive',
        '',
        '| Feature | Effect | Positive Mean | Negative Mean |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in payload['feature_separation']['test']['query_strict_positive'][:10]:
        lines.append(
            '| {feature} | {effect:+.3f} | {pos:.6g} | {neg:.6g} |'.format(
                feature=row['feature'],
                effect=float(row['effect']),
                pos=float(row['positive_mean']),
                neg=float(row['negative_mean']),
            )
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines))


def run(args: argparse.Namespace) -> dict[str, Any]:
    policy_payload = json.loads(args.policy_json.read_text())
    surfaces = [
        load_surface(
            args=args,
            policy_payload=policy_payload,
            surface=parse_surface(raw),
        )
        for raw in args.surface
    ]
    payload = aggregate_surfaces(surfaces)
    payload['config'] = {
        'm764_guard': {
            'feature': args.m764_guard_feature,
            'mode': args.m764_guard_mode,
            'threshold': args.m764_guard_threshold,
        },
        'm768_guard': {
            'feature': args.m768_guard_feature,
            'mode': args.m768_guard_mode,
            'threshold': args.m768_guard_threshold,
        },
        'policy_json': str(args.policy_json),
        'surfaces': [
            {
                'name': parse_surface(raw)['name'],
                'raw': raw,
            }
            for raw in args.surface
        ],
    }
    payload['decision'] = make_decision(payload)
    payload['schema'] = 'm770_proposal_quality_audit_v1'
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
        'test_m768_keep': (
            payload['aggregate']['test']['counts'].get('m768_keep', 0)
        ),
        'test_selected': (
            payload['aggregate']['test']['counts'].get('selected', 0)
        ),
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
