#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import write_json
from audit_m1110_candidate_score_profile_replay import (
    METRICS,
    load_jsonl,
    metric_row,
    profile_scores,
)
from audit_m1111_profile_choice_oracle import (
    ALT_PROFILE,
    BASE_PROFILE,
    aggregate,
    auc,
    delta,
)
from train_m1112_profile_selector_smoke import alt_is_better


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1114 boundary trace audit for the M1110/M1111 profile oracle.'
        ),
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def ranked_scores(scores: Mapping[str, float]) -> list[tuple[str, float]]:
    return sorted(
        scores.items(),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )


def ranks(ranked: Sequence[tuple[str, float]]) -> dict[str, int]:
    return {doc_id: rank for rank, (doc_id, _score) in enumerate(ranked, start=1)}


def cutoff(ranked: Sequence[tuple[str, float]], top_k: int) -> float:
    if not ranked:
        return 0.0
    index = min(top_k, len(ranked)) - 1
    return float(ranked[index][1])


def average(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(float(value) for value in values) / len(values))


def stddev(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    mean = average(values)
    return math.sqrt(average([(float(value) - mean) ** 2 for value in values]))


def summarize_values(values: Sequence[float | int]) -> dict[str, float]:
    if not values:
        return {
            'count': 0.0,
            'mean': 0.0,
            'std': 0.0,
            'min': 0.0,
            'max': 0.0,
        }
    numeric = [float(value) for value in values]
    return {
        'count': float(len(numeric)),
        'mean': average(numeric),
        'std': stddev(numeric),
        'min': min(numeric),
        'max': max(numeric),
    }


def profile_metric(
    rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    *,
    profile: str,
    top_k: int,
) -> dict[str, float]:
    labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
    scores = profile_scores(rows, profile=profile)
    ranked = [doc_id for doc_id, _score in ranked_scores(scores)]
    return metric_row(
        ranked,
        labels,
        relevant_count=int(meta.get('relevant_count', 0)),
        top_k=top_k,
    )


def query_boundary_trace(
    rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    *,
    top_k: int,
) -> dict[str, Any]:
    labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
    base_scores = profile_scores(rows, profile=BASE_PROFILE)
    alt_scores = profile_scores(rows, profile=ALT_PROFILE)
    base_ranked = ranked_scores(base_scores)
    alt_ranked = ranked_scores(alt_scores)
    base_ranks = ranks(base_ranked)
    alt_ranks = ranks(alt_ranked)
    base_top = {doc_id for doc_id, _score in base_ranked[:top_k]}
    alt_top = {doc_id for doc_id, _score in alt_ranked[:top_k]}
    union_top = base_top | alt_top
    base_cutoff = cutoff(base_ranked, top_k)
    alt_cutoff = cutoff(alt_ranked, top_k)
    promoted = alt_top - base_top
    demoted = base_top - alt_top
    positive_promotions = sum(1 for doc_id in promoted if labels.get(doc_id, 0))
    positive_demotions = sum(1 for doc_id in demoted if labels.get(doc_id, 0))
    negative_promotions = sum(1 for doc_id in promoted if not labels.get(doc_id, 0))
    negative_demotions = sum(1 for doc_id in demoted if not labels.get(doc_id, 0))
    base_top_relevant = sum(1 for doc_id in base_top if labels.get(doc_id, 0))
    alt_top_relevant = sum(1 for doc_id in alt_top if labels.get(doc_id, 0))
    top10_base = {doc_id for doc_id, _score in base_ranked[:10]}
    top10_alt = {doc_id for doc_id, _score in alt_ranked[:10]}
    top10_base_relevant = sum(1 for doc_id in top10_base if labels.get(doc_id, 0))
    top10_alt_relevant = sum(1 for doc_id in top10_alt if labels.get(doc_id, 0))
    score_deltas = [
        float(alt_scores.get(doc_id, 0.0)) - float(base_scores.get(doc_id, 0.0))
        for doc_id in union_top
    ]
    promoted_margins = [
        float(alt_scores.get(doc_id, 0.0)) - alt_cutoff
        for doc_id in promoted
    ]
    demoted_margins = [
        float(base_scores.get(doc_id, 0.0)) - base_cutoff
        for doc_id in demoted
    ]
    positive_rank_deltas = []
    positive_rank_improvements = 0
    positive_rank_worsenings = 0
    for doc_id, label in labels.items():
        if not label:
            continue
        base_rank = base_ranks.get(doc_id, len(base_ranked) + 1)
        alt_rank = alt_ranks.get(doc_id, len(alt_ranked) + 1)
        rank_delta = float(base_rank - alt_rank)
        positive_rank_deltas.append(rank_delta)
        if rank_delta > 0.0:
            positive_rank_improvements += 1
        elif rank_delta < 0.0:
            positive_rank_worsenings += 1
    base_metrics = profile_metric(rows, meta, profile=BASE_PROFILE, top_k=top_k)
    alt_metrics = profile_metric(rows, meta, profile=ALT_PROFILE, top_k=top_k)
    alt_label = alt_is_better(base_metrics, alt_metrics)
    top_jaccard = len(base_top & alt_top) / max(1, len(base_top | alt_top))
    trace_features = {
        'top100_churn': float(len(promoted) + len(demoted)),
        'top100_jaccard': top_jaccard,
        'base_alt_cutoff_delta': alt_cutoff - base_cutoff,
        'union_top_score_delta_mean': average(score_deltas),
        'union_top_score_delta_std': stddev(score_deltas),
        'promoted_margin_mean': average(promoted_margins),
        'demoted_margin_mean': average(demoted_margins),
    }
    label_trace_features = {
        'positive_rank_delta_mean': average(positive_rank_deltas),
        'positive_rank_delta_std': stddev(positive_rank_deltas),
    }
    return {
        'query_key': f'{meta["dataset"]}::{meta["query_id"]}',
        'dataset': meta['dataset'],
        'split': meta.get('split'),
        'candidate_count': len(rows),
        'relevant_count': int(meta.get('relevant_count', 0)),
        'candidate_relevant_count': sum(labels.values()),
        'base': base_metrics,
        'alternate': alt_metrics,
        'alt_label': alt_label,
        'metric_delta_alt_vs_base': delta(alt_metrics, base_metrics),
        'movement': {
            'base_top_relevant': base_top_relevant,
            'alt_top_relevant': alt_top_relevant,
            'top100_relevant_delta': alt_top_relevant - base_top_relevant,
            'top10_relevant_delta': top10_alt_relevant - top10_base_relevant,
            'positive_promotions': positive_promotions,
            'positive_demotions': positive_demotions,
            'negative_promotions': negative_promotions,
            'negative_demotions': negative_demotions,
            'positive_rank_improvements': positive_rank_improvements,
            'positive_rank_worsenings': positive_rank_worsenings,
        },
        'trace_features': trace_features,
        'label_trace_features': label_trace_features,
    }


def grouped_traces(
    traces: Sequence[Mapping[str, Any]],
    *,
    key: str,
) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for trace in traces:
        groups[str(trace[key])].append(trace)
    return dict(groups)


def aggregate_metrics(
    traces: Sequence[Mapping[str, Any]],
    metric_key: str,
) -> dict[str, float]:
    return aggregate([trace[metric_key] for trace in traces])


def sum_movement(
    traces: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    keys = sorted({
        key
        for trace in traces
        for key in trace['movement']
    })
    return {
        key: float(sum(float(trace['movement'][key]) for trace in traces))
        for key in keys
    }


def movement_rates(traces: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    count = max(1, len(traces))
    positive_delta = sum(
        1 for trace in traces
        if trace['movement']['top100_relevant_delta'] > 0
    )
    negative_delta = sum(
        1 for trace in traces
        if trace['movement']['top100_relevant_delta'] < 0
    )
    rank_only_wins = sum(
        1 for trace in traces
        if trace['alt_label']
        and trace['movement']['top100_relevant_delta'] <= 0
    )
    recall_wins = sum(
        1 for trace in traces
        if trace['alt_label']
        and trace['movement']['top100_relevant_delta'] > 0
    )
    return {
        'query_count': float(len(traces)),
        'alt_win_rate': average([1.0 if trace['alt_label'] else 0.0 for trace in traces]),
        'positive_top100_delta_rate': positive_delta / count,
        'negative_top100_delta_rate': negative_delta / count,
        'alt_win_with_recall_gain_rate': recall_wins / count,
        'alt_win_rank_only_rate': rank_only_wins / count,
    }


def summarize_group(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    base = aggregate_metrics(traces, 'base')
    alternate = aggregate_metrics(traces, 'alternate')
    oracle = aggregate([
        trace['alternate'] if trace['alt_label'] else trace['base']
        for trace in traces
    ])
    return {
        'query_count': len(traces),
        'base': base,
        'alternate': alternate,
        'oracle': oracle,
        'alternate_delta_vs_base': delta(alternate, base),
        'oracle_delta_vs_base': delta(oracle, base),
        'movement_sum': sum_movement(traces),
        'movement_rates': movement_rates(traces),
    }


def feature_auc(
    traces: Sequence[Mapping[str, Any]],
    *,
    feature_key: str,
) -> dict[str, float]:
    values: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for trace in traces:
        label = 1 if trace['alt_label'] else 0
        for feature, value in trace[feature_key].items():
            values[feature].append((float(value), label))
    return {
        feature: auc(feature_values)
        for feature, feature_values in values.items()
    }


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    heldout = payload['heldout']
    lines = [
        '# ii42 M1114 Boundary Trace Profile Oracle Audit',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## Heldout Metrics',
        '',
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name in ('base', 'alternate', 'oracle'):
        metrics = heldout[name]
        lines.append(
            f'| `{name}` | '
            f'{metrics["recall_at_100"]:.6f} | '
            f'{metrics["mrr_at_20"]:.6f} | '
            f'{metrics["ndcg_at_10"]:.6f} | '
            f'{metrics["map_at_100"]:.6f} |'
        )
    lines.extend([
        '',
        '## Heldout Movement Rates',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ])
    for name, value in heldout['movement_rates'].items():
        lines.append(f'| `{name}` | {float(value):.6f} |')
    lines.extend([
        '',
        '## Heldout Movement Sum',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ])
    for name, value in heldout['movement_sum'].items():
        lines.append(f'| `{name}` | {float(value):.0f} |')
    lines.extend([
        '',
        '## Deployable Trace Feature AUC',
        '',
        '| Feature | AUC |',
        '| --- | ---: |',
    ])
    for name, value in sorted(
        payload['heldout_trace_feature_auc'].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        lines.append(f'| `{name}` | {value:.6f} |')
    lines.extend([
        '',
        '## Label-Derived Trace Feature AUC',
        '',
        '| Feature | AUC |',
        '| --- | ---: |',
    ])
    for name, value in sorted(
        payload['heldout_label_trace_feature_auc'].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        lines.append(f'| `{name}` | {value:.6f} |')
    lines.extend([
        '',
        '## Per Dataset Heldout Summary',
        '',
        '| Dataset | Queries | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 | '
        'Alt Win Rate | Pos Top100 Delta Rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, summary in sorted(payload['heldout_by_dataset'].items()):
        metrics = summary['alternate_delta_vs_base']
        rates = summary['movement_rates']
        lines.append(
            f'| `{dataset}` | {summary["query_count"]} | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} | '
            f'{rates["alt_win_rate"]:.6f} | '
            f'{rates["positive_top100_delta_rate"]:.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def verdict_and_interpretation(
    summary: Mapping[str, Any],
    trace_auc: Mapping[str, float],
) -> tuple[str, str]:
    oracle_delta = summary['oracle_delta_vs_base']
    rates = summary['movement_rates']
    best_trace_auc = max(trace_auc.values(), default=0.5)
    if oracle_delta['map_at_100'] < 0.005:
        return (
            'stop_low_oracle',
            'Profile switching no longer has enough oracle headroom on this '
            'export surface. Keep the fixed additive profile.',
        )
    if best_trace_auc < 0.62:
        return (
            'stop_selector_interface',
            'The oracle remains large, but deployable boundary trace features '
            'do not separate alternate wins strongly enough. More selector '
            'micro-tuning on the same observable interface is not justified.',
        )
    if rates['alt_win_rank_only_rate'] > rates['alt_win_with_recall_gain_rate']:
        return (
            'proceed_rank_geometry_audit',
            'The oracle is mostly rank-quality movement rather than simple '
            'top100 relevant promotion. A deployable next step must model '
            'query-local rank geometry, not just Recall@100 boundary crossing.',
        )
    return (
        'proceed_boundary_calibrator',
        'The oracle has enough headroom and enough deployable trace '
        'separability to justify a small boundary calibrator smoke.',
    )


def main() -> int:
    args = parse_args()
    candidate_paths = [Path(path) for path in sorted(glob.glob(args.candidate_glob))]
    query_paths = [Path(path) for path in sorted(glob.glob(args.query_glob))]
    if not candidate_paths:
        raise FileNotFoundError(args.candidate_glob)
    if not query_paths:
        raise FileNotFoundError(args.query_glob)

    query_meta: dict[str, dict[str, Any]] = {}
    for path in query_paths:
        for row in load_jsonl(path):
            query_meta[f'{row["dataset"]}::{row["query_id"]}'] = row

    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in candidate_paths:
        for row in load_jsonl(path):
            candidates[f'{row["dataset"]}::{row["query_id"]}'].append(row)

    traces = [
        query_boundary_trace(
            candidates.get(query_key, []),
            meta,
            top_k=args.top_k,
        )
        for query_key, meta in query_meta.items()
    ]
    heldout_traces = [trace for trace in traces if trace['split'] == 'heldout']
    train_traces = [trace for trace in traces if trace['split'] == 'train']
    heldout_summary = summarize_group(heldout_traces)
    train_summary = summarize_group(train_traces)
    heldout_trace_auc = feature_auc(
        heldout_traces,
        feature_key='trace_features',
    )
    train_trace_auc = feature_auc(
        train_traces,
        feature_key='trace_features',
    )
    heldout_label_trace_auc = feature_auc(
        heldout_traces,
        feature_key='label_trace_features',
    )
    train_label_trace_auc = feature_auc(
        train_traces,
        feature_key='label_trace_features',
    )
    heldout_by_dataset = {
        dataset: summarize_group(dataset_traces)
        for dataset, dataset_traces in grouped_traces(
            heldout_traces,
            key='dataset',
        ).items()
    }
    verdict, interpretation = verdict_and_interpretation(
        heldout_summary,
        heldout_trace_auc,
    )
    payload = {
        'schema': 'm1114_boundary_trace_profile_oracle_v1',
        'base_profile': BASE_PROFILE,
        'alternate_profile': ALT_PROFILE,
        'top_k': args.top_k,
        'candidate_paths': [str(path) for path in candidate_paths],
        'query_paths': [str(path) for path in query_paths],
        'train': train_summary,
        'heldout': heldout_summary,
        'heldout_by_dataset': heldout_by_dataset,
        'train_trace_feature_auc': train_trace_auc,
        'heldout_trace_feature_auc': heldout_trace_auc,
        'train_label_trace_feature_auc': train_label_trace_auc,
        'heldout_label_trace_feature_auc': heldout_label_trace_auc,
        'trace_feature_summary': {
            name: summarize_values([
                trace['trace_features'][name]
                for trace in heldout_traces
            ])
            for name in sorted(heldout_trace_auc)
        },
        'verdict': verdict,
        'interpretation': interpretation,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
