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
    norm_scores,
    profile_scores,
)


BASE_PROFILE = 'additive_atom_0.5'
ALT_PROFILE = 'lex_residual_atom_0.75'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1111 profile-choice oracle and separability audit.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def average(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(float(value) for value in values) / len(values))


def aggregate(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    return {
        metric: average([row[metric] for row in rows])
        for metric in METRICS
    }


def delta(
    left: Mapping[str, float],
    right: Mapping[str, float],
) -> dict[str, float]:
    return {
        metric: float(left.get(metric, 0.0)) - float(right.get(metric, 0.0))
        for metric in METRICS
    }


def auc(values: Sequence[tuple[float, int]]) -> float:
    positives = [value for value, label in values if label == 1]
    negatives = [value for value, label in values if label == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    total = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
            total += 1.0
    raw_auc = wins / total if total else 0.5
    return max(raw_auc, 1.0 - raw_auc)


def top_docs(scores: Mapping[str, float], limit: int) -> set[str]:
    return {
        doc_id for doc_id, _score in sorted(
            scores.items(),
            key=lambda item: (float(item[1]), item[0]),
            reverse=True,
        )[:limit]
    }


def score_std(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    mean = average(values)
    variance = average([(value - mean) ** 2 for value in values])
    return math.sqrt(variance)


def query_features(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    lex = norm_scores(rows, 'lexical_score')
    atom = norm_scores(rows, 'atom_score')
    lex_values = list(lex.values())
    atom_values = list(atom.values())
    lex_top = top_docs(lex, 100)
    atom_top = top_docs(atom, 100)
    union = max(1, len(lex_top | atom_top))
    return {
        'candidate_count': float(len(rows)),
        'lex_nonzero': float(sum(1 for value in lex_values if value > 0.0)),
        'atom_nonzero': float(sum(1 for value in atom_values if value > 0.0)),
        'lex_atom_top100_jaccard': len(lex_top & atom_top) / union,
        'lex_std': score_std(lex_values),
        'atom_std': score_std(atom_values),
        'atom_minus_lex_std': score_std(atom_values) - score_std(lex_values),
    }


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1111 Profile Choice Oracle',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## Heldout Metrics',
        '',
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name in ('base', 'alternate', 'oracle'):
        metrics = payload['heldout'][name]
        lines.append(
            f'| `{name}` | '
            f'{metrics["recall_at_100"]:.6f} | '
            f'{metrics["mrr_at_20"]:.6f} | '
            f'{metrics["ndcg_at_10"]:.6f} | '
            f'{metrics["map_at_100"]:.6f} |'
        )
    lines.extend([
        '',
        '## Oracle Delta Versus Base',
        '',
        '| dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| ---: | ---: | ---: | ---: |',
    ])
    oracle_delta = payload['oracle_delta_vs_base']
    lines.append(
        f'| {oracle_delta["recall_at_100"]:+.6f} | '
        f'{oracle_delta["mrr_at_20"]:+.6f} | '
        f'{oracle_delta["ndcg_at_10"]:+.6f} | '
        f'{oracle_delta["map_at_100"]:+.6f} |'
    )
    lines.extend([
        '',
        '## Feature Separability',
        '',
        '| Feature | AUC |',
        '| --- | ---: |',
    ])
    for feature, value in sorted(
        payload['feature_auc'].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        lines.append(f'| `{feature}` | {value:.6f} |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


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

    base_metrics: list[dict[str, float]] = []
    alt_metrics: list[dict[str, float]] = []
    oracle_metrics: list[dict[str, float]] = []
    feature_labels: dict[str, list[tuple[float, int]]] = defaultdict(list)
    alt_wins = 0
    heldout_queries = 0

    for query_key, meta in query_meta.items():
        if meta.get('split') != 'heldout':
            continue
        rows = candidates.get(query_key, [])
        labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
        relevant_count = int(meta.get('relevant_count', 0))
        metrics_by_profile: dict[str, dict[str, float]] = {}
        for profile in (BASE_PROFILE, ALT_PROFILE):
            scores = profile_scores(rows, profile=profile)
            ranked = [
                doc_id for doc_id, _score in sorted(
                    scores.items(),
                    key=lambda item: (float(item[1]), item[0]),
                    reverse=True,
                )
            ]
            metrics_by_profile[profile] = metric_row(
                ranked,
                labels,
                relevant_count=relevant_count,
                top_k=args.top_k,
            )
        base = metrics_by_profile[BASE_PROFILE]
        alt = metrics_by_profile[ALT_PROFILE]
        base_metrics.append(base)
        alt_metrics.append(alt)
        choose_alt = (
            alt['map_at_100'],
            alt['ndcg_at_10'],
            alt['mrr_at_20'],
            alt['recall_at_100'],
        ) > (
            base['map_at_100'],
            base['ndcg_at_10'],
            base['mrr_at_20'],
            base['recall_at_100'],
        )
        oracle_metrics.append(alt if choose_alt else base)
        label = 1 if choose_alt else 0
        alt_wins += label
        heldout_queries += 1
        for feature, value in query_features(rows).items():
            feature_labels[feature].append((float(value), label))

    heldout = {
        'base': aggregate(base_metrics),
        'alternate': aggregate(alt_metrics),
        'oracle': aggregate(oracle_metrics),
    }
    feature_auc = {
        feature: auc(values)
        for feature, values in feature_labels.items()
    }
    oracle_delta = delta(heldout['oracle'], heldout['base'])
    best_auc = max(feature_auc.values(), default=0.5)
    verdict = 'proceed_selector_smoke' if (
        oracle_delta['map_at_100'] >= 0.003
        and best_auc >= 0.60
    ) else 'stop_selector_low_signal'
    payload = {
        'schema': 'm1111_profile_choice_oracle_v1',
        'base_profile': BASE_PROFILE,
        'alternate_profile': ALT_PROFILE,
        'heldout_queries': heldout_queries,
        'alternate_wins': alt_wins,
        'alternate_win_rate': alt_wins / max(1, heldout_queries),
        'heldout': heldout,
        'oracle_delta_vs_base': oracle_delta,
        'feature_auc': feature_auc,
        'verdict': verdict,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
