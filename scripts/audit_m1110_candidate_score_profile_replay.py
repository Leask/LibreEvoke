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


METRICS = ('recall_at_100', 'mrr_at_20', 'ndcg_at_10', 'map_at_100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1110 fixed profile replay over exported lexical/atom candidate '
            'score rows.'
        ),
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm_scores(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, float]:
    values = {
        str(row['doc_id']): float(row.get(key) or 0.0)
        for row in rows
    }
    max_value = max((abs(value) for value in values.values()), default=0.0)
    if max_value <= 0.0:
        return {doc_id: 0.0 for doc_id in values}
    return {doc_id: value / max_value for doc_id, value in values.items()}


def profile_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    profile: str,
) -> dict[str, float]:
    lex = norm_scores(rows, 'lexical_score')
    atom = norm_scores(rows, 'atom_score')
    doc_ids = set(lex) | set(atom)
    if profile == 'lexical':
        return {doc_id: lex.get(doc_id, 0.0) for doc_id in doc_ids}
    if profile == 'atom':
        return {doc_id: atom.get(doc_id, 0.0) for doc_id in doc_ids}
    if profile.startswith('additive_atom_'):
        weight = float(profile.rsplit('_', 1)[1])
        return {
            doc_id: lex.get(doc_id, 0.0) + weight * atom.get(doc_id, 0.0)
            for doc_id in doc_ids
        }
    if profile.startswith('lex_residual_atom_'):
        weight = float(profile.rsplit('_', 1)[1])
        return {
            doc_id: (
                lex.get(doc_id, 0.0)
                + weight * atom.get(doc_id, 0.0) * (1.0 - lex.get(doc_id, 0.0))
            )
            for doc_id in doc_ids
        }
    if profile.startswith('atom_residual_lex_'):
        weight = float(profile.rsplit('_', 1)[1])
        return {
            doc_id: (
                atom.get(doc_id, 0.0)
                + weight * lex.get(doc_id, 0.0) * (1.0 - atom.get(doc_id, 0.0))
            )
            for doc_id in doc_ids
        }
    raise ValueError(f'unknown profile: {profile}')


def metric_row(
    ranked: Sequence[str],
    labels: Mapping[str, int],
    *,
    relevant_count: int,
    top_k: int,
) -> dict[str, float]:
    if relevant_count <= 0:
        return {metric: 0.0 for metric in METRICS}
    top100 = ranked[:top_k]
    hits = [int(labels.get(doc_id, 0)) for doc_id in top100]
    recall = sum(hits) / relevant_count

    mrr = 0.0
    for rank, doc_id in enumerate(ranked[:20], start=1):
        if labels.get(doc_id, 0):
            mrr = 1.0 / rank
            break

    dcg = 0.0
    for rank, doc_id in enumerate(ranked[:10], start=1):
        if labels.get(doc_id, 0):
            dcg += 1.0 / math.log2(rank + 1)
    ideal_count = min(relevant_count, 10)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    ndcg = dcg / idcg if idcg > 0.0 else 0.0

    precision_sum = 0.0
    seen_relevant = 0
    for rank, doc_id in enumerate(top100, start=1):
        if labels.get(doc_id, 0):
            seen_relevant += 1
            precision_sum += seen_relevant / rank
    denominator = min(relevant_count, top_k)
    avg_precision = precision_sum / denominator if denominator > 0 else 0.0
    return {
        'recall_at_100': recall,
        'mrr_at_20': mrr,
        'ndcg_at_10': ndcg,
        'map_at_100': avg_precision,
    }


def average_metric(rows: Sequence[Mapping[str, float]], metric: str) -> float:
    if not rows:
        return 0.0
    return float(sum(float(row[metric]) for row in rows) / len(rows))


def aggregate(
    query_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    query_meta: Mapping[str, Mapping[str, Any]],
    *,
    split: str,
) -> dict[str, dict[str, float]]:
    profiles = sorted({
        profile
        for metrics_by_profile in query_metrics.values()
        for profile in metrics_by_profile
    })
    output: dict[str, dict[str, float]] = {}
    for profile in profiles:
        selected = [
            metrics_by_profile[profile]
            for query_key, metrics_by_profile in query_metrics.items()
            if query_meta[query_key]['split'] == split
            and profile in metrics_by_profile
        ]
        output[profile] = {
            metric: average_metric(selected, metric)
            for metric in METRICS
        }
    return output


def delta(
    left: Mapping[str, float],
    right: Mapping[str, float],
) -> dict[str, float]:
    return {
        metric: float(left.get(metric, 0.0)) - float(right.get(metric, 0.0))
        for metric in METRICS
    }


def profile_names() -> list[str]:
    weights = (0.25, 0.5, 0.75, 1.0)
    profiles = ['lexical', 'atom']
    profiles.extend(f'additive_atom_{weight:g}' for weight in weights)
    profiles.extend(f'lex_residual_atom_{weight:g}' for weight in weights)
    profiles.extend(f'atom_residual_lex_{weight:g}' for weight in weights)
    return profiles


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    heldout = payload['heldout']
    lines = [
        '# ii42 M1110 Candidate Score Profile Replay',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## Heldout Profiles',
        '',
        '| Profile | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for profile, metrics in sorted(
        heldout.items(),
        key=lambda item: (
            item[1]['map_at_100'],
            item[1]['ndcg_at_10'],
            item[1]['recall_at_100'],
        ),
        reverse=True,
    ):
        lines.append(
            f'| `{profile}` | '
            f'{metrics["recall_at_100"]:.6f} | '
            f'{metrics["mrr_at_20"]:.6f} | '
            f'{metrics["ndcg_at_10"]:.6f} | '
            f'{metrics["map_at_100"]:.6f} |'
        )
    lines.extend([
        '',
        '## Best Versus Lexical',
        '',
        '| Profile | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for profile, metrics in payload['heldout_delta_vs_lexical'].items():
        lines.append(
            f'| `{profile}` | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} |'
        )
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
            key = f'{row["dataset"]}::{row["query_id"]}'
            query_meta[key] = row

    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in candidate_paths:
        for row in load_jsonl(path):
            key = f'{row["dataset"]}::{row["query_id"]}'
            candidates[key].append(row)

    query_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for query_key, meta in query_meta.items():
        rows = candidates.get(query_key, [])
        labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
        query_metrics[query_key] = {}
        for profile in profile_names():
            scores = profile_scores(rows, profile=profile)
            ranked = [
                doc_id for doc_id, _score in sorted(
                    scores.items(),
                    key=lambda item: (float(item[1]), item[0]),
                    reverse=True,
                )
            ]
            query_metrics[query_key][profile] = metric_row(
                ranked,
                labels,
                relevant_count=int(meta.get('relevant_count', 0)),
                top_k=args.top_k,
            )

    train = aggregate(query_metrics, query_meta, split='train')
    heldout = aggregate(query_metrics, query_meta, split='heldout')
    baseline = heldout['lexical']
    deltas = {
        profile: delta(metrics, baseline)
        for profile, metrics in heldout.items()
        if profile != 'lexical'
    }
    best_profile, best_metrics = max(
        heldout.items(),
        key=lambda item: (
            item[1]['map_at_100'],
            item[1]['ndcg_at_10'],
            item[1]['recall_at_100'],
        ),
    )
    best_delta = delta(best_metrics, baseline)
    verdict = 'pass' if (
        best_profile != 'lexical'
        and best_delta['map_at_100'] > 0.0
        and best_delta['ndcg_at_10'] >= 0.0
        and best_delta['mrr_at_20'] >= -0.002
        and best_delta['recall_at_100'] >= 0.0
    ) else 'fail'
    payload = {
        'schema': 'm1110_candidate_score_profile_replay_v1',
        'candidate_paths': [str(path) for path in candidate_paths],
        'query_paths': [str(path) for path in query_paths],
        'query_count': len(query_meta),
        'profiles': profile_names(),
        'train': train,
        'heldout': heldout,
        'heldout_delta_vs_lexical': deltas,
        'best_heldout_profile': best_profile,
        'best_heldout_delta_vs_lexical': best_delta,
        'verdict': verdict,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
