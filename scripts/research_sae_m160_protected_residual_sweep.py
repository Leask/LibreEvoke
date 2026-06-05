#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m150_posthoc_fusion_diagnostic import (  # noqa: E402
    METRIC_KEYS,
    dataset_from_query_id,
    ranking_metrics,
)


BASE_SOURCES = (
    'bm25',
    'dense',
    'bm25_dense_score_fusion',
    'sae',
    'bm25_sae_score_fusion',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Sweep SAE-protected BM25 residual scoring profiles over B12 '
            'rankings. These formulas test whether BM25 can fill semantic '
            'gaps without breaking high-confidence SAE top-rank order.'
        ),
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--bm25-weights',
        type=float,
        nargs='+',
        default=[0.25, 0.35, 0.45, 0.55, 0.65],
    )
    parser.add_argument(
        '--bm25-candidate-limits',
        type=int,
        nargs='+',
        default=[20, 50, 100],
    )
    parser.add_argument(
        '--protect-thresholds',
        type=float,
        nargs='+',
        default=[0.65, 0.75, 0.85, 0.92],
        help='SAE normalized score above which BM25 contribution is gated.',
    )
    parser.add_argument(
        '--protect-floors',
        type=float,
        nargs='+',
        default=[0.0, 0.10, 0.20],
        help='Remaining BM25 multiplier for high-confidence SAE docs.',
    )
    parser.add_argument(
        '--bm25-powers',
        type=float,
        nargs='+',
        default=[0.50, 0.75, 1.00],
        help='Power compression for normalized BM25 scores.',
    )
    parser.add_argument(
        '--intersection-boosts',
        type=float,
        nargs='+',
        default=[0.0, 0.05, 0.10],
        help='Small stable boost for docs seen by both BM25 and SAE.',
    )
    parser.add_argument('--max-mrr-drop', type=float, default=0.010)
    parser.add_argument('--max-recall-drop', type=float, default=0.006)
    parser.add_argument('--max-dataset-mrr-drop', type=float, default=0.050)
    parser.add_argument('--max-dataset-ndcg-drop', type=float, default=0.030)
    parser.add_argument('--max-dataset-map-drop', type=float, default=0.030)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def normalize(
    ranking: Sequence[Sequence[Any]],
) -> dict[str, float]:
    if not ranking:
        return {}
    pairs = [(str(doc_id), float(score)) for doc_id, score in ranking]
    values = [score for _doc_id, score in pairs]
    low = min(values)
    high = max(values)
    if abs(high - low) < 1.0e-8:
        return {doc_id: 1.0 for doc_id, _score in pairs}
    return {
        doc_id: (score - low) / (high - low)
        for doc_id, score in pairs
    }


def protected_residual_score(
    *,
    sae: Sequence[Sequence[Any]],
    bm25: Sequence[Sequence[Any]],
    bm25_weight: float,
    bm25_candidate_limit: int,
    protect_threshold: float,
    protect_floor: float,
    bm25_power: float,
    intersection_boost: float,
    top_k: int,
) -> list[tuple[str, float]]:
    sae_scores = normalize(sae)
    bm25_scores = normalize(bm25[:bm25_candidate_limit])
    candidates = set(sae_scores) | set(bm25_scores)
    scores = {}
    for doc_id in candidates:
        sae_score = sae_scores.get(doc_id, 0.0)
        bm25_score = bm25_scores.get(doc_id, 0.0)
        if bm25_power != 1.0:
            bm25_score = bm25_score ** bm25_power
        if sae_score >= protect_threshold:
            protection = protect_floor
        else:
            distance = max(0.0, protect_threshold - sae_score)
            protection = protect_floor + (1.0 - protect_floor) * (
                distance / max(1.0e-8, protect_threshold)
            )
        residual = bm25_score * max(0.0, 1.0 - sae_score) * protection
        both_boost = (
            intersection_boost
            if doc_id in sae_scores and doc_id in bm25_scores
            else 0.0
        )
        scores[doc_id] = sae_score + bm25_weight * residual + both_boost
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]


def profile_name(
    *,
    bm25_weight: float,
    bm25_limit: int,
    protect_threshold: float,
    protect_floor: float,
    bm25_power: float,
    intersection_boost: float,
) -> str:
    return (
        f'protected_w{bm25_weight:g}_top{bm25_limit}'
        f'_t{protect_threshold:g}_floor{protect_floor:g}'
        f'_p{bm25_power:g}_both{intersection_boost:g}'
    )


def ranking_ids(
    ranking: Sequence[Sequence[Any]],
    *,
    top_k: int,
) -> list[str]:
    return [str(doc_id) for doc_id, _score in ranking[:top_k]]


def append_metric(
    groups: dict[str, dict[str, list[dict[str, float]]]],
    dataset: str,
    source: str,
    metrics: dict[str, float],
) -> None:
    groups['all'][source].append(metrics)
    groups[dataset][source].append(metrics)


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRIC_KEYS}
    return {
        key: sum(row.get(key, 0.0) for row in rows) / len(rows)
        for key in METRIC_KEYS
    }


def summarize(
    groups: dict[str, dict[str, list[dict[str, float]]]],
) -> dict[str, dict[str, dict[str, float]]]:
    return {
        dataset: {
            source: average(rows)
            for source, rows in sources.items()
        }
        for dataset, sources in groups.items()
    }


def evaluate(
    args: argparse.Namespace,
    profiles: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, int]]:
    groups: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    query_counts: dict[str, int] = defaultdict(int)
    for row in read_jsonl(args.rankings):
        dataset = dataset_from_query_id(str(row.get('query_id', '')))
        query_counts['all'] += 1
        query_counts[dataset] += 1
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        if not relevant:
            continue
        for source in BASE_SOURCES:
            metrics = ranking_metrics(
                ranking_ids(row.get(source) or [], top_k=args.top_k),
                relevant,
            )
            append_metric(groups, dataset, source, metrics)
        for profile in profiles:
            ranking = protected_residual_score(
                sae=row.get('sae') or [],
                bm25=row.get('bm25') or [],
                bm25_weight=profile['bm25_weight'],
                bm25_candidate_limit=profile['bm25_candidate_limit'],
                protect_threshold=profile['protect_threshold'],
                protect_floor=profile['protect_floor'],
                bm25_power=profile['bm25_power'],
                intersection_boost=profile['intersection_boost'],
                top_k=args.top_k,
            )
            metrics = ranking_metrics(
                [doc_id for doc_id, _score in ranking],
                relevant,
            )
            append_metric(groups, dataset, profile['name'], metrics)
    return summarize(groups), dict(query_counts)


def delta(
    metrics: dict[str, float],
    baseline: dict[str, float],
    key: str,
) -> float:
    return metrics.get(key, 0.0) - baseline.get(key, 0.0)


def profile_score(
    metrics: dict[str, float],
    baseline: dict[str, float],
) -> float:
    return (
        1.00 * delta(metrics, baseline, 'ndcg@10')
        + 0.90 * delta(metrics, baseline, 'map@100')
        + 0.65 * delta(metrics, baseline, 'recall@100')
        + 0.55 * delta(metrics, baseline, 'mrr@20')
    )


def analyze(
    summary: dict[str, dict[str, dict[str, float]]],
    profiles: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    checkpoint = summary['all']['bm25_sae_score_fusion']
    rows = []
    for profile in profiles:
        name = profile['name']
        metrics = summary['all'][name]
        dataset_deltas = {}
        for dataset, dataset_summary in summary.items():
            if dataset == 'all':
                continue
            current = dataset_summary[name]
            baseline = dataset_summary['bm25_sae_score_fusion']
            dataset_deltas[dataset] = {
                key: delta(current, baseline, key)
                for key in METRIC_KEYS
            }
        min_mrr = min(row['mrr@20'] for row in dataset_deltas.values())
        min_ndcg = min(row['ndcg@10'] for row in dataset_deltas.values())
        min_map = min(row['map@100'] for row in dataset_deltas.values())
        passed = (
            delta(metrics, checkpoint, 'ndcg@10') >= 0.0
            and delta(metrics, checkpoint, 'map@100') >= 0.0
            and delta(metrics, checkpoint, 'mrr@20') >= -args.max_mrr_drop
            and delta(
                metrics,
                checkpoint,
                'recall@100',
            ) >= -args.max_recall_drop
            and min_mrr >= -args.max_dataset_mrr_drop
            and min_ndcg >= -args.max_dataset_ndcg_drop
            and min_map >= -args.max_dataset_map_drop
        )
        rows.append({
            **profile,
            'dataset_deltas': dataset_deltas,
            'deltas_vs_checkpoint': {
                key: delta(metrics, checkpoint, key)
                for key in METRIC_KEYS
            },
            'macro': metrics,
            'min_dataset_map_delta': min_map,
            'min_dataset_mrr_delta': min_mrr,
            'min_dataset_ndcg_delta': min_ndcg,
            'pass_constraints': passed,
            'score': profile_score(metrics, checkpoint),
        })
    rows.sort(key=lambda row: (row['pass_constraints'], row['score']), reverse=True)
    return {
        'all_profiles': rows,
        'best_passing': next(
            (row for row in rows if row['pass_constraints']),
            None,
        ),
        'best_score': rows[0] if rows else None,
    }


def format_float(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def build_report(payload: dict[str, Any]) -> str:
    macro = payload['summary']['all']
    best_passing = payload['analysis']['best_passing']
    best_score = payload['analysis']['best_score']
    key_sources = [
        'bm25',
        'dense',
        'bm25_dense_score_fusion',
        'sae',
        'bm25_sae_score_fusion',
    ]
    if best_passing:
        key_sources.append(best_passing['name'])
    elif best_score:
        key_sources.append(best_score['name'])
    lines = [
        '# ii42 M160 SAE-Protected Residual Sweep',
        '',
        'This sweep tests fixed SAE-protected residual formulas. BM25 is',
        'allowed to fill lower-confidence SAE gaps, while high-confidence SAE',
        'documents are protected from large BM25 perturbations.',
        '',
        f'- Rankings: `{payload["config"]["rankings"]}`',
        f'- Query count: `{payload["query_counts"].get("all", 0)}`',
        '',
        '## Macro Key Rows',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in key_sources:
        metrics = macro[source]
        lines.append(
            f'| `{source}` | {format_float(metrics.get("recall@20"))} | '
            f'{format_float(metrics.get("recall@100"))} | '
            f'{format_float(metrics.get("mrr@20"))} | '
            f'{format_float(metrics.get("ndcg@10"))} | '
            f'{format_float(metrics.get("map@100"))} |',
        )
    lines.extend([
        '',
        '## Top Candidates',
        '',
        '| Profile | Pass | Score | dR@100 | dMRR@20 | dNDCG@10 | dMAP@100 | '
        'Min dMRR | Min dNDCG | Min dMAP |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['analysis']['all_profiles'][:15]:
        deltas = row['deltas_vs_checkpoint']
        lines.append(
            f'| `{row["name"]}` | `{row["pass_constraints"]}` | '
            f'{row["score"]:.5f} | '
            f'{deltas["recall@100"]:+.4f} | '
            f'{deltas["mrr@20"]:+.4f} | '
            f'{deltas["ndcg@10"]:+.4f} | '
            f'{deltas["map@100"]:+.4f} | '
            f'{row["min_dataset_mrr_delta"]:+.4f} | '
            f'{row["min_dataset_ndcg_delta"]:+.4f} | '
            f'{row["min_dataset_map_delta"]:+.4f} |',
        )
    lines.extend([
        '',
        '## Decision',
        '',
    ])
    if best_passing:
        lines.append(
            f'`{best_passing["name"]}` passes the configured constraints.',
        )
    else:
        lines.append(
            'No SAE-protected residual profile passed the configured '
            'constraints.',
        )
    if best_score:
        lines.extend([
            '',
            '## Per-Dataset Deltas For Best Score',
            '',
            '| Dataset | dR@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for dataset, row in sorted(best_score['dataset_deltas'].items()):
            lines.append(
                f'| `{dataset}` | {row["recall@100"]:+.4f} | '
                f'{row["mrr@20"]:+.4f} | '
                f'{row["ndcg@10"]:+.4f} | '
                f'{row["map@100"]:+.4f} |',
            )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    profiles = []
    for weight in args.bm25_weights:
        for limit in args.bm25_candidate_limits:
            for threshold in args.protect_thresholds:
                for floor in args.protect_floors:
                    for power in args.bm25_powers:
                        for both in args.intersection_boosts:
                            name = profile_name(
                                bm25_weight=weight,
                                bm25_limit=limit,
                                protect_threshold=threshold,
                                protect_floor=floor,
                                bm25_power=power,
                                intersection_boost=both,
                            )
                            profiles.append({
                                'bm25_candidate_limit': limit,
                                'bm25_power': power,
                                'bm25_weight': weight,
                                'intersection_boost': both,
                                'name': name,
                                'protect_floor': floor,
                                'protect_threshold': threshold,
                            })
    summary, query_counts = evaluate(args, profiles)
    analysis = analyze(summary, profiles, args)
    payload = {
        'analysis': analysis,
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'profile_count': len(profiles),
        },
        'query_counts': query_counts,
        'summary': summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'ii42_m160_protected_residual_sweep.json', payload)
    (args.output_dir / 'ii42_m160_protected_residual_sweep.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'best_passing': analysis['best_passing'],
        'best_score': analysis['best_score'],
        'output_dir': str(args.output_dir),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
