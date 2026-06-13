#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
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
    score_fusion,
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
            'Run a focused B12 BM25+SAE balanced scoring-profile sweep. '
            'The goal is to find fixed runtime-safe profiles before trying '
            'another learned admission/ranking model.'
        ),
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--bm25-weights',
        type=float,
        nargs='+',
        default=[
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            0.60,
        ],
    )
    parser.add_argument(
        '--bm25-candidate-limits',
        type=int,
        nargs='+',
        default=[20, 50, 100],
    )
    parser.add_argument(
        '--fusion-modes',
        nargs='+',
        choices=['residual', 'excess', 'additive'],
        default=['residual'],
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


def profile_name(
    *,
    mode: str,
    weight: float,
    bm25_limit: int,
) -> str:
    return f'{mode}_w{weight:g}_bm25top{bm25_limit}'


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


def evaluate_rankings(
    args: argparse.Namespace,
    profiles: Sequence[tuple[str, str, float, int]],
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
        for source, mode, weight, bm25_limit in profiles:
            ranking = score_fusion(
                row.get('sae') or [],
                row.get('bm25') or [],
                bm25_weight=weight,
                bm25_candidate_limit=bm25_limit,
                mode=mode,
                top_k=args.top_k,
            )
            metrics = ranking_metrics(
                [doc_id for doc_id, _score in ranking],
                relevant,
            )
            append_metric(groups, dataset, source, metrics)
    return summarize(groups), dict(query_counts)


def metric_delta(
    metrics: dict[str, float],
    baseline: dict[str, float],
    key: str,
) -> float:
    return metrics.get(key, 0.0) - baseline.get(key, 0.0)


def score_profile(
    metrics: dict[str, float],
    checkpoint: dict[str, float],
) -> float:
    return (
        1.00 * metric_delta(metrics, checkpoint, 'ndcg@10')
        + 0.85 * metric_delta(metrics, checkpoint, 'map@100')
        + 0.55 * metric_delta(metrics, checkpoint, 'recall@100')
        + 0.45 * metric_delta(metrics, checkpoint, 'mrr@20')
    )


def analyze_profiles(
    summary: dict[str, dict[str, dict[str, float]]],
    profiles: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    macro = summary['all']
    checkpoint = macro['bm25_sae_score_fusion']
    rows = []
    for profile in profiles:
        metrics = macro[profile]
        dataset_deltas = {}
        for dataset, dataset_metrics in summary.items():
            if dataset == 'all':
                continue
            current = dataset_metrics[profile]
            baseline = dataset_metrics['bm25_sae_score_fusion']
            dataset_deltas[dataset] = {
                key: metric_delta(current, baseline, key)
                for key in METRIC_KEYS
            }
        min_dataset_ndcg = min(
            delta['ndcg@10'] for delta in dataset_deltas.values()
        )
        min_dataset_map = min(
            delta['map@100'] for delta in dataset_deltas.values()
        )
        min_dataset_mrr = min(
            delta['mrr@20'] for delta in dataset_deltas.values()
        )
        pass_constraints = (
            metric_delta(metrics, checkpoint, 'ndcg@10') >= 0.0
            and metric_delta(metrics, checkpoint, 'map@100') >= 0.0
            and metric_delta(metrics, checkpoint, 'mrr@20') >= -args.max_mrr_drop
            and metric_delta(
                metrics,
                checkpoint,
                'recall@100',
            ) >= -args.max_recall_drop
            and min_dataset_mrr >= -args.max_dataset_mrr_drop
            and min_dataset_ndcg >= -args.max_dataset_ndcg_drop
            and min_dataset_map >= -args.max_dataset_map_drop
        )
        rows.append({
            'dataset_deltas': dataset_deltas,
            'deltas_vs_checkpoint': {
                key: metric_delta(metrics, checkpoint, key)
                for key in METRIC_KEYS
            },
            'macro': metrics,
            'min_dataset_map_delta': min_dataset_map,
            'min_dataset_mrr_delta': min_dataset_mrr,
            'min_dataset_ndcg_delta': min_dataset_ndcg,
            'pass_constraints': pass_constraints,
            'profile': profile,
            'score': score_profile(metrics, checkpoint),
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
    lines = [
        '# ii42 M160 B12 Balanced Profile Sweep',
        '',
        'This sweep tests fixed runtime-safe BM25+SAE scoring profiles over',
        'the completed B12 rankings. It is deliberately narrow: no encoder',
        'training, no dense runtime features, and no adaptive selector.',
        '',
        f'- Rankings: `{payload["config"]["rankings"]}`',
        f'- Query count: `{payload["query_counts"].get("all", 0)}`',
        f'- Fusion modes: `{", ".join(payload["config"]["fusion_modes"])}`',
        f'- BM25 weights: `{payload["config"]["bm25_weights"]}`',
        f'- BM25 candidate limits: `{payload["config"]["bm25_candidate_limits"]}`',
        '',
        '## Macro Key Rows',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    key_sources = [
        'bm25',
        'dense',
        'bm25_dense_score_fusion',
        'sae',
        'bm25_sae_score_fusion',
    ]
    best_passing = payload['analysis']['best_passing']
    best_score = payload['analysis']['best_score']
    if best_passing:
        key_sources.append(best_passing['profile'])
    if best_score and best_score['profile'] not in key_sources:
        key_sources.append(best_score['profile'])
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
        '## Top Balanced Candidates',
        '',
        '| Profile | Pass | Score | dR@100 | dMRR@20 | dNDCG@10 | dMAP@100 | '
        'Min dataset dMRR | Min dataset dNDCG | Min dataset dMAP |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['analysis']['all_profiles'][:12]:
        delta = row['deltas_vs_checkpoint']
        lines.append(
            f'| `{row["profile"]}` | `{row["pass_constraints"]}` | '
            f'{row["score"]:.5f} | '
            f'{delta["recall@100"]:+.4f} | '
            f'{delta["mrr@20"]:+.4f} | '
            f'{delta["ndcg@10"]:+.4f} | '
            f'{delta["map@100"]:+.4f} | '
            f'{row["min_dataset_mrr_delta"]:+.4f} | '
            f'{row["min_dataset_ndcg_delta"]:+.4f} | '
            f'{row["min_dataset_map_delta"]:+.4f} |',
        )

    if best_passing:
        lines.extend([
            '',
            '## Recommended Balanced Profile',
            '',
            f'`{best_passing["profile"]}` passes the configured balanced',
            'constraints. It is the recommended fixed balanced profile for the',
            'next ii42 gate.',
        ])
    else:
        lines.extend([
            '',
            '## Recommended Balanced Profile',
            '',
            'No profile passed the configured balanced constraints. Keep the',
            'two explicit profiles instead of forcing one default:',
            '',
            '- `ii42_mrr = bm25_sae_score_fusion`',
            '- `ii42_ndcg_map = residual_w0.5_bm25top100`',
        ])

    lines.extend([
        '',
        '## Per-Dataset Deltas For Best Score',
        '',
        '| Dataset | dR@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    if best_score:
        for dataset, delta in sorted(best_score['dataset_deltas'].items()):
            lines.append(
                f'| `{dataset}` | {delta["recall@100"]:+.4f} | '
                f'{delta["mrr@20"]:+.4f} | '
                f'{delta["ndcg@10"]:+.4f} | '
                f'{delta["map@100"]:+.4f} |',
            )
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    profiles = [
        (
            profile_name(mode=mode, weight=weight, bm25_limit=limit),
            mode,
            weight,
            limit,
        )
        for mode in args.fusion_modes
        for weight in args.bm25_weights
        for limit in args.bm25_candidate_limits
    ]
    profile_sources = [source for source, _mode, _weight, _limit in profiles]
    summary, query_counts = evaluate_rankings(args, profiles)
    analysis = analyze_profiles(summary, profile_sources, args)
    payload = {
        'analysis': analysis,
        'config': {
            'bm25_candidate_limits': args.bm25_candidate_limits,
            'bm25_weights': args.bm25_weights,
            'fusion_modes': args.fusion_modes,
        'max_dataset_map_drop': args.max_dataset_map_drop,
        'max_dataset_mrr_drop': args.max_dataset_mrr_drop,
        'max_dataset_ndcg_drop': args.max_dataset_ndcg_drop,
        'max_mrr_drop': args.max_mrr_drop,
            'max_recall_drop': args.max_recall_drop,
            'rankings': str(args.rankings),
            'top_k': args.top_k,
        },
        'query_counts': query_counts,
        'summary': summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'ii42_m160_b12_balanced_profile_sweep.json', payload)
    (args.output_dir / 'ii42_m160_b12_balanced_profile_sweep.md').write_text(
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
