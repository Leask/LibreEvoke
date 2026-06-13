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
            'Test whether a single fixed BM25+SAE default profile can be '
            'selected robustly without tuning to the target dataset. Each fold '
            'selects one fixed profile on all other datasets and evaluates it '
            'on the held-out dataset.'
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
            0.05,
            0.10,
            0.15,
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
        default=[10, 20, 50, 100],
    )
    parser.add_argument(
        '--fusion-modes',
        nargs='+',
        choices=['residual', 'excess', 'additive'],
        default=['residual', 'excess'],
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


def average_datasets(
    summary: dict[str, dict[str, dict[str, float]]],
    datasets: Sequence[str],
    source: str,
) -> dict[str, float]:
    return average([
        summary[dataset][source]
        for dataset in datasets
        if source in summary.get(dataset, {})
    ])


def metric_delta(
    metrics: dict[str, float],
    baseline: dict[str, float],
    key: str,
) -> float:
    return metrics.get(key, 0.0) - baseline.get(key, 0.0)


def robust_score(
    metrics: dict[str, float],
    baseline: dict[str, float],
) -> float:
    return (
        1.00 * metric_delta(metrics, baseline, 'ndcg@10')
        + 0.90 * metric_delta(metrics, baseline, 'map@100')
        + 0.65 * metric_delta(metrics, baseline, 'recall@100')
        + 0.55 * metric_delta(metrics, baseline, 'mrr@20')
    )


def profile_passes(
    *,
    summary: dict[str, dict[str, dict[str, float]]],
    train_datasets: Sequence[str],
    profile: str,
    args: argparse.Namespace,
) -> tuple[bool, dict[str, float]]:
    baseline = average_datasets(
        summary,
        train_datasets,
        'bm25_sae_score_fusion',
    )
    metrics = average_datasets(summary, train_datasets, profile)
    min_drops = {
        'mrr@20': 0.0,
        'ndcg@10': 0.0,
        'map@100': 0.0,
    }
    for dataset in train_datasets:
        row = summary[dataset][profile]
        current = summary[dataset]['bm25_sae_score_fusion']
        for key in min_drops:
            min_drops[key] = min(
                min_drops[key],
                metric_delta(row, current, key),
            )
    passed = (
        metric_delta(metrics, baseline, 'ndcg@10') >= 0.0
        and metric_delta(metrics, baseline, 'map@100') >= 0.0
        and metric_delta(metrics, baseline, 'mrr@20') >= -args.max_mrr_drop
        and metric_delta(
            metrics,
            baseline,
            'recall@100',
        ) >= -args.max_recall_drop
        and min_drops['mrr@20'] >= -args.max_dataset_mrr_drop
        and min_drops['ndcg@10'] >= -args.max_dataset_ndcg_drop
        and min_drops['map@100'] >= -args.max_dataset_map_drop
    )
    return passed, min_drops


def select_profile_for_fold(
    *,
    summary: dict[str, dict[str, dict[str, float]]],
    train_datasets: Sequence[str],
    profile_sources: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    baseline = average_datasets(
        summary,
        train_datasets,
        'bm25_sae_score_fusion',
    )
    rows = []
    for profile in profile_sources:
        metrics = average_datasets(summary, train_datasets, profile)
        passed, min_drops = profile_passes(
            summary=summary,
            train_datasets=train_datasets,
            profile=profile,
            args=args,
        )
        rows.append({
            'deltas_vs_checkpoint': {
                key: metric_delta(metrics, baseline, key)
                for key in METRIC_KEYS
            },
            'min_train_dataset_drops': min_drops,
            'pass_constraints': passed,
            'profile': profile,
            'score': robust_score(metrics, baseline),
            'train_macro': metrics,
        })
    rows.sort(key=lambda row: (row['pass_constraints'], row['score']), reverse=True)
    selected = rows[0] if rows else None
    passing = [row for row in rows if row['pass_constraints']]
    if passing:
        selected = passing[0]
    return {
        'candidates': rows[:10],
        'selected': selected,
    }


def evaluate_lodo(
    *,
    summary: dict[str, dict[str, dict[str, float]]],
    profile_sources: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    datasets = sorted(summary)
    folds = {}
    selected_metrics = []
    selected_profiles = defaultdict(int)
    for holdout in datasets:
        train = [dataset for dataset in datasets if dataset != holdout]
        selection = select_profile_for_fold(
            summary=summary,
            train_datasets=train,
            profile_sources=profile_sources,
            args=args,
        )
        selected = selection['selected']
        if selected is None:
            continue
        profile = selected['profile']
        selected_profiles[profile] += 1
        holdout_metrics = summary[holdout][profile]
        holdout_checkpoint = summary[holdout]['bm25_sae_score_fusion']
        selected_metrics.append(holdout_metrics)
        folds[holdout] = {
            'holdout_checkpoint': holdout_checkpoint,
            'holdout_delta_vs_checkpoint': {
                key: metric_delta(holdout_metrics, holdout_checkpoint, key)
                for key in METRIC_KEYS
            },
            'holdout_metrics': holdout_metrics,
            'selected_profile': profile,
            'selection_passed_train_constraints': selected['pass_constraints'],
            'top_train_candidates': selection['candidates'],
            'train_datasets': train,
        }
    return {
        'folds': folds,
        'selected_macro': average(selected_metrics),
        'selected_profiles': dict(selected_profiles),
    }


def format_float(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def build_report(payload: dict[str, Any]) -> str:
    macro = payload['macro']
    lodo = payload['lodo']
    lines = [
        '# ii42 M160 Fixed Default LODO Search',
        '',
        'This diagnostic checks whether a fixed ii42 default can be selected',
        'without tuning on the held-out dataset. Each fold selects one profile',
        'using all other datasets, then evaluates the selected profile on the',
        'held-out dataset.',
        '',
        f'- Rankings: `{payload["config"]["rankings"]}`',
        f'- Datasets: `{", ".join(payload["config"]["datasets"])}`',
        '',
        '## LODO Macro',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in (
        'bm25',
        'dense',
        'bm25_dense_score_fusion',
        'sae',
        'bm25_sae_score_fusion',
        'lodo_selected_fixed_default',
    ):
        metrics = (
            lodo['selected_macro']
            if source == 'lodo_selected_fixed_default'
            else macro[source]
        )
        lines.append(
            f'| `{source}` | {format_float(metrics.get("recall@20"))} | '
            f'{format_float(metrics.get("recall@100"))} | '
            f'{format_float(metrics.get("mrr@20"))} | '
            f'{format_float(metrics.get("ndcg@10"))} | '
            f'{format_float(metrics.get("map@100"))} |',
        )

    lines.extend([
        '',
        '## Selected Profiles',
        '',
        '| Profile | Folds |',
        '| --- | ---: |',
    ])
    for profile, count in sorted(lodo['selected_profiles'].items()):
        lines.append(f'| `{profile}` | {count} |')

    lines.extend([
        '',
        '## Held-Out Fold Deltas',
        '',
        '| Holdout | Selected profile | dR@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, fold in sorted(lodo['folds'].items()):
        delta = fold['holdout_delta_vs_checkpoint']
        lines.append(
            f'| `{dataset}` | `{fold["selected_profile"]}` | '
            f'{delta["recall@100"]:+.4f} | '
            f'{delta["mrr@20"]:+.4f} | '
            f'{delta["ndcg@10"]:+.4f} | '
            f'{delta["map@100"]:+.4f} |',
        )

    selected = lodo['selected_macro']
    checkpoint = macro['bm25_sae_score_fusion']
    lines.extend([
        '',
        '## Decision Signal',
        '',
        f'- LODO selected vs checkpoint dR@100: '
        f'`{selected["recall@100"] - checkpoint["recall@100"]:+.4f}`.',
        f'- LODO selected vs checkpoint dMRR@20: '
        f'`{selected["mrr@20"] - checkpoint["mrr@20"]:+.4f}`.',
        f'- LODO selected vs checkpoint dNDCG@10: '
        f'`{selected["ndcg@10"] - checkpoint["ndcg@10"]:+.4f}`.',
        f'- LODO selected vs checkpoint dMAP@100: '
        f'`{selected["map@100"] - checkpoint["map@100"]:+.4f}`.',
        '',
        'A fixed default is viable only if the LODO selected profile improves',
        'the checkpoint on the target metric without held-out collapses.',
    ])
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
    datasets = sorted(summary)
    lodo = evaluate_lodo(
        summary=summary,
        profile_sources=profile_sources,
        args=args,
    )
    macro = {
        source: average_datasets(summary, datasets, source)
        for source in (*BASE_SOURCES, *profile_sources)
    }
    payload = {
        'config': {
            'bm25_candidate_limits': args.bm25_candidate_limits,
            'bm25_weights': args.bm25_weights,
            'datasets': datasets,
            'fusion_modes': args.fusion_modes,
            'max_dataset_map_drop': args.max_dataset_map_drop,
            'max_dataset_mrr_drop': args.max_dataset_mrr_drop,
            'max_dataset_ndcg_drop': args.max_dataset_ndcg_drop,
            'max_mrr_drop': args.max_mrr_drop,
            'max_recall_drop': args.max_recall_drop,
            'query_counts': query_counts,
            'rankings': str(args.rankings),
            'top_k': args.top_k,
        },
        'lodo': lodo,
        'macro': macro,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'ii42_m160_fixed_default_lodo.json', payload)
    (args.output_dir / 'ii42_m160_fixed_default_lodo.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'lodo_macro': lodo['selected_macro'],
        'output_dir': str(args.output_dir),
        'selected_profiles': lodo['selected_profiles'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
