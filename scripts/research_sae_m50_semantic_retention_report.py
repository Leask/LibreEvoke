#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SWEEP_JSON = (
    REPO_ROOT
    / 'results/sae/m50/semantic-retention-target-sweep'
    / 'm45_checkpoint_export_sweep.json'
)
DEFAULT_BM25_JSON = (
    REPO_ROOT
    / 'results/sae/m29/prefix-diagnostic/m29_prefix_diagnostic.json'
)
DEFAULT_CURRENT_JSON = (
    REPO_ROOT
    / 'results/sae/m46/profile-selector-sweep-full15-macro'
    / 'm46_profile_selector_sweep.json'
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / 'results/sae/m50/semantic-retention-target-report'
)
TARGET_DATASETS = ['trec-covid', 'msmarco']
METRICS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
RANKING_METRICS = ['ndcg@10', 'map@100']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Summarize the M50 hard-dataset semantic-retention sweep against '
            'BM25 and the current M46/M49 selector.'
        ),
    )
    parser.add_argument('--sweep-json', type=Path, default=DEFAULT_SWEEP_JSON)
    parser.add_argument('--bm25-json', type=Path, default=DEFAULT_BM25_JSON)
    parser.add_argument('--current-json', type=Path, default=DEFAULT_CURRENT_JSON)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-n', type=int, default=20)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def metric_delta(row: dict[str, float], base: dict[str, float]) -> dict[str, float]:
    return {metric: row[metric] - base[metric] for metric in METRICS}


def row_profile(row: dict[str, Any]) -> dict[str, Any]:
    return {
        'pool_active_dims': row['pool_active_dims'],
        'export_active_dims': row['export_active_dims'],
        'fanout_power': row['fanout_power'],
        'threshold': row['threshold'],
        'low_weight': row['low_weight'],
        'high_weight': row['high_weight'],
    }


def target_score(
    row: dict[str, Any],
    *,
    bm25: dict[str, dict[str, float]],
    current: dict[str, dict[str, float]],
) -> float:
    score = 0.0
    for dataset in TARGET_DATASETS:
        metrics = row['hard_datasets'][dataset]
        for metric in RANKING_METRICS:
            score += metrics[metric] - current[dataset][metric]
            score += 0.5 * (metrics[metric] - bm25[dataset][metric])
    physical = row['physical_means']
    # Keep this as a diagnostic, not a product selector. The penalty only
    # breaks ties where quality is close.
    score -= 0.002 * (physical['sae_postings'] / 1500.0)
    return score


def strict_repairs(
    row: dict[str, Any],
    *,
    bm25: dict[str, dict[str, float]],
    current: dict[str, dict[str, float]],
) -> dict[str, bool]:
    current_ok = True
    bm25_ok = True
    for dataset in TARGET_DATASETS:
        metrics = row['hard_datasets'][dataset]
        for metric in RANKING_METRICS:
            current_ok = current_ok and metrics[metric] >= current[dataset][metric]
            bm25_ok = bm25_ok and metrics[metric] >= bm25[dataset][metric]
    return {
        'beats_current_ndcg_map_both': current_ok,
        'beats_bm25_ndcg_map_both': bm25_ok,
    }


def summarize_row(
    row: dict[str, Any],
    *,
    bm25: dict[str, dict[str, float]],
    current: dict[str, dict[str, float]],
) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    for dataset in TARGET_DATASETS:
        metrics = row['hard_datasets'][dataset]
        datasets[dataset] = {
            'metrics': metrics,
            'delta_vs_bm25': metric_delta(metrics, bm25[dataset]),
            'delta_vs_current': metric_delta(metrics, current[dataset]),
        }
    return {
        'profile': row_profile(row),
        'target_score': target_score(row, bm25=bm25, current=current),
        'mean': row['mean'],
        'physical_means': row['physical_means'],
        'datasets': datasets,
        **strict_repairs(row, bm25=bm25, current=current),
    }


def select_rows(
    rows: list[dict[str, Any]],
    *,
    bm25: dict[str, dict[str, float]],
    current: dict[str, dict[str, float]],
    top_n: int,
) -> dict[str, Any]:
    summarized = [
        summarize_row(row, bm25=bm25, current=current)
        for row in rows
        if all(dataset in row.get('hard_datasets', {}) for dataset in TARGET_DATASETS)
    ]
    by_target = sorted(
        summarized,
        key=lambda row: row['target_score'],
        reverse=True,
    )
    current_repairs = [
        row
        for row in by_target
        if row['beats_current_ndcg_map_both']
    ]
    bm25_repairs = [
        row
        for row in by_target
        if row['beats_bm25_ndcg_map_both']
    ]
    return {
        'top_target_score': by_target[:top_n],
        'beats_current_ndcg_map_both': current_repairs[:top_n],
        'beats_bm25_ndcg_map_both': bm25_repairs[:top_n],
        'counts': {
            'total_rows': len(summarized),
            'beats_current_ndcg_map_both': len(current_repairs),
            'beats_bm25_ndcg_map_both': len(bm25_repairs),
        },
    }


def render_metric_row(metrics: dict[str, float]) -> str:
    return ' | '.join(f'{metrics[metric]:.6f}' for metric in METRICS)


def render_delta_row(metrics: dict[str, float]) -> str:
    return ' | '.join(f'{metrics[metric]:+.6f}' for metric in METRICS)


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    bm25 = payload['baselines']['bm25']
    current = payload['baselines']['current_m46_selector']
    lines = [
        '# SAE M50 Semantic Retention Target Report',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `sweep_json`: `{payload['sweep_json']}`",
        '',
        '## Baseline Deltas',
        '',
        '| Dataset | Path | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset in TARGET_DATASETS:
        lines.append(
            f'| `{dataset}` | BM25 | {render_metric_row(bm25[dataset])} |'
        )
        lines.append(
            f'| `{dataset}` | current M46/M49 | '
            f'{render_metric_row(current[dataset])} |'
        )
        lines.append(
            f'| `{dataset}` | current delta | '
            f'{render_delta_row(metric_delta(current[dataset], bm25[dataset]))} |'
        )
    counts = payload['selection']['counts']
    lines.extend(
        [
            '',
            '## Sweep Outcome',
            '',
            f"- total rows evaluated: `{counts['total_rows']}`",
            (
                '- rows that improve both datasets versus current on NDCG/MAP: '
                f"`{counts['beats_current_ndcg_map_both']}`"
            ),
            (
                '- rows that beat BM25 on both datasets for NDCG/MAP: '
                f"`{counts['beats_bm25_ndcg_map_both']}`"
            ),
            '',
            '## Top Target Rows',
            '',
            '| Rank | Pool | Export | Fanout | Threshold | Low | High | TREC NDCG delta | TREC MAP delta | MSMARCO NDCG delta | MSMARCO MAP delta | SAE postings |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for index, row in enumerate(payload['selection']['top_target_score'][:10], start=1):
        profile = row['profile']
        trec = row['datasets']['trec-covid']['delta_vs_current']
        msmarco = row['datasets']['msmarco']['delta_vs_current']
        physical = row['physical_means']
        lines.append(
            f'| {index} | {profile["pool_active_dims"]} | '
            f'{profile["export_active_dims"]} | {profile["fanout_power"]:.2f} | '
            f'{profile["threshold"]:.2f} | {profile["low_weight"]:.2f} | '
            f'{profile["high_weight"]:.2f} | {trec["ndcg@10"]:+.6f} | '
            f'{trec["map@100"]:+.6f} | {msmarco["ndcg@10"]:+.6f} | '
            f'{msmarco["map@100"]:+.6f} | '
            f'{physical["sae_postings"]:.3f} |'
        )
    lines.extend(
        [
            '',
            '## Decision',
            '',
        ]
    )
    if counts['beats_bm25_ndcg_map_both'] > 0:
        lines.append(
            'At least one semantic-retention profile beats BM25 on both target '
            'datasets for NDCG/MAP. The next step should build a runtime-safe '
            'selector for this larger profile and rerun full15 holdout.'
        )
    elif counts['beats_current_ndcg_map_both'] > 0:
        lines.append(
            'Larger semantic retention improves the current profile on both '
            'target datasets, but does not fully beat BM25. The next step '
            'should combine retention with BM25-preserving score calibration.'
        )
    else:
        lines.append(
            'Pure semantic-retention expansion does not repair both target '
            'datasets. The next step should move to hard-query ranking training '
            'instead of only increasing export atoms.'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    sweep = read_json(args.sweep_json)
    bm25_payload = read_json(args.bm25_json)
    current_payload = read_json(args.current_json)
    bm25 = {
        dataset: bm25_payload['results'][dataset]['metrics']['bm25']
        for dataset in TARGET_DATASETS
    }
    current = {
        dataset: current_payload['top_quality_cost'][0]['hard_datasets'][dataset]
        for dataset in TARGET_DATASETS
    }
    selection = select_rows(
        sweep['all_results'],
        bm25=bm25,
        current=current,
        top_n=args.top_n,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'sweep_json': str(args.sweep_json),
        'baselines': {
            'bm25': bm25,
            'current_m46_selector': current,
        },
        'selection': selection,
    }
    write_json(args.output_dir / 'm50_semantic_retention_report.json', payload)
    render_markdown(
        payload,
        args.output_dir / 'm50_semantic_retention_report.md',
    )
    print(f'wrote M50 semantic-retention report -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
