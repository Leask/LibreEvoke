#!/usr/bin/env python3
"""M788 generated-delta frontier audit.

M787 showed that interaction-supervised row mixing does not produce a clean
test surface.  This audit is deliberately diagnostic: it sweeps threshold,
bundle count, and delta scale to see whether the generated-delta family can
move Recall@100 at all before it breaks dense-equivalence gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m779_stable_bundle_oracle import (  # noqa: E402
    build_bundles,
    build_singles,
    parse_surface,
)
from audit_m784_interaction_witness_observability import (  # noqa: E402
    build_surface_rows,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402
from train_m787_interaction_supervised_delta_surface import (  # noqa: E402
    cross_zero_rows,
    evaluate_generated,
    feature_names,
    labels,
    matrix,
    models,
    predict_positive,
)
from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from train_m636_retrieval_constrained_compiler import load_tasks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    parser.add_argument('--seed', type=int, default=7881)
    parser.add_argument('--top-singles', type=int, default=10)
    parser.add_argument('--max-bundles', type=int, default=32)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--top-n-grid', default='2,4,8,16')
    parser.add_argument('--delta-scale-grid', default='0.25,0.5,1.0,2.0')
    parser.add_argument(
        '--threshold-quantiles',
        default='0.80,0.90,0.95,0.975,0.99,0.9975',
    )
    parser.add_argument('--title', default='M788 Generated Delta Frontier')
    return parser.parse_args()


def parse_ints(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(',') if value.strip()]


def parse_floats(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(',') if value.strip()]


def train_scores(
    *,
    args: argparse.Namespace,
    model_name: str,
    names: list[str],
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    train_rows = [
        row
        for surface in surfaces
        for row in surface['cross_zero_rows'][args.train_split]
    ]
    y_train = labels(train_rows)
    if len(set(y_train.tolist())) < 2:
        raise ValueError('M788 needs both positive and negative train labels')
    model = models(args.seed)[model_name]
    model.fit(matrix(train_rows, names), y_train)
    train_score_values = predict_positive(model, matrix(train_rows, names))
    eval_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['cross_zero_rows'][args.eval_split], names),
        )
        for surface in surfaces
    }
    return {
        'eval_scores': eval_scores,
        'model': model_name,
        'thresholds': [
            float(np.quantile(train_score_values, quantile))
            for quantile in parse_floats(args.threshold_quantiles)
        ],
    }


def summarize_row(row: dict[str, Any]) -> dict[str, Any]:
    delta = row['mean_delta']
    negative = {
        name: result['negative_tasks']
        for name, result in row['surface_results'].items()
        if result['negative_tasks']
    }
    return {
        'all_gate': bool(row['all_gate']),
        'all_no_negative_tasks': bool(row['all_no_negative_tasks']),
        'delta_scale': float(row['delta_scale']),
        'mean_applied': float(row['mean_applied']),
        'mean_utility': float(row['mean_utility']),
        'negative_surfaces': negative,
        'threshold': float(row['threshold']),
        'top_n': int(row['top_n']),
        **{f'delta_{key}': float(value) for key, value in delta.items()},
    }


def best_by(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    if not rows:
        return None
    return summarize_row(max(rows, key=lambda row: float(row[key])))


def build_surfaces(args: argparse.Namespace) -> list[dict[str, Any]]:
    first_surface = parse_surface(args.surface[0])
    singles = build_singles(iter_jsonl(first_surface['scale_rows']), args.top_singles)
    bundles = build_bundles(
        singles,
        max_bundles=args.max_bundles,
        max_total_scale=args.max_total_scale,
    )
    surfaces = [
        build_surface_rows(
            args=args,
            bundles=bundles,
            surface=parse_surface(raw),
        )
        for raw in args.surface
    ]
    for surface in surfaces:
        surface['cross_zero_rows'] = {
            args.train_split: cross_zero_rows(surface['rows'][args.train_split]),
            args.eval_split: cross_zero_rows(surface['rows'][args.eval_split]),
        }
    return surfaces


def model_frontier(
    *,
    args: argparse.Namespace,
    model_name: str,
    names: list[str],
    surfaces: list[dict[str, Any]],
    tasks_by_name: dict[str, Any],
) -> dict[str, Any]:
    scored = train_scores(
        args=args,
        model_name=model_name,
        names=names,
        surfaces=surfaces,
    )
    rows = []
    for threshold in scored['thresholds']:
        for top_n in parse_ints(args.top_n_grid):
            for delta_scale in parse_floats(args.delta_scale_grid):
                result = evaluate_generated(
                    args=args,
                    delta_scale=delta_scale,
                    scores_by_surface=scored['eval_scores'],
                    split=args.eval_split,
                    surfaces=surfaces,
                    tasks_by_name=tasks_by_name,
                    threshold=threshold,
                    top_n=top_n,
                )
                result['model'] = model_name
                rows.append(result)
    clean = [
        row for row in rows
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    recall_positive = [
        row for row in rows
        if float(row['mean_delta']['recall_at_100']) > 0.0
    ]
    clean_recall_positive = [
        row for row in clean
        if float(row['mean_delta']['recall_at_100']) > 0.0
    ]
    return {
        'best_clean_map': best_by(clean, 'mean_utility'),
        'best_clean_recall': best_by(
            clean_recall_positive,
            'mean_utility',
        ),
        'best_recall_any': best_by(recall_positive, 'mean_utility'),
        'frontier_rows': [summarize_row(row) for row in rows],
        'model': model_name,
        'num_clean': len(clean),
        'num_clean_recall_positive': len(clean_recall_positive),
        'num_recall_positive': len(recall_positive),
        'num_rows': len(rows),
    }


def make_decision(results: list[dict[str, Any]]) -> str:
    clean_recall = [
        result for result in results
        if result['num_clean_recall_positive'] > 0
    ]
    if clean_recall:
        return (
            'M788 found clean Recall@100 movement in the generated-delta '
            'frontier. Promote this family to a constrained trainable '
            'generator with heldout native replay.'
        )
    recall_any = [
        result for result in results
        if result['num_recall_positive'] > 0
    ]
    if recall_any:
        return (
            'M788 found boundary movement only in unsafe settings. The '
            'signal is not dead, but row-mixed deltas need hard constrained '
            'generation rather than threshold policy tuning.'
        )
    return (
        'M788 found no Recall@100 boundary movement in this row-mixed '
        'generated-delta family. Stop local row-mixing and move to a '
        'model-level posting compiler objective.'
    )


def fmt(value: float | None) -> str:
    if value is None:
        return 'n/a'
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'This diagnostic sweeps threshold, topN, and delta scale for the',
        'M787 interaction-supervised generated-delta family. It is not a',
        'promotion run; it checks whether the family can cross Recall@100',
        'boundaries before breaking dense-equivalence gates.',
        '',
        '## Summary',
        '',
        '| Model | Rows | Clean | Recall+ | Clean Recall+ | Best Clean '
        'Utility | Best Clean dMAP | Best Clean dRecall | Best Any dRecall |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for result in payload['results']:
        clean = result['best_clean_map'] or {}
        best_any = result['best_recall_any'] or {}
        lines.append(
            '| {model} | {rows} | {clean_count} | {recall_count} | '
            '{clean_recall_count} | {utility} | {dmap} | {drecall} | '
            '{any_recall} |'.format(
                model=result['model'],
                rows=result['num_rows'],
                clean_count=result['num_clean'],
                recall_count=result['num_recall_positive'],
                clean_recall_count=result['num_clean_recall_positive'],
                utility=fmt(clean.get('mean_utility')),
                dmap=fmt(clean.get('delta_map_at_100')),
                drecall=fmt(clean.get('delta_recall_at_100')),
                any_recall=fmt(best_any.get('delta_recall_at_100')),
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
    surfaces = build_surfaces(args)
    tasks_by_name = {task.task: task for task in load_tasks(args)}
    names = feature_names()
    results = [
        model_frontier(
            args=args,
            model_name=model_name,
            names=names,
            surfaces=surfaces,
            tasks_by_name=tasks_by_name,
        )
        for model_name in ('logistic', 'hgb')
    ]
    payload = {
        'config': {
            'delta_scale_grid': parse_floats(args.delta_scale_grid),
            'max_bundles': args.max_bundles,
            'max_total_scale': args.max_total_scale,
            'threshold_quantiles': parse_floats(args.threshold_quantiles),
            'top_n_grid': parse_ints(args.top_n_grid),
            'top_singles': args.top_singles,
        },
        'decision': make_decision(results),
        'results': results,
        'schema': 'm788_generated_delta_frontier_v1',
    }
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
