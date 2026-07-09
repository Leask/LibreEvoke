#!/usr/bin/env python3
"""M789 per-query safety audit for generated deltas.

M788 found Recall@100 movement only in aggregate-unsafe settings.  This audit
checks whether those unsafe settings contain individual clean boundary-positive
queries that a future hard gate could isolate.  If they do not, row-mixed
generated deltas should stop as a family.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from audit_m788_generated_delta_frontier import (  # noqa: E402
    build_surfaces,
    parse_floats,
    parse_ints,
    train_scores,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import load_tasks  # noqa: E402
from train_m787_interaction_supervised_delta_surface import (  # noqa: E402
    feature_names,
    generated_selected,
    group_rows_with_scores,
)


METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--surface',
        action='append',
        required=True,
        help='name,scale_rows,query_rows',
    )
    parser.add_argument('--frontier-json', required=True, type=Path)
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
    parser.add_argument('--max-frontier-configs', type=int, default=6)
    parser.add_argument('--title', default='M789 Generated Delta Query Safety')
    return parser.parse_args()


def config_key(row: dict[str, Any]) -> tuple[str, float, int, float]:
    return (
        str(row['model']),
        round(float(row['threshold']), 12),
        int(row['top_n']),
        round(float(row['delta_scale']), 12),
    )


def selected_configs(payload: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    configs: dict[tuple[str, float, int, float], dict[str, Any]] = {}
    for result in payload['results']:
        model = str(result['model'])
        rows = list(result['frontier_rows'])
        priority = []
        for key in ('best_recall_any', 'best_clean_map'):
            row = result.get(key)
            if row is not None:
                priority.append(row)
        priority.extend(sorted(
            rows,
            key=lambda row: (
                float(row['delta_recall_at_100']),
                float(row['mean_utility']),
            ),
            reverse=True,
        )[:limit])
        for row in priority:
            item = {
                'delta_scale': float(row['delta_scale']),
                'model': model,
                'threshold': float(row['threshold']),
                'top_n': int(row['top_n']),
            }
            configs.setdefault(config_key(item), item)
    return list(configs.values())


def metric_delta(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, float]:
    return {
        metric: float(candidate.get(metric, 0.0)) - float(baseline.get(metric, 0.0))
        for metric in METRICS
    }


def query_utility(delta: dict[str, float]) -> float:
    return (
        delta['map_at_100']
        + delta['ndcg_at_10']
        + 0.2 * delta['mrr_at_20']
        + 0.5 * delta['candidate_upper_bound']
    )


def is_query_clean(delta: dict[str, float]) -> bool:
    return all(value >= -1.0e-12 for value in delta.values())


def evaluate_config(
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    scores_by_surface: dict[str, Any],
    surfaces: list[dict[str, Any]],
    tasks_by_name: dict[str, Any],
) -> dict[str, Any]:
    surface_summaries = {}
    total = {
        'boundary_positive': 0,
        'clean_boundary_positive': 0,
        'clean_positive_utility': 0,
        'selected_queries': 0,
        'utility_positive': 0,
    }
    clean_examples = []
    for surface in surfaces:
        grouped = group_rows_with_scores(
            surface['cross_zero_rows'][args.eval_split],
            scores_by_surface[surface['name']],
            float(config['threshold']),
        )
        selected = generated_selected(
            args=args,
            delta_scale=float(config['delta_scale']),
            grouped=grouped,
            split=args.eval_split,
            tasks_by_name=tasks_by_name,
            top_n=int(config['top_n']),
        )
        summary = {
            'boundary_positive': 0,
            'clean_boundary_positive': 0,
            'clean_positive_utility': 0,
            'selected_queries': len(selected),
            'utility_positive': 0,
        }
        for (task, query_id), candidate in selected.items():
            baseline = surface['query_rows'][
                (task, query_id, args.eval_split, 'm549_frozen')
            ]
            delta = metric_delta(baseline, candidate)
            utility = query_utility(delta)
            clean = is_query_clean(delta)
            boundary_positive = delta['recall_at_100'] > 1.0e-12
            utility_positive = utility > 1.0e-12
            summary['boundary_positive'] += int(boundary_positive)
            summary['clean_boundary_positive'] += int(clean and boundary_positive)
            summary['clean_positive_utility'] += int(clean and utility_positive)
            summary['utility_positive'] += int(utility_positive)
            if clean and (boundary_positive or utility_positive):
                clean_examples.append({
                    'delta': delta,
                    'query_id': query_id,
                    'surface': surface['name'],
                    'task': task,
                    'utility': utility,
                })
        for key, value in summary.items():
            total[key] += int(value)
        surface_summaries[surface['name']] = summary
    return {
        **config,
        'clean_examples': sorted(
            clean_examples,
            key=lambda row: (
                row['delta']['recall_at_100'],
                row['utility'],
            ),
            reverse=True,
        )[:10],
        'surface_summaries': surface_summaries,
        'total': total,
    }


def make_decision(rows: list[dict[str, Any]]) -> str:
    clean_boundary = sum(
        int(row['total']['clean_boundary_positive'])
        for row in rows
    )
    boundary = sum(int(row['total']['boundary_positive']) for row in rows)
    clean_utility = sum(
        int(row['total']['clean_positive_utility'])
        for row in rows
    )
    if clean_boundary > 0:
        return (
            'M789 found clean per-query boundary positives hidden inside the '
            'unsafe aggregate frontier. Next step: train a query-level hard '
            'gate before any generated-delta scaling.'
        )
    if boundary > 0:
        return (
            'M789 found boundary positives, but none are query-clean. Stop '
            'row-mixed generated deltas for boundary recovery; switch to a '
            'model-level compiler objective with dense constraints.'
        )
    if clean_utility > 0:
        return (
            'M789 found clean per-query utility positives but no boundary '
            'movement. Keep this only as a ranking-side witness, not a '
            'first-stage compiler breakthrough.'
        )
    return (
        'M789 found no useful clean per-query signal in this family. Stop '
        'row-mixed generated deltas.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'This audit decomposes M788 frontier configs into per-query deltas.',
        'The key question is whether aggregate-unsafe boundary movement hides',
        'individual clean query-level positives that a hard gate could learn.',
        '',
        '## Config Summary',
        '',
        '| Model | TopN | Scale | Selected | Utility+ | Clean Utility+ | '
        'Boundary+ | Clean Boundary+ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['configs']:
        total = row['total']
        lines.append(
            '| {model} | {top_n} | {scale:.2f} | {selected} | {upos} | '
            '{clean_upos} | {bpos} | {clean_bpos} |'.format(
                model=row['model'],
                top_n=int(row['top_n']),
                scale=float(row['delta_scale']),
                selected=total['selected_queries'],
                upos=total['utility_positive'],
                clean_upos=total['clean_positive_utility'],
                bpos=total['boundary_positive'],
                clean_bpos=total['clean_boundary_positive'],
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
    frontier = json.loads(args.frontier_json.read_text())
    configs = selected_configs(frontier, args.max_frontier_configs)
    surfaces = build_surfaces(args)
    tasks_by_name = {task.task: task for task in load_tasks(args)}
    names = feature_names()
    scores = {
        model_name: train_scores(
            args=args,
            model_name=model_name,
            names=names,
            surfaces=surfaces,
        )['eval_scores']
        for model_name in sorted({config['model'] for config in configs})
    }
    rows = [
        evaluate_config(
            args=args,
            config=config,
            scores_by_surface=scores[str(config['model'])],
            surfaces=surfaces,
            tasks_by_name=tasks_by_name,
        )
        for config in configs
    ]
    payload = {
        'configs': rows,
        'decision': make_decision(rows),
        'schema': 'm789_generated_delta_query_safety_v1',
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
