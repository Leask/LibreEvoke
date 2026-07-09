#!/usr/bin/env python3
"""M794 query-local context-bundle proposal generator.

M793 concluded that the next useful change is proposal generation, not another
selector over the fixed M779 bundle pool.  M794 therefore generates candidate
bundles per query from qrels-free native-context single-coordinate attempts,
then applies the same strict multi-surface gate used by M779-M785.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
    evaluate_selected,
)
from audit_m779_stable_bundle_oracle import bundle_record  # noqa: E402
from audit_m779_stable_bundle_oracle import score_bundle  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    load_tasks,
    top_indices,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import SCORE_NAMES  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402
from train_m758_deterministic_context_policy import score_row  # noqa: E402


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
    parser.add_argument('--seed', type=int, default=7941)
    parser.add_argument('--local-single-count', type=int, default=5)
    parser.add_argument('--max-bundles-per-query', type=int, default=8)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--min-overlap-100', type=float, default=1.0)
    parser.add_argument('--min-overlap-128', type=float, default=0.99)
    parser.add_argument('--min-overlap-256', type=float, default=0.99)
    parser.add_argument('--min-margin-delta-100', type=float, default=-0.001)
    parser.add_argument('--score-name', action='append', choices=SCORE_NAMES)
    parser.add_argument(
        '--min-meaningful-utility',
        type=float,
        default=5.0e-5,
    )
    parser.add_argument(
        '--title',
        default='M794 Context-Bundle Proposal Generator',
    )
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


def value(row: dict[str, Any], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def passes_single_filter(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        value(row, 'ctx_overlap_at_100') >= args.min_overlap_100
        and value(row, 'ctx_overlap_at_128') >= args.min_overlap_128
        and value(row, 'ctx_overlap_at_256') >= args.min_overlap_256
        and value(row, 'ctx_margin_delta_at_100') >= args.min_margin_delta_100
    )


def query_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row['split']), str(row['task']), str(row['query_id'])


def bundle_from_rows(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    score_name: str,
) -> dict[str, Any]:
    left_score = score_row(left, score_name)
    right_score = score_row(right, score_name)
    dims = [int(left['dim']), int(right['dim'])]
    directions = [float(left['direction']), float(right['direction'])]
    scales = [float(left['scale']), float(right['scale'])]
    return {
        'accepted_train_count': (
            int(left.get('accepted_train_count', 0) or 0)
            + int(right.get('accepted_train_count', 0) or 0)
        ),
        'best_train_count': (
            int(left.get('best_train_count', 0) or 0)
            + int(right.get('best_train_count', 0) or 0)
        ),
        'dims': dims,
        'directions': directions,
        'generator_score': float(left_score + right_score),
        'scales': scales,
        'source_scores': [float(left_score), float(right_score)],
        'total_scale': float(sum(abs(scale) for scale in scales)),
    }


def build_query_bundles(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    score_name: str,
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if passes_single_filter(row, args):
            grouped[query_key(row)].append(row)

    output: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key, query_rows in grouped.items():
        ranked = sorted(
            query_rows,
            key=lambda row: (
                -score_row(row, score_name),
                int(row['dim']),
                float(row['scale']),
            ),
        )[:args.local_single_count]
        bundles = []
        for left, right in itertools.combinations(ranked, 2):
            if float(left['direction']) != float(right['direction']):
                continue
            if int(left['dim']) == int(right['dim']):
                continue
            bundle = bundle_from_rows(left, right, score_name=score_name)
            if bundle['total_scale'] > args.max_total_scale:
                continue
            bundles.append(bundle)
        bundles.sort(
            key=lambda row: (
                -float(row['generator_score']),
                float(row['total_scale']),
                row['dims'],
            ),
        )
        output[key] = bundles[:args.max_bundles_per_query]
    return output


def load_scale_rows(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def evaluate_generated_bundles(
    *,
    args: argparse.Namespace,
    bundles_by_query: dict[tuple[str, str, str], list[dict[str, Any]]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    surface_name: str,
) -> dict[str, list[dict[str, Any]]]:
    tasks = load_tasks(args)
    rows_by_split = {args.train_split: [], args.eval_split: []}
    for task in tasks:
        task_keys = [
            key for key in bundles_by_query
            if key[1] == task.task and key[0] in rows_by_split
        ]
        for split, task_name, query_id in sorted(task_keys):
            query_index = task.query_ids.index(query_id)
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            baseline_key = (task_name, query_id, split, 'm549_frozen')
            if baseline_key not in query_rows:
                continue
            baseline = query_rows[baseline_key]
            dense_scores = task.doc_root @ task.query_root[query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            baseline_query = task.query_m549[query_index]
            baseline_scores = task.doc_m549 @ baseline_query
            for bundle in bundles_by_query[(split, task_name, query_id)]:
                candidate_scores = score_bundle(
                    baseline_scores,
                    task.doc_m549,
                    bundle,
                )
                row = bundle_record(
                    baseline=baseline,
                    baseline_scores=baseline_scores,
                    bundle=bundle,
                    candidate_scores=candidate_scores,
                    dense_order=dense_order,
                    doc_ids=task.doc_ids,
                    qrels=qrels,
                    query_id=query_id,
                    split=split,
                    task=task_name,
                )
                row['generator_score'] = float(bundle['generator_score'])
                row['surface'] = surface_name
                rows_by_split[split].append(row)
    return rows_by_split


def select_by_threshold(
    rows: list[dict[str, Any]],
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    best_scores: dict[tuple[str, str], float] = {}
    for row in rows:
        score = float(row.get('generator_score', 0.0))
        if score < threshold:
            continue
        key = (str(row['task']), str(row['query_id']))
        if key not in best_scores or score > best_scores[key]:
            best_scores[key] = score
            selected[key] = row
    return selected


def evaluate_threshold(
    *,
    split: str,
    surfaces: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        selected = select_by_threshold(surface['rows'][split], threshold)
        results[surface['name']] = evaluate_selected(
            query_rows=surface['query_rows'],
            selected=selected,
            split=split,
        )
    utilities = [float(row['utility']) for row in results.values()]
    return {
        'all_gate': all(bool(row['gate']) for row in results.values()),
        'all_no_negative_tasks': all(
            not row['negative_tasks']
            for row in results.values()
        ),
        'mean_applied': float(np.mean([
            row['applied_queries'] for row in results.values()
        ])),
        'mean_delta': {
            metric: float(np.mean([
                row['delta'][metric] for row in results.values()
            ]))
            for metric in next(iter(results.values()))['delta']
        },
        'mean_utility': float(np.mean(utilities)),
        'min_utility': float(np.min(utilities)),
        'surface_results': results,
        'threshold': float(threshold),
    }


def threshold_grid(rows: list[dict[str, Any]]) -> list[float]:
    scores = np.asarray([
        float(row.get('generator_score', 0.0)) for row in rows
    ], dtype=np.float64)
    if scores.size == 0:
        return [math.inf]
    values = sorted({float(value) for value in scores}, reverse=True)
    if len(values) <= 160:
        return values + [math.inf]
    quantiles = np.linspace(0.50, 0.9975, 160)
    return sorted({
        float(np.quantile(scores, q)) for q in quantiles
    }, reverse=True) + [math.inf]


def select_dev_threshold(
    *,
    args: argparse.Namespace,
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    train_rows = [
        row
        for surface in surfaces
        for row in surface['rows'][args.train_split]
    ]
    candidates = []
    for threshold in threshold_grid(train_rows):
        dev = evaluate_threshold(
            split=args.train_split,
            surfaces=surfaces,
            threshold=threshold,
        )
        if dev['all_gate'] and dev['all_no_negative_tasks']:
            candidates.append(dev)
    if not candidates:
        candidates = [
            evaluate_threshold(
                split=args.train_split,
                surfaces=surfaces,
                threshold=threshold,
            )
            for threshold in threshold_grid(train_rows)
        ]
    candidates.sort(
        key=lambda row: (
            row['all_gate'],
            row['all_no_negative_tasks'],
            row['min_utility'],
            row['mean_utility'],
            row['mean_applied'],
        ),
        reverse=True,
    )
    return candidates[0]


def run_score_name(
    *,
    args: argparse.Namespace,
    score_name: str,
    surface_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    surfaces = []
    for spec in surface_specs:
        scale_rows = load_scale_rows(spec['scale_rows'])
        query_rows = query_metric_rows(iter_jsonl(spec['query_rows']))
        bundles = build_query_bundles(
            scale_rows,
            args=args,
            score_name=score_name,
        )
        rows = evaluate_generated_bundles(
            args=args,
            bundles_by_query=bundles,
            query_rows=query_rows,
            surface_name=spec['name'],
        )
        surfaces.append({
            **spec,
            'bundle_count': sum(len(value) for value in bundles.values()),
            'query_rows': query_rows,
            'rows': rows,
        })
    dev = select_dev_threshold(args=args, surfaces=surfaces)
    test = evaluate_threshold(
        split=args.eval_split,
        surfaces=surfaces,
        threshold=float(dev['threshold']),
    )
    return {
        'dev': dev,
        'score_name': score_name,
        'surface_bundle_counts': {
            surface['name']: surface['bundle_count']
            for surface in surfaces
        },
        'test': test,
    }


def make_decision(
    candidates: list[dict[str, Any]],
    *,
    min_meaningful_utility: float,
) -> str:
    passing = [
        row for row in candidates
        if row['test']['all_gate'] and row['test']['all_no_negative_tasks']
    ]
    if not passing:
        return (
            'M794 found no clean query-local context-bundle policy. The '
            'proposal change did not solve the selector bottleneck.'
        )
    best = max(passing, key=lambda row: row['test']['mean_utility'])
    if float(best['test']['mean_utility']) < min_meaningful_utility:
        return (
            'M794 is clean but diagnostic-scale only. Keep query-local bundle '
            'generation as evidence, not a promoted route.'
        )
    return (
        'M794 found a clean query-local context-bundle policy worth one broader '
        'native replay.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M794 changes the proposal surface: instead of selecting from a fixed',
        'global M779 bundle pool, it builds small same-direction bundles per',
        'query from qrels-free native-context single-coordinate attempts.',
        '',
        '## Test Results',
        '',
        '| Score | Gate | Clean | Applied | dMAP | dNDCG | dRecall | dMRR | '
        'dCUB | dO@100 | Utility | Negative Surfaces |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | --- |',
    ]
    for row in payload['candidates']:
        test = row['test']
        delta = test['mean_delta']
        negative = []
        for surface, result in test['surface_results'].items():
            if result['negative_tasks']:
                tasks = ','.join(result['negative_tasks'])
                negative.append(f'{surface}:{tasks}')
        lines.append(
            '| {score} | {gate} | {clean} | {applied:.1f} | {dmap} | '
            '{dndcg} | {drecall} | {dmrr} | {dcub} | {doverlap} | '
            '{utility:+.6f} | {negative} |'.format(
                score=row['score_name'],
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                drecall=fmt(float(delta['recall_at_100'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(test['mean_utility']),
                negative='; '.join(negative) or 'None',
            )
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    surface_specs = [parse_surface(raw) for raw in args.surface]
    score_names = args.score_name or [
        'score_mean_margin',
        'margin_bundle',
        'conservative_margin',
    ]
    candidates = [
        run_score_name(
            args=args,
            score_name=score_name,
            surface_specs=surface_specs,
        )
        for score_name in score_names
    ]
    candidates.sort(
        key=lambda row: (
            row['test']['all_gate'],
            row['test']['all_no_negative_tasks'],
            row['test']['mean_utility'],
        ),
        reverse=True,
    )
    payload = {
        'candidates': candidates,
        'config': {
            'local_single_count': args.local_single_count,
            'max_bundles_per_query': args.max_bundles_per_query,
            'max_total_scale': args.max_total_scale,
            'min_margin_delta_100': args.min_margin_delta_100,
            'min_overlap_100': args.min_overlap_100,
            'min_overlap_128': args.min_overlap_128,
            'min_overlap_256': args.min_overlap_256,
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm794_context_bundle_proposal_generator_v1',
    }
    payload['decision'] = make_decision(
        candidates,
        min_meaningful_utility=args.min_meaningful_utility,
    )
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
