#!/usr/bin/env python3
"""M779 stable bundle proposal oracle smoke.

This is intentionally bounded.  It tests whether small coordinate bundles can
restore oracle ceiling after the single-coordinate M754/M758 route collapsed
under robust safety filters.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m654_coordinate_feasibility import query_metrics  # noqa: E402
from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
    evaluate_selected,
)
from audit_m770_proposal_quality import metric_deltas, row_label  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    load_tasks,
    top_indices,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402
from train_m774_failure_aware_accept_selector import (  # noqa: E402
    native_damage_features,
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
    parser.add_argument('--seed', type=int, default=7791)
    parser.add_argument('--top-singles', type=int, default=10)
    parser.add_argument('--max-bundles', type=int, default=32)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--title', default='M779 Stable Bundle Oracle Smoke')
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


def signature(row: dict[str, Any]) -> tuple[int, float, float]:
    return int(row['dim']), float(row['direction']), float(row['scale'])


def build_singles(rows: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    counts: Counter[tuple[int, float, float]] = Counter()
    best_counts: Counter[tuple[int, float, float]] = Counter()
    meta: dict[tuple[int, float, float], dict[str, Any]] = {}
    for row in rows:
        key = signature(row)
        counts[key] += int(row.get('accepted_train_count', 0))
        best_counts[key] += int(row.get('best_train_count', 0))
        meta.setdefault(key, {
            'dim': key[0],
            'direction': key[1],
            'scale': key[2],
        })
    ranked = sorted(
        meta,
        key=lambda key: (
            -best_counts[key],
            -counts[key],
            key[0],
            key[1],
            key[2],
        ),
    )
    singles = []
    for key in ranked[:top_n]:
        singles.append({
            **meta[key],
            'accepted_train_count': int(counts[key]),
            'best_train_count': int(best_counts[key]),
        })
    return singles


def build_bundles(
    singles: Sequence[dict[str, Any]],
    *,
    max_bundles: int,
    max_total_scale: float,
) -> list[dict[str, Any]]:
    bundles = []
    for left, right in itertools.combinations(singles, 2):
        if float(left['direction']) != float(right['direction']):
            continue
        total_scale = abs(float(left['scale'])) + abs(float(right['scale']))
        if total_scale > max_total_scale:
            continue
        score = (
            int(left['best_train_count']) + int(right['best_train_count']),
            int(left['accepted_train_count']) + int(right['accepted_train_count']),
            -total_scale,
        )
        bundles.append({
            'accepted_train_count': (
                int(left['accepted_train_count'])
                + int(right['accepted_train_count'])
            ),
            'best_train_count': (
                int(left['best_train_count']) + int(right['best_train_count'])
            ),
            'dims': [int(left['dim']), int(right['dim'])],
            'directions': [float(left['direction']), float(right['direction'])],
            'scales': [float(left['scale']), float(right['scale'])],
            'score': score,
            'total_scale': total_scale,
        })
    bundles.sort(key=lambda row: row['score'], reverse=True)
    return bundles[:max_bundles]


def metric_row(row: dict[str, Any]) -> dict[str, float]:
    return {key: float(row.get(key, 0.0)) for key in METRICS}


def row_utility(delta: dict[str, float]) -> float:
    return (
        delta['map_at_100']
        + delta['ndcg_at_10']
        + 0.2 * delta['mrr_at_20']
        + 0.5 * delta['candidate_upper_bound']
    )


def score_bundle(
    baseline_scores: np.ndarray,
    doc_m549: np.ndarray,
    bundle: dict[str, Any],
) -> np.ndarray:
    scores = baseline_scores.copy()
    for dim, direction, scale in zip(
        bundle['dims'],
        bundle['directions'],
        bundle['scales'],
        strict=True,
    ):
        column = doc_m549[:, int(dim)].astype(np.float32, copy=False)
        scores = scores + float(scale) * float(direction) * column
    return scores


def bundle_record(
    *,
    baseline: dict[str, Any],
    baseline_scores: np.ndarray,
    bundle: dict[str, Any],
    candidate_scores: np.ndarray,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    qrels: dict[str, int],
    query_id: str,
    split: str,
    task: str,
) -> dict[str, Any]:
    metrics = query_metrics(
        dense_order=dense_order,
        doc_ids=doc_ids,
        qrels=qrels,
        scores=candidate_scores,
    )
    row = {
        'accepted': False,
        'accepted_train_count': int(bundle['accepted_train_count']),
        'best_train_count': int(bundle['best_train_count']),
        'bundle_size': len(bundle['dims']),
        'candidate_upper_bound': float(metrics['recall_at_1000']),
        'dense_overlap_at_100': float(metrics['dense_overlap_at_100']),
        'dims': bundle['dims'],
        'directions': bundle['directions'],
        'map_at_100': float(metrics['map_at_100']),
        'mrr_at_20': float(metrics['mrr_at_20']),
        'ndcg_at_10': float(metrics['ndcg_at_10']),
        'query_id': query_id,
        'recall_at_100': float(metrics['recall_at_100']),
        'scales': bundle['scales'],
        'selected_accepted_scale': False,
        'split': split,
        'task': task,
        'total_scale': float(bundle['total_scale']),
    }
    delta = metric_deltas(row, baseline)
    labels = row_label(delta)
    row['accepted'] = bool(labels['query_strict_safe'])
    row['query_strict_positive'] = bool(labels['query_strict_positive'])
    row['query_utility_positive'] = bool(labels['query_utility_positive'])
    row['utility_delta'] = float(row_utility(delta))
    damage = native_damage_features(baseline_scores, candidate_scores)
    for key in (
        'cross_rate_at_100',
        'trace_mean_abs_at_100',
        'rr_min_delta_at_100',
        'tail_abs_share_at_100',
        'entropy_delta_at_100',
    ):
        if key in damage:
            row[key] = float(damage[key])
    return row


def best_oracle_rows(
    rows: list[dict[str, Any]],
    label: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected = {}
    for row in rows:
        if not bool(row.get(label, False)):
            continue
        key = (str(row['task']), str(row['query_id']))
        score = (
            float(row['utility_delta']),
            float(row['map_at_100']),
            float(row['ndcg_at_10']),
            float(row['candidate_upper_bound']),
        )
        if key not in selected or score > selected[key]['_score']:
            selected[key] = {**row, '_score': score}
    return {
        key: {k: v for k, v in row.items() if k != '_score'}
        for key, row in selected.items()
    }


def load_surface(
    *,
    args: argparse.Namespace,
    bundles: list[dict[str, Any]],
    surface: dict[str, Any],
) -> dict[str, Any]:
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    tasks = load_tasks(args)
    rows_by_split = {}
    for split in (args.train_split, args.eval_split):
        split_rows = []
        query_ids_by_task: dict[str, list[str]] = defaultdict(list)
        for task_name, query_id, row_split, source in query_rows:
            if row_split == split and source == 'm549_frozen':
                query_ids_by_task[str(task_name)].append(str(query_id))
        for task in tasks:
            for query_id in sorted(query_ids_by_task.get(task.task, [])):
                query_index = task.query_ids.index(query_id)
                query_id = task.query_ids[query_index]
                qrels = task.qrels.get(query_id)
                if not qrels:
                    continue
                baseline = query_rows[(task.task, query_id, split, 'm549_frozen')]
                dense_scores = task.doc_root @ task.query_root[query_index]
                dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
                baseline_query = task.query_m549[query_index]
                baseline_scores = task.doc_m549 @ baseline_query
                for bundle in bundles:
                    candidate_scores = score_bundle(
                        baseline_scores,
                        task.doc_m549,
                        bundle,
                    )
                    split_rows.append(bundle_record(
                        baseline=baseline,
                        baseline_scores=baseline_scores,
                        bundle=bundle,
                        candidate_scores=candidate_scores,
                        dense_order=dense_order,
                        doc_ids=task.doc_ids,
                        qrels=qrels,
                        query_id=query_id,
                        split=split,
                        task=task.task,
                    ))
        rows_by_split[split] = split_rows
    return {
        **surface,
        'query_rows': query_rows,
        'rows': rows_by_split,
    }


def evaluate_oracles(
    surfaces: list[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    output = {}
    for label in ('query_strict_positive', 'query_utility_positive'):
        surface_results = {}
        for surface in surfaces:
            selected = best_oracle_rows(surface['rows'][split], label)
            surface_results[surface['name']] = evaluate_selected(
                query_rows=surface['query_rows'],
                selected=selected,
                split=split,
            )
        utilities = [float(row['utility']) for row in surface_results.values()]
        output[label] = {
            'all_gate': all(
                bool(row['gate'])
                for row in surface_results.values()
            ),
            'all_no_negative_tasks': all(
                not row['negative_tasks']
                for row in surface_results.values()
            ),
            'mean_applied': float(np.mean([
                row['applied_queries']
                for row in surface_results.values()
            ])),
            'mean_delta': {
                metric: float(np.mean([
                    row['delta'][metric]
                    for row in surface_results.values()
                ]))
                for metric in next(iter(surface_results.values()))['delta']
            },
            'mean_utility': float(np.mean(utilities)),
            'surface_results': surface_results,
        }
    return output


def count_labels(surfaces: list[dict[str, Any]], split: str) -> dict[str, Any]:
    counts = Counter()
    task_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for surface in surfaces:
        for row in surface['rows'][split]:
            counts['rows'] += 1
            task_counts[str(row['task'])]['rows'] += 1
            for label in ('query_strict_positive', 'query_utility_positive'):
                if bool(row.get(label, False)):
                    counts[label] += 1
                    task_counts[str(row['task'])][label] += 1
    return {
        'counts': dict(counts),
        'task_counts': {
            key: dict(value)
            for key, value in sorted(task_counts.items())
        },
    }


def make_decision(payload: dict[str, Any]) -> str:
    best = payload['oracles']['test']['query_strict_positive']
    dmap = best['mean_delta']['map_at_100']
    if not best['all_gate'] or not best['all_no_negative_tasks']:
        return 'M779 bundle oracle is not clean; stop bundle proposal route.'
    if dmap <= 2.5e-5:
        return (
            'M779 bundle oracle is clean but below 5x M768; stop bundle route.'
        )
    if dmap <= 1.0e-4:
        return (
            'M779 bundle oracle is real but modest; only continue with a '
            'single bounded selector smoke.'
        )
    return 'M779 bundle oracle is strong enough to justify selector replay.'


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M779 tests whether same-direction coordinate pairs can restore',
        'oracle ceiling after the single-coordinate row-delta route stopped.',
        '',
        '## Bundle Config',
        '',
        f"- singles: {len(payload['singles'])}",
        f"- bundles: {len(payload['bundles'])}",
        '',
        '## Label Counts',
        '',
        '| Split | Rows | Strict Positive | Utility Positive |',
        '| --- | ---: | ---: | ---: |',
    ]
    for split in ('dev', 'test'):
        counts = payload['label_counts'][split]['counts']
        lines.append(
            '| {split} | {rows} | {strict} | {utility} |'.format(
                split=split,
                rows=counts.get('rows', 0),
                strict=counts.get('query_strict_positive', 0),
                utility=counts.get('query_utility_positive', 0),
            )
        )
    lines.extend([
        '',
        '## Test Oracle Results',
        '',
        '| Oracle | Gate | Clean | Applied | dMAP | dNDCG | dMRR | dCUB | '
        'dO@100 | Utility |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
        ' ---: |',
    ])
    for label, row in payload['oracles']['test'].items():
        delta = row['mean_delta']
        lines.append(
            '| {label} | {gate} | {clean} | {applied:.1f} | {dmap} | '
            '{dndcg} | {dmrr} | {dcub} | {doverlap} | {utility:+.6f} |'.format(
                label=label,
                gate=int(bool(row['all_gate'])),
                clean=int(bool(row['all_no_negative_tasks'])),
                applied=float(row['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(row['mean_utility']),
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
    first_surface = parse_surface(args.surface[0])
    source_rows = iter_jsonl(first_surface['scale_rows'])
    singles = build_singles(source_rows, args.top_singles)
    bundles = build_bundles(
        singles,
        max_bundles=args.max_bundles,
        max_total_scale=args.max_total_scale,
    )
    surfaces = [
        load_surface(args=args, bundles=bundles, surface=parse_surface(raw))
        for raw in args.surface
    ]
    payload = {
        'bundles': bundles,
        'config': {
            'max_bundles': args.max_bundles,
            'max_total_scale': args.max_total_scale,
            'surfaces': [
                {
                    'name': parse_surface(raw)['name'],
                    'raw': raw,
                }
                for raw in args.surface
            ],
            'top_singles': args.top_singles,
        },
        'label_counts': {
            split: count_labels(surfaces, split)
            for split in (args.train_split, args.eval_split)
        },
        'oracles': {
            split: evaluate_oracles(surfaces, split)
            for split in (args.train_split, args.eval_split)
        },
        'schema': 'm779_stable_bundle_oracle_v1',
        'singles': singles,
    }
    payload['decision'] = make_decision(payload)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'bundles': len(bundles),
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
