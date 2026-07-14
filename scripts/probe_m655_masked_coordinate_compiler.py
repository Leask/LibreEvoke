#!/usr/bin/env python3
"""M655 masked-coordinate compiler probe.

M655 follows M654.  M654 proved that some individual posting coordinates can
move boundary positives into top100 without damaging dense/P1 support, but it
used an oracle metric gate.  M655 freezes a coordinate mask from train/dev and
tests two surfaces on held-out rows:

* global mask update: a deployable, query-independent update vector;
* fixed-mask oracle: a diagnostic upper bound using only frozen mask dims.

The fixed-mask oracle still uses qrels at audit time and is not deployable.  It
answers whether the train/dev coordinate mask transfers to held-out boundary
queries before we spend a deeper training run on a query-conditioned selector.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m638_boundary_positive_query_compiler as m638  # noqa: E402
from audit_m654_coordinate_feasibility import (  # noqa: E402
    coordinate_stats,
    outside_risk_indices,
    parse_scales,
    query_metrics,
    replaceable_indices,
    simulate_coordinate_updates,
)
from probe_m653_support_safe_query_update import (  # noqa: E402
    _boundary_and_protected,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
    write_json,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    QueryCase,
    load_tasks,
    source_metrics,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m655-masked-coordinate-v1')
DEFAULT_RUN_NAME = 'm655_masked_coordinate_min2_tiny_seed6551'
DEFAULT_TASKS = 'FiQA2018,ArguAna'


@dataclass(frozen=True)
class MaskEntry:
    dim: int
    direction: float
    global_scale: float
    score: float
    source: str


@dataclass(frozen=True)
class MaskProfile:
    entries: tuple[MaskEntry, ...]
    source_counts: dict[str, int]

    @property
    def dims(self) -> set[int]:
        return {entry.dim for entry in self.entries}

    @property
    def direction_by_dim(self) -> dict[int, float]:
        return {entry.dim: entry.direction for entry in self.entries}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M655 masked-coordinate compiler probe.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=256)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=96)
    parser.add_argument('--max-test-queries-per-task', type=int, default=128)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--replaceable-tail-width', type=int, default=32)
    parser.add_argument('--outside-risk-width', type=int, default=128)
    parser.add_argument('--max-probe-dims', type=int, default=24)
    parser.add_argument('--probe-scales', default='0.005,0.01,0.02,0.05,0.10')
    parser.add_argument('--min-unit-gain', type=float, default=1.0e-5)
    parser.add_argument('--max-protected-drop', type=float, default=1.0e-8)
    parser.add_argument('--max-intruder-risk', type=float, default=1.0e-4)
    parser.add_argument('--protected-drop-weight', type=float, default=2.0)
    parser.add_argument('--intruder-risk-weight', type=float, default=1.0)
    parser.add_argument('--accept-overlap-drop', type=float, default=0.0)
    parser.add_argument('--accept-map-drop', type=float, default=0.0)
    parser.add_argument('--accept-ndcg-drop', type=float, default=0.0)
    parser.add_argument('--accept-mrr-drop', type=float, default=0.0)
    parser.add_argument('--mask-dims', type=int, default=24)
    parser.add_argument('--min-mask-count', type=int, default=2)
    parser.add_argument('--global-scale', type=float, default=0.001)
    parser.add_argument('--global-scale-cap', type=float, default=0.002)
    parser.add_argument('--seed', type=int, default=6551)
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m655] {message}', flush=True)


def _positive_indices(
    *,
    doc_index: dict[str, int],
    qrels: dict[str, float],
) -> set[int]:
    return {
        doc_index[doc_id]
        for doc_id, value in qrels.items()
        if value > 0.0 and doc_id in doc_index
    }


def _empty_metric() -> dict[str, float]:
    return {
        'candidate_upper_bound': 0.0,
        'dense_overlap_at_100': 0.0,
        'map_at_100': 0.0,
        'mrr_at_20': 0.0,
        'ndcg_at_10': 0.0,
        'query_count': 0.0,
        'recall_at_100': 0.0,
    }


def _metric_table(macro: dict[str, dict[str, float]]) -> list[str]:
    rows = [
        '| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(macro.items()):
        rows.append(
            f"| `{source}` | {row.get('candidate_upper_bound', 0.0):.5f} | "
            f"{row.get('dense_overlap_at_100', 0.0):.5f} | "
            f"{row.get('ndcg_at_10', 0.0):.5f} | "
            f"{row.get('map_at_100', 0.0):.5f} | "
            f"{row.get('recall_at_100', 0.0):.5f} | "
            f"{row.get('mrr_at_20', 0.0):.5f} |"
        )
    return rows


def _deltas(
    *,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def _macro_from_tasks(task_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not task_rows:
        return {}
    sources = sorted(task_rows[0]['metrics'])
    macro: dict[str, dict[str, float]] = {}
    for source in sources:
        keys = sorted(task_rows[0]['metrics'][source])
        macro[source] = {
            key: float(np.mean([
                float(row['metrics'][source][key])
                for row in task_rows
            ]))
            for key in keys
        }
    return macro


def _profile_update(
    *,
    args: argparse.Namespace,
    accepted: bool,
    best: dict[str, Any],
    coord_rows: Sequence[dict[str, float]],
    counters: dict[str, Counter[tuple[int, int]]],
    score_sums: dict[str, Counter[tuple[int, int]]],
) -> None:
    for row in coord_rows[:args.max_probe_dims]:
        key = (int(row['dim']), int(np.sign(float(row['direction'])) or 1))
        counters['candidate'][key] += 1
        score_sums['candidate'][key] += max(0.0, float(row['feasibility_score']))
        if bool(row['safe_coord']):
            counters['safe'][key] += 1
            score_sums['safe'][key] += max(0.0, float(row['unit_gain']))
    if accepted and best.get('dim') is not None:
        key = (int(best['dim']), int(np.sign(float(best['direction'])) or 1))
        counters['accepted'][key] += 1
        score_sums['accepted'][key] += max(float(best.get('scale', 0.0)), 1.0e-6)


def _select_entries(
    *,
    args: argparse.Namespace,
    counters: dict[str, Counter[tuple[int, int]]],
    score_sums: dict[str, Counter[tuple[int, int]]],
) -> MaskProfile:
    entries: list[MaskEntry] = []
    selected: set[int] = set()
    source_counts: dict[str, int] = {}
    for source in ('accepted', 'safe', 'candidate'):
        ranked = []
        for key, count in counters[source].items():
            if count < args.min_mask_count:
                continue
            dim, direction = key
            if dim in selected:
                continue
            mean_score = float(score_sums[source][key]) / max(float(count), 1.0)
            ranked.append((count, mean_score, dim, direction))
        ranked.sort(reverse=True)
        source_counts[source] = 0
        for count, mean_score, dim, direction in ranked:
            if len(entries) >= args.mask_dims:
                break
            scale = min(args.global_scale_cap, max(args.global_scale, mean_score))
            entries.append(MaskEntry(
                dim=int(dim),
                direction=float(direction),
                global_scale=float(scale),
                score=float(count) + float(mean_score),
                source=source,
            ))
            selected.add(int(dim))
            source_counts[source] += 1
        if len(entries) >= args.mask_dims:
            break
    return MaskProfile(entries=tuple(entries), source_counts=source_counts)


def coordinate_rows_for_case(
    *,
    args: argparse.Namespace,
    baseline_order: np.ndarray,
    boundary: Sequence[int],
    dense_order: np.ndarray,
    doc_index: dict[str, int],
    qrels: dict[str, float],
    task: Any,
) -> list[dict[str, float]]:
    if not boundary:
        return []
    positive_set = _positive_indices(doc_index=doc_index, qrels=qrels)
    _, protected = _boundary_and_protected(
        baseline_order=baseline_order,
        dense_order=dense_order,
        doc_index=doc_index,
        eval_top_k=args.eval_top_k,
        qrels=qrels,
        top_k=args.boundary_top_k,
    )
    replaceable = replaceable_indices(
        baseline_order=baseline_order,
        positive_set=positive_set,
        tail_width=args.replaceable_tail_width,
        top_k=args.boundary_top_k,
    )
    outside = outside_risk_indices(
        baseline_order=baseline_order,
        positive_set=positive_set,
        protected=protected,
        risk_width=args.outside_risk_width,
        top_k=args.boundary_top_k,
    )
    return coordinate_stats(
        args=args,
        boundary_positives=boundary,
        doc_matrix=task.doc_m549,
        outside_indices=outside,
        protected_indices=protected,
        replaceable=replaceable,
    )


def build_mask_profile(
    *,
    args: argparse.Namespace,
    cases: Sequence[QueryCase],
    tasks: Sequence[Any],
) -> tuple[MaskProfile, dict[str, Any]]:
    grouped: dict[int, list[QueryCase]] = defaultdict(list)
    for case in cases:
        grouped[case.task_index].append(case)
    counters = {
        'accepted': Counter(),
        'candidate': Counter(),
        'safe': Counter(),
    }
    score_sums = {
        'accepted': Counter(),
        'candidate': Counter(),
        'safe': Counter(),
    }
    audit = {
        'accepted': 0,
        'attempted': 0,
        'boundary_positive_queries': 0,
        'queries_with_safe_coord': 0,
    }
    scales = parse_scales(args.probe_scales)
    for task_index, task_cases in grouped.items():
        task = tasks[task_index]
        doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
        for case in task_cases:
            query_id = task.query_ids[case.query_index]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[case.query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            baseline_query = task.query_m549[case.query_index]
            baseline_scores = task.doc_m549 @ baseline_query
            baseline_order = top_indices(baseline_scores, top_k=args.eval_top_k)
            baseline_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=baseline_scores,
            )
            boundary, _protected = _boundary_and_protected(
                baseline_order=baseline_order,
                dense_order=dense_order,
                doc_index=doc_index,
                eval_top_k=args.eval_top_k,
                qrels=qrels,
                top_k=args.boundary_top_k,
            )
            if not boundary:
                continue
            audit['boundary_positive_queries'] += 1
            audit['attempted'] += 1
            coord_rows = coordinate_rows_for_case(
                args=args,
                baseline_order=baseline_order,
                boundary=boundary,
                dense_order=dense_order,
                doc_index=doc_index,
                qrels=qrels,
                task=task,
            )
            if any(row['safe_coord'] for row in coord_rows):
                audit['queries_with_safe_coord'] += 1
            _scores, best = simulate_coordinate_updates(
                args=args,
                baseline_metrics=baseline_metrics,
                baseline_scores=baseline_scores,
                coord_rows=coord_rows,
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                doc_matrix=task.doc_m549,
                qrels=qrels,
                scales=scales,
            )
            accepted = bool(best.get('accepted'))
            if accepted:
                audit['accepted'] += 1
            _profile_update(
                args=args,
                accepted=accepted,
                best=best,
                coord_rows=coord_rows,
                counters=counters,
                score_sums=score_sums,
            )
    profile = _select_entries(args=args, counters=counters, score_sums=score_sums)
    audit['mask_entries'] = [
        {
            'dim': entry.dim,
            'direction': entry.direction,
            'global_scale': entry.global_scale,
            'score': entry.score,
            'source': entry.source,
        }
        for entry in profile.entries
    ]
    audit['source_counts'] = profile.source_counts
    return profile, audit


def global_delta_vector(profile: MaskProfile, width: int) -> np.ndarray:
    delta = np.zeros((width,), dtype=np.float32)
    for entry in profile.entries:
        if 0 <= entry.dim < width:
            delta[entry.dim] = float(entry.direction) * float(entry.global_scale)
    return delta


def filtered_coord_rows(
    *,
    coord_rows: Sequence[dict[str, float]],
    profile: MaskProfile,
) -> list[dict[str, float]]:
    dims = profile.dims
    directions = profile.direction_by_dim
    rows = []
    for row in coord_rows:
        dim = int(row['dim'])
        if dim not in dims:
            continue
        direction = float(directions[dim])
        if np.sign(float(row['direction'])) != np.sign(direction):
            continue
        copied = dict(row)
        copied['direction'] = direction
        rows.append(copied)
    return rows


def evaluate_cases(
    *,
    args: argparse.Namespace,
    cases: Sequence[QueryCase],
    profile: MaskProfile,
    split: str,
    tasks: Sequence[Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[int, list[QueryCase]] = defaultdict(list)
    for case in cases:
        grouped[case.task_index].append(case)
    task_rows = []
    query_rows = []
    counters = {
        'global_changed_queries': 0,
        'mask_oracle_accepted': 0,
        'mask_oracle_attempted': 0,
        'mask_oracle_no_mask_dim': 0,
        'no_boundary_positive': 0,
    }
    scales = parse_scales(args.probe_scales)
    for task_index, task_cases in grouped.items():
        task = tasks[task_index]
        doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
        delta = global_delta_vector(profile, task.doc_m549.shape[1])
        source_scores: dict[str, list[dict[str, float]]] = {
            'dense_root': [],
            'm549_frozen': [],
            'm655_global_mask': [],
            'm655_mask_oracle': [],
        }
        for case in task_cases:
            query_id = task.query_ids[case.query_index]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[case.query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            baseline_query = task.query_m549[case.query_index]
            baseline_scores = task.doc_m549 @ baseline_query
            baseline_order = top_indices(baseline_scores, top_k=args.eval_top_k)
            dense_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=dense_scores,
            )
            dense_metrics['dense_overlap_at_100'] = 1.0
            baseline_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=baseline_scores,
            )
            global_scores = baseline_scores + task.doc_m549 @ delta
            global_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=global_scores,
            )
            if float(np.max(np.abs(delta))) > 0.0:
                counters['global_changed_queries'] += 1
            boundary, _protected = _boundary_and_protected(
                baseline_order=baseline_order,
                dense_order=dense_order,
                doc_index=doc_index,
                eval_top_k=args.eval_top_k,
                qrels=qrels,
                top_k=args.boundary_top_k,
            )
            oracle_scores = baseline_scores
            oracle_status = 'no_boundary_positive'
            best: dict[str, Any] = {
                'accepted': False,
                'dim': None,
                'failed_checks': [],
                'scale': 0.0,
            }
            if boundary:
                counters['mask_oracle_attempted'] += 1
                coord_rows = coordinate_rows_for_case(
                    args=args,
                    baseline_order=baseline_order,
                    boundary=boundary,
                    dense_order=dense_order,
                    doc_index=doc_index,
                    qrels=qrels,
                    task=task,
                )
                masked_rows = filtered_coord_rows(
                    coord_rows=coord_rows,
                    profile=profile,
                )
                if masked_rows:
                    candidate_scores, best = simulate_coordinate_updates(
                        args=args,
                        baseline_metrics=baseline_metrics,
                        baseline_scores=baseline_scores,
                        coord_rows=masked_rows,
                        dense_order=dense_order,
                        doc_ids=task.doc_ids,
                        doc_matrix=task.doc_m549,
                        qrels=qrels,
                        scales=scales,
                    )
                    if best.get('accepted'):
                        oracle_scores = candidate_scores
                        oracle_status = 'accepted'
                        counters['mask_oracle_accepted'] += 1
                    else:
                        oracle_status = 'failed_guard'
                else:
                    oracle_status = 'no_mask_dim'
                    counters['mask_oracle_no_mask_dim'] += 1
            else:
                counters['no_boundary_positive'] += 1
            oracle_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=oracle_scores,
            )
            rows = {
                'dense_root': dense_metrics,
                'm549_frozen': baseline_metrics,
                'm655_global_mask': global_metrics,
                'm655_mask_oracle': oracle_metrics,
            }
            for source, metrics in rows.items():
                source_scores[source].append(metrics)
                query_rows.append({
                    'best_dim': best.get('dim') if source == 'm655_mask_oracle' else None,
                    'best_scale': best.get('scale', 0.0)
                    if source == 'm655_mask_oracle' else 0.0,
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                    'failed_checks': best.get('failed_checks', [])
                    if source == 'm655_mask_oracle' else [],
                    'map_at_100': metrics['map_at_100'],
                    'mrr_at_20': metrics['mrr_at_20'],
                    'ndcg_at_10': metrics['ndcg_at_10'],
                    'query_id': query_id,
                    'recall_at_100': metrics['recall_at_100'],
                    'source': source,
                    'split': split,
                    'task': task.task,
                    'update_status': oracle_status
                    if source == 'm655_mask_oracle' else '',
                })
        task_rows.append({
            'metrics': {
                source: source_metrics(rows)
                for source, rows in source_scores.items()
            },
            'query_count': len(task_cases),
            'split': split,
            'task': task.task,
        })
    return (
        {'macro': _macro_from_tasks(task_rows), 'per_task': task_rows, 'split': split},
        query_rows,
        counters,
    )


def decision(payload: dict[str, Any]) -> dict[str, Any]:
    baseline = payload['splits']['test']['macro'].get('m549_frozen', _empty_metric())
    global_row = payload['splits']['test']['macro'].get(
        'm655_global_mask',
        _empty_metric(),
    )
    boundary_base = payload['boundary_splits']['test']['macro'].get(
        'm549_frozen',
        _empty_metric(),
    )
    boundary_global = payload['boundary_splits']['test']['macro'].get(
        'm655_global_mask',
        _empty_metric(),
    )
    oracle_row = payload['boundary_splits']['test']['macro'].get(
        'm655_mask_oracle',
        _empty_metric(),
    )
    global_delta = _deltas(baseline=baseline, candidate=global_row)
    boundary_global_delta = _deltas(
        baseline=boundary_base,
        candidate=boundary_global,
    )
    oracle_delta = _deltas(baseline=boundary_base, candidate=oracle_row)
    counters = payload['counters']['test_boundary']
    checks = {
        'mask_has_entries': len(payload['mask_profile']['entries']) > 0,
        'oracle_accepts_heldout': counters.get('mask_oracle_accepted', 0) > 0,
        'oracle_boundary_recall_positive': (
            oracle_delta.get('recall_at_100', 0.0) > 0.0
        ),
        'oracle_overlap_safe': (
            oracle_delta.get('dense_overlap_at_100', 0.0) >= -0.001
        ),
        'global_overlap_safe': (
            global_delta.get('dense_overlap_at_100', 0.0) >= -0.001
        ),
        'global_boundary_overlap_safe': (
            boundary_global_delta.get('dense_overlap_at_100', 0.0) >= -0.001
        ),
        'global_map_safe': global_delta.get('map_at_100', 0.0) >= -0.001,
    }
    status = 'masked_coordinate_failed'
    if checks['oracle_accepts_heldout'] and checks['oracle_boundary_recall_positive']:
        status = 'mask_transfers_oracle'
    if (
        status == 'mask_transfers_oracle'
        and global_delta.get('recall_at_100', 0.0) > 0.0
        and checks['global_overlap_safe']
        and checks['global_map_safe']
    ):
        status = 'global_mask_candidate'
    return {
        'checks': checks,
        'deltas': {
            'global_all': global_delta,
            'global_boundary': boundary_global_delta,
            'mask_oracle_boundary': oracle_delta,
        },
        'failed_checks': [key for key, value in checks.items() if not value],
        'status': status,
    }


def render_reports(
    *,
    output_md: Path,
    payload: dict[str, Any],
    report_root: Path,
) -> None:
    mask_entries = payload['mask_profile']['entries']
    lines = [
        '# M655 / Masked Coordinate Compiler Probe',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '## Mask Profile',
        '',
        '```json',
        json.dumps(payload['mask_profile'], indent=2, sort_keys=True),
        '```',
        '',
        '## Test Boundary Macro',
        '',
        *_metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *_metric_table(payload['splits']['test']['macro']),
        '',
        '## Counters',
        '',
        '```json',
        json.dumps(payload['counters'], indent=2, sort_keys=True),
        '```',
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ]
    output_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    report = [
        '# M655 / Masked Coordinate Compiler Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'M655 freezes a coordinate mask from train/dev and evaluates it on',
        'held-out test rows. `m655_global_mask` is the deployable smoke test.',
        '`m655_mask_oracle` is diagnostic only: it still uses qrels-time',
        'acceptance, but only inside the frozen train/dev mask.',
        '',
        '## Mask Size',
        '',
        f'- entries: {len(mask_entries)}',
        f"- source counts: `{payload['mask_profile']['source_counts']}`",
        '',
        '## Test Boundary Macro',
        '',
        *_metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *_metric_table(payload['splits']['test']['macro']),
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
        '',
        '## Conclusion',
        '',
        conclusion(payload),
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m655-masked-coordinate-report.md').write_text(
        '\n'.join(report) + '\n',
        encoding='utf-8',
    )


def conclusion(payload: dict[str, Any]) -> str:
    status = payload['decision']['status']
    if status == 'global_mask_candidate':
        return (
            'The frozen mask produced a deployable positive smoke signal.  '
            'The next step is a trained query-conditioned masked output head.'
        )
    if status == 'mask_transfers_oracle':
        return (
            'The train/dev coordinate mask transfers under fixed-mask oracle '
            'evaluation, but the global update is not enough.  The next '
            'breakthrough point is a query-conditioned selector over this '
            'mask, not more free residual tuning.'
        )
    return (
        'The train/dev mask did not transfer strongly enough to held-out '
        'boundary rows.  This weakens the current M654-to-M655 path and '
        'suggests the next step must improve mask discovery before deeper '
        'training.'
    )


def main() -> int:
    started = time.perf_counter()
    args = parse_args()
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    all_cases, boundary_cases, boundary_audit = m638.build_boundary_cases(
        tasks,
        args=args,
    )
    profile_cases = boundary_cases['train'] + boundary_cases['dev']
    profile, profile_audit = build_mask_profile(
        args=args,
        cases=profile_cases,
        tasks=tasks,
    )
    split_reports = {}
    boundary_reports = {}
    counters: dict[str, Any] = {'profile': profile_audit}
    query_rows = []
    for split in ('dev', 'test'):
        split_report, rows, split_counters = evaluate_cases(
            args=args,
            cases=all_cases[split],
            profile=profile,
            split=split,
            tasks=tasks,
        )
        boundary_report, boundary_rows, boundary_counters = evaluate_cases(
            args=args,
            cases=boundary_cases[split],
            profile=profile,
            split=f'{split}_boundary',
            tasks=tasks,
        )
        split_reports[split] = split_report
        boundary_reports[split] = boundary_report
        counters[split] = split_counters
        counters[f'{split}_boundary'] = boundary_counters
        query_rows.extend(rows)
        query_rows.extend(boundary_rows)
    rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {'query_rows': str(rows_path)},
        'boundary_audit': boundary_audit,
        'case_counts': {
            'all': {key: len(value) for key, value in all_cases.items()},
            'boundary': {key: len(value) for key, value in boundary_cases.items()},
        },
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'counters': counters,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'mask_profile': {
            'entries': [
                {
                    'dim': entry.dim,
                    'direction': entry.direction,
                    'global_scale': entry.global_scale,
                    'score': entry.score,
                    'source': entry.source,
                }
                for entry in profile.entries
            ],
            'source_counts': profile.source_counts,
        },
        'schema': 'm655_masked_coordinate_v1',
        'splits': split_reports,
        'boundary_splits': boundary_reports,
        'tasks': [task.task for task in tasks],
    }
    payload['decision'] = decision(payload)
    json_path = output_root / f'{args.run_name}.json'
    md_path = output_root / f'{args.run_name}.md'
    write_json(json_path, payload)
    render_reports(output_md=md_path, payload=payload, report_root=args.report_root)
    log(f'wrote {json_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
