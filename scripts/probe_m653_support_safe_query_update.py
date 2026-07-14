#!/usr/bin/env python3
"""M653 deterministic support-safe query update canary.

M653 does not train a model.  It tests whether a per-query posting delta can
promote boundary positives while hard-gating dense/P1 support safety.  This
separates mathematical feasibility from compiler capacity.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m638_boundary_positive_query_compiler as m638  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
    score_ranking,
    write_json,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    K_VALUES,
    QueryCase,
    dense_overlap,
    load_tasks,
    make_ranking,
    source_metrics,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m653-p1p17-support-safe-query-v1')
DEFAULT_RUN_NAME = 'm653_support_safe_query_seed6531'
DEFAULT_TASKS = 'FiQA2018,ArguAna'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M653 deterministic support-safe query update.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=256)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=96)
    parser.add_argument('--max-test-queries-per-task', type=int, default=128)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--solve-steps', type=int, default=60)
    parser.add_argument('--solve-lr', type=float, default=0.04)
    parser.add_argument('--max-delta-norm', type=float, default=0.35)
    parser.add_argument('--boundary-margin', type=float, default=0.01)
    parser.add_argument('--protected-margin', type=float, default=0.0)
    parser.add_argument('--cross-weight', type=float, default=1.0)
    parser.add_argument('--protected-drop-weight', type=float, default=5.0)
    parser.add_argument('--delta-l2-weight', type=float, default=0.05)
    parser.add_argument('--replaceable-tail-width', type=int, default=32)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--accept-overlap-drop', type=float, default=0.0)
    parser.add_argument('--accept-map-drop', type=float, default=0.0)
    parser.add_argument('--accept-ndcg-drop', type=float, default=0.0)
    parser.add_argument('--accept-mrr-drop', type=float, default=0.0)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=6531)
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m653] {message}', flush=True)


def _mask_from_indices(size: int, indices: Sequence[int]) -> np.ndarray:
    mask = np.zeros((size,), dtype=bool)
    if indices:
        mask[np.asarray(list(indices), dtype=np.int64)] = True
    return mask


def _query_ranking_metrics(
    *,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    order: np.ndarray,
    qrels: dict[str, float],
    scores: np.ndarray,
) -> dict[str, float]:
    metrics = score_ranking(
        ranking=make_ranking(doc_ids=doc_ids, order=order, scores=scores),
        qrels=qrels,
        k_values=K_VALUES,
    )
    metrics['dense_overlap_at_100'] = dense_overlap(order, dense_order, k=100)
    return metrics


def _boundary_and_protected(
    *,
    baseline_order: np.ndarray,
    dense_order: np.ndarray,
    doc_index: dict[str, int],
    eval_top_k: int,
    qrels: dict[str, float],
    top_k: int,
) -> tuple[list[int], list[int]]:
    baseline_rank = {
        int(index): rank for rank, index in enumerate(baseline_order[:eval_top_k])
    }
    positives = [
        doc_index[doc_id]
        for doc_id, value in qrels.items()
        if value > 0.0 and doc_id in doc_index
    ]
    boundary_positives = [
        index for index in positives
        if top_k <= baseline_rank.get(int(index), eval_top_k + 1) < eval_top_k
    ]
    protected = sorted(
        set(baseline_order[:top_k].tolist() + dense_order[:top_k].tolist()),
    )
    return boundary_positives, protected


def _solve_indices(
    *,
    baseline_order: np.ndarray,
    boundary_positives: Sequence[int],
    candidate_indices: np.ndarray,
    protected_indices: Sequence[int],
    top_k: int,
) -> np.ndarray:
    values = set(int(index) for index in candidate_indices.tolist())
    values.update(int(index) for index in baseline_order[:top_k].tolist())
    values.update(int(index) for index in boundary_positives)
    values.update(int(index) for index in protected_indices)
    return np.asarray(sorted(values), dtype=np.int64)


def solve_support_safe_delta(
    *,
    args: argparse.Namespace,
    baseline_query: np.ndarray,
    boundary_positives: Sequence[int],
    doc_matrix: np.ndarray,
    protected_indices: Sequence[int],
    replaceable_indices: Sequence[int],
) -> np.ndarray:
    """Optimize a small query delta on the local support-safe objective."""
    if not boundary_positives or not replaceable_indices:
        return np.zeros_like(baseline_query, dtype=np.float32)
    device = torch.device(args.device)
    docs = torch.tensor(doc_matrix, dtype=torch.float32, device=device)
    query = torch.tensor(baseline_query, dtype=torch.float32, device=device)
    delta = torch.zeros_like(query, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=args.solve_lr)
    pos = torch.tensor(list(boundary_positives), dtype=torch.long, device=device)
    neg = torch.tensor(list(replaceable_indices), dtype=torch.long, device=device)
    protected = torch.tensor(
        list(protected_indices),
        dtype=torch.long,
        device=device,
    )
    baseline_scores = docs @ query
    for _ in range(max(1, args.solve_steps)):
        scores = docs @ (query + delta)
        pos_scores = scores[pos]
        neg_scores = scores[neg]
        if args.hard_negatives > 0 and int(neg_scores.numel()) > args.hard_negatives:
            neg_scores = torch.topk(neg_scores, k=args.hard_negatives).values
        crossing = F.softplus(
            args.boundary_margin + neg_scores[:, None] - pos_scores[None, :],
        ).mean()
        protected_drop = F.softplus(
            args.protected_margin
            + baseline_scores[protected].detach()
            - scores[protected],
        ).mean()
        regularizer = torch.mean(delta ** 2)
        loss = (
            args.cross_weight * crossing
            + args.protected_drop_weight * protected_drop
            + args.delta_l2_weight * regularizer
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            norm = torch.linalg.vector_norm(delta)
            if float(norm) > args.max_delta_norm:
                delta.mul_(args.max_delta_norm / max(float(norm), 1.0e-12))
    return delta.detach().cpu().numpy().astype(np.float32, copy=False)


def _local_positions(
    *,
    global_indices: Sequence[int],
    solve_indices: np.ndarray,
) -> list[int]:
    lookup = {int(index): pos for pos, index in enumerate(solve_indices.tolist())}
    return [lookup[int(index)] for index in global_indices if int(index) in lookup]


def _accept_update(
    *,
    args: argparse.Namespace,
    baseline_metrics: dict[str, float],
    candidate_metrics: dict[str, float],
) -> tuple[bool, list[str]]:
    checks = {
        'dense_overlap_safe': (
            candidate_metrics['dense_overlap_at_100']
            + args.accept_overlap_drop
            >= baseline_metrics['dense_overlap_at_100']
        ),
        'map_safe': (
            candidate_metrics['map_at_100']
            + args.accept_map_drop
            >= baseline_metrics['map_at_100']
        ),
        'mrr_safe': (
            candidate_metrics['mrr_at_20']
            + args.accept_mrr_drop
            >= baseline_metrics['mrr_at_20']
        ),
        'ndcg_safe': (
            candidate_metrics['ndcg_at_10']
            + args.accept_ndcg_drop
            >= baseline_metrics['ndcg_at_10']
        ),
        'recall_safe': (
            candidate_metrics['recall_at_100']
            >= baseline_metrics['recall_at_100']
        ),
    }
    failed = [key for key, value in checks.items() if not value]
    improved = any(
        candidate_metrics[key] > baseline_metrics[key] + 1.0e-12
        for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10', 'recall_at_100')
    )
    return (not failed and improved), failed


def evaluate_cases(
    *,
    args: argparse.Namespace,
    cases: Sequence[QueryCase],
    split: str,
    tasks: Sequence[Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[int, list[QueryCase]] = {}
    for case in cases:
        grouped.setdefault(case.task_index, []).append(case)
    task_rows = []
    query_rows = []
    counters = {
        'accepted': 0,
        'attempted': 0,
        'boundary_positive_queries': 0,
        'fallback_failed_guard': 0,
        'no_boundary_positive': 0,
    }
    for task_index, task_cases in grouped.items():
        task = tasks[task_index]
        doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
        source_scores: dict[str, list[dict[str, float]]] = {
            'dense_root': [],
            'm549_frozen': [],
            'm653_safe_query': [],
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
            dense_metrics = _query_ranking_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                order=dense_order,
                qrels=qrels,
                scores=dense_scores,
            )
            dense_metrics['dense_overlap_at_100'] = 1.0
            baseline_metrics = _query_ranking_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                order=baseline_order,
                qrels=qrels,
                scores=baseline_scores,
            )
            boundary_positives, protected = _boundary_and_protected(
                baseline_order=baseline_order,
                dense_order=dense_order,
                doc_index=doc_index,
                eval_top_k=args.eval_top_k,
                qrels=qrels,
                top_k=args.boundary_top_k,
            )
            update_status = 'no_boundary_positive'
            failed_checks: list[str] = []
            m653_scores = baseline_scores
            m653_order = baseline_order
            if boundary_positives:
                counters['boundary_positive_queries'] += 1
                solve_indices = _solve_indices(
                    baseline_order=baseline_order,
                    boundary_positives=boundary_positives,
                    candidate_indices=case.candidate_indices,
                    protected_indices=protected,
                    top_k=args.boundary_top_k,
                )
                local_baseline_scores = baseline_scores[solve_indices]
                local_order = top_indices(
                    local_baseline_scores,
                    top_k=args.boundary_top_k,
                )
                tail_start = max(
                    0,
                    int(local_order.shape[0]) - args.replaceable_tail_width,
                )
                labels = np.zeros((int(solve_indices.shape[0]),), dtype=bool)
                global_to_local = {
                    int(index): pos
                    for pos, index in enumerate(solve_indices.tolist())
                }
                for doc_id, value in qrels.items():
                    if value > 0.0 and doc_id in doc_index:
                        pos = global_to_local.get(doc_index[doc_id])
                        if pos is not None:
                            labels[pos] = True
                replaceable_local = [
                    int(pos) for pos in local_order[tail_start:].tolist()
                    if not labels[int(pos)]
                ]
                if not replaceable_local:
                    replaceable_local = [
                        int(pos) for pos in local_order.tolist()
                        if not labels[int(pos)]
                    ]
                boundary_local = _local_positions(
                    global_indices=boundary_positives,
                    solve_indices=solve_indices,
                )
                protected_local = _local_positions(
                    global_indices=protected,
                    solve_indices=solve_indices,
                )
                counters['attempted'] += 1
                delta = solve_support_safe_delta(
                    args=args,
                    baseline_query=baseline_query,
                    boundary_positives=boundary_local,
                    doc_matrix=task.doc_m549[solve_indices],
                    protected_indices=protected_local,
                    replaceable_indices=replaceable_local,
                )
                candidate_query = baseline_query + delta
                candidate_scores = task.doc_m549 @ candidate_query
                candidate_order = top_indices(
                    candidate_scores,
                    top_k=args.eval_top_k,
                )
                candidate_metrics = _query_ranking_metrics(
                    dense_order=dense_order,
                    doc_ids=task.doc_ids,
                    order=candidate_order,
                    qrels=qrels,
                    scores=candidate_scores,
                )
                accepted, failed_checks = _accept_update(
                    args=args,
                    baseline_metrics=baseline_metrics,
                    candidate_metrics=candidate_metrics,
                )
                if accepted:
                    update_status = 'accepted'
                    counters['accepted'] += 1
                    m653_scores = candidate_scores
                    m653_order = candidate_order
                else:
                    update_status = 'fallback_failed_guard'
                    counters['fallback_failed_guard'] += 1
            else:
                counters['no_boundary_positive'] += 1
            m653_metrics = _query_ranking_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                order=m653_order,
                qrels=qrels,
                scores=m653_scores,
            )
            rows = {
                'dense_root': dense_metrics,
                'm549_frozen': baseline_metrics,
                'm653_safe_query': m653_metrics,
            }
            for source, metrics in rows.items():
                source_scores[source].append(metrics)
                query_rows.append({
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                    'failed_checks': failed_checks if source == 'm653_safe_query' else [],
                    'map_at_100': metrics['map_at_100'],
                    'mrr_at_20': metrics['mrr_at_20'],
                    'ndcg_at_10': metrics['ndcg_at_10'],
                    'query_id': query_id,
                    'recall_at_100': metrics['recall_at_100'],
                    'source': source,
                    'split': split,
                    'task': task.task,
                    'update_status': update_status if source == 'm653_safe_query' else '',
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
    macro: dict[str, dict[str, float]] = {}
    if task_rows:
        sources = sorted(task_rows[0]['metrics'])
        for source in sources:
            keys = sorted(task_rows[0]['metrics'][source])
            macro[source] = {
                key: float(np.mean([
                    float(row['metrics'][source][key])
                    for row in task_rows
                ]))
                for key in keys
            }
    return (
        {'macro': macro, 'per_task': task_rows, 'split': split},
        query_rows,
        counters,
    )


def _deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def _decision(
    *,
    all_delta: dict[str, float],
    boundary_delta: dict[str, float],
) -> dict[str, Any]:
    checks = {
        'all_dense_overlap_safe': all_delta.get('dense_overlap_at_100', 0.0) >= -0.001,
        'all_map_non_negative': all_delta.get('map_at_100', 0.0) >= -1.0e-12,
        'all_mrr_non_negative': all_delta.get('mrr_at_20', 0.0) >= -1.0e-12,
        'all_ndcg_non_negative': all_delta.get('ndcg_at_10', 0.0) >= -1.0e-12,
        'boundary_dense_overlap_safe': (
            boundary_delta.get('dense_overlap_at_100', 0.0) >= -0.001
        ),
        'boundary_map_non_negative': (
            boundary_delta.get('map_at_100', 0.0) >= -1.0e-12
        ),
        'boundary_ndcg_non_negative': (
            boundary_delta.get('ndcg_at_10', 0.0) >= -1.0e-12
        ),
        'boundary_recall_positive': (
            boundary_delta.get('recall_at_100', 0.0) > 0.0
        ),
    }
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': {
            'all': all_delta,
            'boundary': boundary_delta,
        },
        'failed_checks': failed,
        'status': 'support_safe_passed' if not failed else 'support_safe_failed',
    }


def render_metric_table(macro: dict[str, dict[str, float]]) -> list[str]:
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


def render_reports(
    *,
    output_md: Path,
    payload: dict[str, Any],
    report_root: Path,
) -> None:
    lines = [
        '# M653 / P1.17 Support-Safe Query Update',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '## Counters',
        '',
        '```json',
        json.dumps(payload['counters'], indent=2, sort_keys=True),
        '```',
        '',
        '## Test Boundary Macro',
        '',
        *render_metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *render_metric_table(payload['splits']['test']['macro']),
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ]
    output_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    report = [
        '# M653 / P1.17 Support-Safe Query Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'M653 tests deterministic per-query deltas before adding model',
        'capacity.  A candidate update is accepted only if it does not regress',
        'dense overlap, Recall, MAP, NDCG, or MRR for that query.  Failed',
        'updates fall back to frozen M549.',
        '',
        '## Counters',
        '',
        '```json',
        json.dumps(payload['counters'], indent=2, sort_keys=True),
        '```',
        '',
        '## Test Boundary Macro',
        '',
        *render_metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *render_metric_table(payload['splits']['test']['macro']),
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
        '',
        '## Conclusion',
        '',
        _conclusion(payload),
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m653-p1p17-support-safe-query-report.md').write_text(
        '\n'.join(report) + '\n',
        encoding='utf-8',
    )


def _conclusion(payload: dict[str, Any]) -> str:
    decision = payload['decision']
    counters = payload['counters']['test_boundary']
    if decision['status'] == 'support_safe_passed':
        return (
            'M653 found support-safe crossing.  The next step is to convert '
            'the deterministic delta pattern into a query compiler target.'
        )
    if counters.get('accepted', 0) == 0:
        return (
            'M653 found no accepted support-safe boundary updates.  This '
            'suggests the current local query delta space cannot cross top100 '
            'without violating at least one safety guard.'
        )
    return (
        'M653 found some accepted safe updates, but not enough to pass the '
        'aggregate boundary recall gate.  Inspect accepted query features '
        'before deciding whether to train a compiler.'
    )


def main() -> int:
    started = time.perf_counter()
    args = parse_args()
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    all_cases, boundary_cases, audit = m638.build_boundary_cases(tasks, args=args)
    split_reports = {}
    boundary_reports = {}
    counters = {}
    query_rows = []
    for split in ('dev', 'test'):
        split_report, rows, split_counters = evaluate_cases(
            args=args,
            cases=all_cases[split],
            split=split,
            tasks=tasks,
        )
        boundary_report, boundary_rows, boundary_counters = evaluate_cases(
            args=args,
            cases=boundary_cases[split],
            split=f'{split}_boundary',
            tasks=tasks,
        )
        split_reports[split] = split_report
        boundary_reports[split] = boundary_report
        counters[split] = split_counters
        counters[f'{split}_boundary'] = boundary_counters
        query_rows.extend(rows)
        query_rows.extend(boundary_rows)
    test_base = split_reports['test']['macro'].get('m549_frozen', {})
    test_candidate = split_reports['test']['macro'].get('m653_safe_query', {})
    boundary_base = boundary_reports['test']['macro'].get('m549_frozen', {})
    boundary_candidate = boundary_reports['test']['macro'].get('m653_safe_query', {})
    decision = _decision(
        all_delta=_deltas(test_base, test_candidate),
        boundary_delta=_deltas(boundary_base, boundary_candidate),
    )
    rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {'query_rows': str(rows_path)},
        'audit': audit,
        'baseline_source': 'm549_frozen',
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
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'schema': 'm653_support_safe_query_update_v1',
        'splits': split_reports,
        'boundary_splits': boundary_reports,
        'tasks': [task.task for task in tasks],
    }
    json_path = output_root / f'{args.run_name}.json'
    md_path = output_root / f'{args.run_name}.md'
    write_json(json_path, payload)
    render_reports(output_md=md_path, payload=payload, report_root=args.report_root)
    log(f'wrote {json_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
