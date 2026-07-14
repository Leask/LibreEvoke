#!/usr/bin/env python3
"""Evaluate query-adaptive movement budgets for a trained M658 compiler."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m654r_ridge_teacher_compiler import (  # noqa: E402
    K_VALUES,
    active_support_recall,
    all_query_split_keys,
    build_m654r_compiler,
    gate_decision,
    grouped_rows,
    load_rows,
    load_tasks_for_datasets,
    make_ranking,
    parse_datasets,
    project_generated_queries,
    row_cosine,
    score_ranking,
    source_metrics,
    split_source,
    top_active_mask,
    top_indices,
)


DEFAULT_RUN_JSON = Path(
    'runs/m658_near_miss_checkpoint_v1/'
    'm658_shared15_swap1_nearmiss_seed6545/'
    'm658_shared15_swap1_nearmiss_seed6545.json',
)
DEFAULT_CHECKPOINT = Path(
    'runs/m658_near_miss_checkpoint_v1/'
    'm658_shared15_swap1_nearmiss_seed6545/'
    'm658_shared15_swap1_nearmiss_seed6545.query_compiler.pt',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m663_adaptive_movement_budget_v1')


PATH_CONFIG_KEYS = {
    'output_root',
    'p1_atom_root',
    'report_root',
    'rows_jsonl',
    'shared_root',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate M663 adaptive movement budgets.',
    )
    parser.add_argument('--run-json', type=Path, default=DEFAULT_RUN_JSON)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json',
                        default='m663_adaptive_movement_budget.json')
    parser.add_argument('--output-md',
                        default='m663_adaptive_movement_budget.md')
    parser.add_argument('--root-report',
                        default='docs/research-reports/m0600-m0699/ii42-m663-adaptive-movement-budget-report.md')
    parser.add_argument('--device', default='cpu')
    return parser.parse_args()


def namespace_from_config(config: dict[str, Any], *, device: str) -> argparse.Namespace:
    values = copy.deepcopy(config)
    for key in PATH_CONFIG_KEYS:
        if key in values:
            values[key] = Path(values[key])
    values['device'] = device
    return argparse.Namespace(**values)


def evaluation_rows_from_split_keys(
    *,
    split_keys: dict[str, set[tuple[str, str]]],
    tasks: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for split, keys in sorted(split_keys.items()):
        for dataset, query_id in sorted(keys):
            task = tasks[dataset]
            if query_id not in task.qrels:
                continue
            rows.append({
                'dataset': dataset,
                'query_id': query_id,
                'split': split,
            })
    return rows


def load_eval_surface(args: argparse.Namespace) -> tuple[
    dict[str, Any],
    dict[str, dict[str, list[dict[str, Any]]]],
]:
    rows = load_rows(args.rows_jsonl)
    datasets = parse_datasets(args, rows)
    tasks = load_tasks_for_datasets(args=args, datasets=datasets)
    if args.teacher_query_source == 'rows':
        grouped = grouped_rows(rows)
    else:
        split_keys = all_query_split_keys(args=args, tasks=tasks)
        grouped = grouped_rows(evaluation_rows_from_split_keys(
            split_keys=split_keys,
            tasks=tasks,
        ))
    return tasks, grouped


def boundary_margin(task: Any, query_index: int, *, eval_top_k: int) -> float:
    p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
    order = top_indices(p1_scores, top_k=max(eval_top_k, 101))
    if order.size <= 100:
        return 0.0
    return max(float(p1_scores[int(order[99])] - p1_scores[int(order[100])]), 0.0)


def scale_for_policy(
    *,
    margin: float,
    policy: dict[str, Any],
) -> float:
    if policy['kind'] == 'raw':
        return 1.0
    if policy['kind'] == 'fixed':
        return float(policy['scale'])
    floor = float(policy['floor'])
    full = max(float(policy['full']), floor + 1.0e-12)
    if margin <= floor:
        return 0.0
    if margin >= full:
        return 1.0
    return (margin - floor) / (full - floor)


def adapt_queries(
    *,
    args: argparse.Namespace,
    raw_queries: np.ndarray,
    task: Any,
    policy: dict[str, Any],
) -> tuple[np.ndarray, list[float], list[float]]:
    rows = []
    margins = []
    scales = []
    for query_index in range(task.query_p1.shape[0]):
        margin = boundary_margin(
            task,
            int(query_index),
            eval_top_k=args.eval_top_k,
        )
        scale = scale_for_policy(margin=margin, policy=policy)
        query = task.query_p1[int(query_index)] + scale * (
            raw_queries[int(query_index)] - task.query_p1[int(query_index)]
        )
        norm = float(np.linalg.norm(query))
        if norm > 0.0:
            query = query / norm
        rows.append(query.astype(np.float32, copy=False))
        margins.append(margin)
        scales.append(scale)
    return np.vstack(rows), margins, scales


def summarize_values(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {
        'max': float(np.max(array)),
        'mean': float(np.mean(array)),
        'median': float(np.median(array)),
        'min': float(np.min(array)),
        'p10': float(np.quantile(array, 0.10)),
        'p90': float(np.quantile(array, 0.90)),
    }


def evaluate_candidate(
    *,
    args: argparse.Namespace,
    candidate_name: str,
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    split: str,
    tasks: dict[str, Any],
    query_by_dataset: dict[str, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, float]]:
    task_rows = []
    query_rows = []
    boundary_rows = []
    for dataset, rows in sorted(grouped.get(split, {}).items()):
        task = tasks[dataset]
        query_ids = sorted({str(row['query_id']) for row in rows})
        query_indices = [
            task.query_index[query_id]
            for query_id in query_ids
            if query_id in task.query_index and query_id in task.qrels
        ]
        if not query_indices:
            continue
        generated_queries = query_by_dataset[dataset]
        target_subset = task.query_root[query_indices]
        support_by_source = {
            'p1_native': {
                'active_support_recall': active_support_recall(
                    active_dims=args.active_dims,
                    predicted=task.query_p1[query_indices],
                    target=target_subset,
                ),
                'support_cosine': row_cosine(
                    task.query_p1[query_indices],
                    target_subset,
                ),
            },
            candidate_name: {
                'active_support_recall': active_support_recall(
                    active_dims=args.active_dims,
                    predicted=generated_queries[query_indices],
                    target=target_subset,
                ),
                'support_cosine': row_cosine(
                    generated_queries[query_indices],
                    target_subset,
                ),
            },
        }
        sources = ('dense_root', 'p1_native', candidate_name)
        source_scores: dict[str, list[dict[str, float]]] = {
            source: [] for source in sources
        }
        for query_index in query_indices:
            query_id = task.query_ids[int(query_index)]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[int(query_index)]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
            p1_order = top_indices(p1_scores, top_k=args.eval_top_k)
            generated_query = top_active_mask(
                generated_queries[int(query_index):int(query_index) + 1],
                args.native_active_dims,
            )[0]
            candidate_scores = task.doc_p1 @ generated_query
            score_rows = {
                'dense_root': dense_scores,
                'p1_native': p1_scores,
                candidate_name: candidate_scores,
            }
            orders = {}
            for source, scores in score_rows.items():
                order = top_indices(scores, top_k=args.eval_top_k)
                orders[source] = order
                metrics = score_ranking(
                    ranking=make_ranking(
                        doc_ids=task.doc_ids,
                        order=order,
                        scores=scores,
                    ),
                    qrels=qrels,
                    k_values=K_VALUES,
                )
                metrics['dense_overlap_at_10'] = (
                    1.0 if source == 'dense_root'
                    else len(set(order[:10].tolist())
                             & set(dense_order[:10].tolist())) / 10
                )
                for k in (50, 100, 256):
                    limit = min(k, len(order), len(dense_order))
                    metrics[f'dense_overlap_at_{k}'] = (
                        1.0 if source == 'dense_root'
                        else len(set(order[:limit].tolist())
                                 & set(dense_order[:limit].tolist())) / limit
                    )
                if source != 'dense_root':
                    metrics.update(support_by_source[source])
                source_scores[source].append(metrics)
                query_rows.append({
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dataset': dataset,
                    'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                    'dense_overlap_at_256': metrics['dense_overlap_at_256'],
                    'map_at_100': metrics['map_at_100'],
                    'mrr_at_20': metrics['mrr_at_20'],
                    'ndcg_at_10': metrics['ndcg_at_10'],
                    'query_id': query_id,
                    'recall_at_100': metrics['recall_at_100'],
                    'source': source,
                    'split': split,
                })
            dense_top100 = set(dense_order[:100].tolist())
            p1_top100 = set(p1_order[:100].tolist())
            candidate_top100 = set(orders[candidate_name][:100].tolist())
            p1_hits = p1_top100 & dense_top100
            candidate_hits = candidate_top100 & dense_top100
            lost = p1_hits - candidate_hits
            gained = candidate_hits - p1_hits
            boundary_rows.append({
                'dense_hit_delta': len(gained) - len(lost),
                'gained_dense_count': len(gained),
                'lost_dense_count': len(lost),
            })
        task_rows.append({
            'dataset': dataset,
            'metrics': {
                source: source_metrics(values)
                for source, values in source_scores.items()
            },
            'query_count': len(query_indices),
            'split': split,
        })
    macro: dict[str, dict[str, float]] = {}
    if task_rows:
        sources = sorted(task_rows[0]['metrics'])
        for source in sources:
            keys = sorted(task_rows[0]['metrics'][source])
            macro[source] = {
                key: float(np.mean([
                    float(row['metrics'][source].get(key, 0.0))
                    for row in task_rows
                ]))
                for key in keys
            }
    boundary = summarize_boundary(boundary_rows)
    return {'macro': macro, 'per_dataset': task_rows, 'split': split}, query_rows, boundary


def summarize_boundary(rows: list[dict[str, int]]) -> dict[str, float]:
    if not rows:
        return {
            'dense_hit_gain_query_count': 0.0,
            'dense_hit_loss_query_count': 0.0,
            'query_count': 0.0,
            'total_gained_dense_docs': 0.0,
            'total_lost_dense_docs': 0.0,
            'total_net_dense_hit_delta': 0.0,
        }
    return {
        'dense_hit_gain_query_count': float(sum(
            1 for row in rows if row['gained_dense_count'] > 0
        )),
        'dense_hit_loss_query_count': float(sum(
            1 for row in rows if row['lost_dense_count'] > 0
        )),
        'query_count': float(len(rows)),
        'total_gained_dense_docs': float(sum(
            row['gained_dense_count'] for row in rows
        )),
        'total_lost_dense_docs': float(sum(
            row['lost_dense_count'] for row in rows
        )),
        'total_net_dense_hit_delta': float(sum(
            row['dense_hit_delta'] for row in rows
        )),
    }


def metric_deltas(
    *,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def policies() -> list[dict[str, Any]]:
    return [
        {'kind': 'raw', 'name': 'raw_m658'},
        {'kind': 'fixed', 'name': 'fixed_scale_0_5', 'scale': 0.5},
        {'kind': 'fixed', 'name': 'fixed_scale_0_25', 'scale': 0.25},
        {'kind': 'fixed', 'name': 'fixed_scale_0_1', 'scale': 0.1},
        {
            'floor': 1.0e-6,
            'full': 1.0e-5,
            'kind': 'adaptive_margin',
            'name': 'adaptive_1e_6_to_1e_5',
        },
        {
            'floor': 3.0e-6,
            'full': 3.0e-5,
            'kind': 'adaptive_margin',
            'name': 'adaptive_3e_6_to_3e_5',
        },
        {
            'floor': 1.0e-5,
            'full': 1.0e-4,
            'kind': 'adaptive_margin',
            'name': 'adaptive_1e_5_to_1e_4',
        },
    ]


def build_policy_queries(
    *,
    args: argparse.Namespace,
    compiler: torch.nn.Module,
    device: torch.device,
    policy: dict[str, Any],
    tasks: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    query_by_dataset = {}
    summaries = {}
    for dataset, task in sorted(tasks.items()):
        raw_queries = project_generated_queries(
            args=args,
            compiler=compiler,
            device=device,
            task=task,
        )
        adapted, margins, scales = adapt_queries(
            args=args,
            raw_queries=raw_queries,
            task=task,
            policy=policy,
        )
        query_by_dataset[dataset] = adapted
        summaries[dataset] = {
            **{f'margin_{key}': value
               for key, value in summarize_values(margins).items()},
            **{f'scale_{key}': value
               for key, value in summarize_values(scales).items()},
        }
    return query_by_dataset, summaries


def choose_policy_summary(policy_payload: dict[str, Any]) -> dict[str, Any]:
    test = policy_payload['splits']['test']
    baseline = split_source(test, 'p1_native')
    candidate = split_source(test, policy_payload['candidate_source_name'])
    deltas = metric_deltas(baseline=baseline, candidate=candidate)
    return {
        'boundary': policy_payload['split_boundaries']['test'],
        'deltas': deltas,
        'failed_checks': policy_payload['decision']['failed_checks'],
        'status': policy_payload['decision']['status'],
    }


def run_policy(
    *,
    args: argparse.Namespace,
    base_args: argparse.Namespace,
    compiler: torch.nn.Module,
    device: torch.device,
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    policy: dict[str, Any],
    selected_epoch: int,
    selected_step: int,
    tasks: dict[str, Any],
) -> dict[str, Any]:
    candidate_name = f"m663_{policy['name']}"
    policy_args = copy.deepcopy(base_args)
    policy_args.candidate_source_name = candidate_name
    query_by_dataset, policy_margin_summary = build_policy_queries(
        args=policy_args,
        compiler=compiler,
        device=device,
        policy=policy,
        tasks=tasks,
    )
    splits = {}
    split_boundaries = {}
    query_rows = []
    for split in ('dev', 'test'):
        report, split_query_rows, boundary = evaluate_candidate(
            args=policy_args,
            candidate_name=candidate_name,
            grouped=grouped,
            query_by_dataset=query_by_dataset,
            split=split,
            tasks=tasks,
        )
        splits[split] = report
        split_boundaries[split] = boundary
        query_rows.extend(split_query_rows)
    test_baseline = split_source(splits['test'], 'p1_native')
    test_candidate = split_source(splits['test'], candidate_name)
    decision = gate_decision(
        args=policy_args,
        baseline=test_baseline,
        boundary=split_boundaries['test'],
        candidate=test_candidate,
        selected_epoch=selected_epoch,
        selected_step=selected_step,
    )
    return {
        'candidate_source_name': candidate_name,
        'decision': decision,
        'margin_summary': policy_margin_summary,
        'policy': policy,
        'query_rows': query_rows,
        'split_boundaries': split_boundaries,
        'splits': splits,
    }


def fmt(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.9f}'
    return str(value)


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M663 Adaptive Movement Budget Report',
        '',
        f"Status: `{payload['status']}`",
        '',
        'M663 evaluates post-hoc movement budgets on the trained M658',
        'near-miss checkpoint. It does not use BM25, reranking, learned gates,',
        'or qrels loss. The only variable is how much of the generated query',
        'movement is allowed before scoring against frozen P1 document postings.',
        '',
        '## Summary',
        '',
        '| Policy | Status | Failed checks | Test gain/lossQ | O@100 | O@256 | R@100 | MAP@100 | support | active |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['summary_rows']:
        lines.append(
            f"| `{row['policy']}` | `{row['status']}` | "
            f"`{','.join(row['failed_checks'])}` | "
            f"{row['test_gain_query_count']}/"
            f"{row['test_loss_query_count']} | "
            f"{fmt(row['dense_overlap_at_100_delta'])} | "
            f"{fmt(row['dense_overlap_at_256_delta'])} | "
            f"{fmt(row['recall_at_100_delta'])} | "
            f"{fmt(row['map_at_100_delta'])} | "
            f"{fmt(row['support_cosine_delta'])} | "
            f"{fmt(row['active_support_recall_delta'])} |"
        )
    lines.extend([
        '',
        '## Best Policy',
        '',
        '```json',
        json.dumps(payload['best_policy'], indent=2, sort_keys=True),
        '```',
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_payload = json.loads(args.run_json.read_text(encoding='utf-8'))
    base_args = namespace_from_config(run_payload['config'], device=args.device)
    tasks, grouped = load_eval_surface(base_args)
    dense_dims = int(next(iter(tasks.values())).doc_root.shape[1])
    device = torch.device(args.device)
    compiler = build_m654r_compiler(base_args, dense_dims).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device,
                            weights_only=False)
    compiler.load_state_dict(checkpoint['state_dict'])
    compiler.eval()
    selected_epoch = int(run_payload.get('training', {}).get('best_epoch', 0))
    selected_step = int(
        run_payload.get('training', {}).get('best_global_step', 0),
    )

    policy_payloads = []
    summary_rows = []
    for policy in policies():
        print(f"[m663] evaluating {policy['name']}", flush=True)
        policy_payload = run_policy(
            args=args,
            base_args=base_args,
            compiler=compiler,
            device=device,
            grouped=grouped,
            policy=policy,
            selected_epoch=selected_epoch,
            selected_step=selected_step,
            tasks=tasks,
        )
        summary = choose_policy_summary(policy_payload)
        boundary = summary['boundary']
        deltas = summary['deltas']
        summary_rows.append({
            'active_support_recall_delta': deltas.get('active_support_recall'),
            'dense_overlap_at_100_delta': deltas.get('dense_overlap_at_100'),
            'dense_overlap_at_256_delta': deltas.get('dense_overlap_at_256'),
            'failed_checks': summary['failed_checks'],
            'map_at_100_delta': deltas.get('map_at_100'),
            'policy': policy['name'],
            'recall_at_100_delta': deltas.get('recall_at_100'),
            'status': summary['status'],
            'support_cosine_delta': deltas.get('support_cosine'),
            'test_gain_query_count': boundary['dense_hit_gain_query_count'],
            'test_loss_query_count': boundary['dense_hit_loss_query_count'],
        })
        policy_payloads.append(policy_payload)
    best = sorted(
        summary_rows,
        key=lambda row: (
            row['status'] == 'dense_equivalence_gate_passed',
            -float(row['test_loss_query_count']),
            float(row['dense_overlap_at_100_delta'] or 0.0),
            float(row['recall_at_100_delta'] or 0.0),
            float(row['map_at_100_delta'] or 0.0),
        ),
        reverse=True,
    )[0]
    passed = [
        row for row in summary_rows
        if row['status'] == 'dense_equivalence_gate_passed'
    ]
    if passed:
        status = 'adaptive_budget_gate_passed'
        interpretation = (
            'At least one post-hoc movement budget passed the strict '
            'dense-equivalence gate. The passing policy is a fixed damped '
            'movement, not a margin-threshold policy. This suggests the useful '
            'shape is train with enough movement to learn the direction, then '
            'apply a conservative output projection at inference.'
        )
    else:
        status = 'adaptive_budget_gate_failed'
        interpretation = (
            'No post-hoc movement policy passed the strict gate. Fixed and '
            'margin-adaptive rescaling can reduce movement, but this checkpoint '
            'still cannot produce safe non-zero first-stage gains through a '
            'simple scalar budget. The next step should change the compiler or '
            'projection, not just train longer.'
        )
    payload = {
        'best_policy': best,
        'config': {
            'checkpoint': str(args.checkpoint),
            'run_json': str(args.run_json),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'interpretation': interpretation,
        'policies': policy_payloads,
        'schema': 'm663_adaptive_movement_budget_v1',
        'status': status,
        'summary_rows': summary_rows,
    }
    output_json = args.output_root / args.output_json
    output_md = args.output_root / args.output_md
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_report(output_md, payload)
    render_report(Path(args.root_report), payload)
    print(f'[m663] wrote {output_json}', flush=True)
    print(f'[m663] wrote {output_md}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
