#!/usr/bin/env python3
"""Export M754 qrels-free global proposal context rows.

M745-M752 showed that native candidate-context features are useful, but their
attempt pool was still generated from qrels-known boundary positives.  M754
freezes a global proposal set from dev accepted attempts, then replays those
fixed coordinate x scale proposals on dev/test queries.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m638_boundary_positive_query_compiler as m638  # noqa: E402
from audit_m654_coordinate_feasibility import (  # noqa: E402
    query_metrics,
    score_context_features,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
    write_json,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    QueryCase,
    load_tasks,
    top_indices,
)
from probe_m653_support_safe_query_update import _accept_update  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path('runs/m754_global_proposal_context_v1')
DEFAULT_RUN_NAME = 'm754_global_proposal_context_shared15'
DEFAULT_PROPOSAL_ROWS = Path(
    'runs/m749_context_scale_export_shared15_v1/scale_rows.jsonl',
)
DEFAULT_TASKS = (
    'arguana,climate-fever,cqadupstack,dbpedia-entity,fever,fiqa,'
    'hotpotqa,msmarco,nfcorpus,nq,quora,scidocs,scifact,trec-covid,'
    'webis-touche2020'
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
    parser = argparse.ArgumentParser(
        description='Export M754 global proposal context rows.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--proposal-rows', type=Path, default=DEFAULT_PROPOSAL_ROWS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--proposal-top-n', type=int, default=64)
    parser.add_argument('--proposal-source-split', default='dev')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--accept-overlap-drop', type=float, default=0.0)
    parser.add_argument('--accept-map-drop', type=float, default=0.0)
    parser.add_argument('--accept-ndcg-drop', type=float, default=0.0)
    parser.add_argument('--accept-mrr-drop', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=7541)
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def proposal_key(row: dict[str, Any]) -> tuple[int, float, float]:
    return int(row['dim']), float(row['direction']), float(row['scale'])


def build_proposals(args: argparse.Namespace) -> list[dict[str, Any]]:
    counts: Counter[tuple[int, float, float]] = Counter()
    best_counts: Counter[tuple[int, float, float]] = Counter()
    for row in iter_jsonl(args.proposal_rows):
        if str(row['split']) != args.proposal_source_split:
            continue
        if bool(row.get('accepted', False)):
            counts[proposal_key(row)] += 1
        if bool(row.get('selected_accepted_scale', False)):
            best_counts[proposal_key(row)] += 1
    ranked = sorted(
        counts,
        key=lambda key: (
            -best_counts[key],
            -counts[key],
            key[0],
            key[1],
            key[2],
        ),
    )
    proposals = []
    for dim, direction, scale in ranked[:args.proposal_top_n]:
        proposals.append({
            'accepted_train_count': int(counts[(dim, direction, scale)]),
            'best_train_count': int(best_counts[(dim, direction, scale)]),
            'dim': int(dim),
            'direction': float(direction),
            'scale': float(scale),
        })
    return proposals


def metric_row(row: dict[str, Any]) -> dict[str, float]:
    return {key: float(row.get(key, 0.0)) for key in METRICS}


def metric_delta(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {key: candidate[key] - baseline[key] for key in METRICS}


def mean_metric(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRICS} | {'query_count': 0}
    output = {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in METRICS
    }
    output['query_count'] = len(rows)
    return output


def emit_split(
    *,
    args: argparse.Namespace,
    cases: Sequence[QueryCase],
    output_scale_rows: Path,
    proposals: Sequence[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    split: str,
    tasks: Sequence[Any],
) -> dict[str, Any]:
    counters = {
        'accepted_attempts': 0,
        'attempts': 0,
        'queries': 0,
    }
    baseline_metric_rows = []
    oracle_metric_rows = []
    scale_records = []
    grouped: dict[int, list[QueryCase]] = defaultdict(list)
    for case in cases:
        grouped[case.task_index].append(case)
    for task_index, task_cases in grouped.items():
        task = tasks[task_index]
        for case in task_cases:
            query_id = task.query_ids[case.query_index]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            counters['queries'] += 1
            dense_scores = task.doc_root @ task.query_root[case.query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            baseline_query = task.query_m549[case.query_index]
            baseline_scores = task.doc_m549 @ baseline_query
            baseline_metrics = query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=baseline_scores,
            )
            baseline_metric_rows.append(metric_row({
                'candidate_upper_bound': baseline_metrics['recall_at_1000'],
                **baseline_metrics,
            }))
            best: dict[str, Any] | None = None
            for proposal in proposals:
                dim = int(proposal['dim'])
                if dim >= task.doc_m549.shape[1]:
                    continue
                direction = float(proposal['direction'])
                scale = float(proposal['scale'])
                column = task.doc_m549[:, dim].astype(np.float32, copy=False)
                scores = baseline_scores + scale * direction * column
                metrics = query_metrics(
                    dense_order=dense_order,
                    doc_ids=task.doc_ids,
                    qrels=qrels,
                    scores=scores,
                )
                accepted, failed = _accept_update(
                    args=args,
                    baseline_metrics=baseline_metrics,
                    candidate_metrics=metrics,
                )
                score = (
                    metrics['recall_at_100'] - baseline_metrics['recall_at_100'],
                    metrics['map_at_100'] - baseline_metrics['map_at_100'],
                    metrics['dense_overlap_at_100'],
                )
                context = score_context_features(baseline_scores, scores)
                record = {
                    'accepted': bool(accepted),
                    'accepted_train_count': int(proposal['accepted_train_count']),
                    'best_train_count': int(proposal['best_train_count']),
                    'candidate_upper_bound': float(metrics['recall_at_1000']),
                    'dense_overlap_at_100': float(metrics['dense_overlap_at_100']),
                    'dim': dim,
                    'direction': direction,
                    'failed_checks': failed,
                    'map_at_100': float(metrics['map_at_100']),
                    'mrr_at_20': float(metrics['mrr_at_20']),
                    'ndcg_at_10': float(metrics['ndcg_at_10']),
                    'query_id': query_id,
                    'recall_at_100': float(metrics['recall_at_100']),
                    'scale': scale,
                    'selected_accepted_scale': False,
                    'split': split,
                    'task': task.task,
                    **context,
                }
                scale_records.append(record)
                counters['attempts'] += 1
                counters['accepted_attempts'] += int(accepted)
                if accepted and (best is None or score > best['score']):
                    best = {'record': record, 'score': score}
            if best is not None:
                best['record']['selected_accepted_scale'] = True
                oracle_metric_rows.append(metric_row(best['record']))
            else:
                oracle_metric_rows.append(baseline_metric_rows[-1])
            query_rows.extend([
                {
                    'candidate_upper_bound': baseline_metrics['recall_at_1000'],
                    'dense_overlap_at_100': baseline_metrics['dense_overlap_at_100'],
                    'map_at_100': baseline_metrics['map_at_100'],
                    'mrr_at_20': baseline_metrics['mrr_at_20'],
                    'ndcg_at_10': baseline_metrics['ndcg_at_10'],
                    'query_id': query_id,
                    'recall_at_100': baseline_metrics['recall_at_100'],
                    'source': 'm549_frozen',
                    'split': split,
                    'task': task.task,
                },
                {
                    **(metric_row(best['record']) if best is not None else baseline_metric_rows[-1]),
                    'query_id': query_id,
                    'source': 'm654_coord_safe',
                    'split': split,
                    'task': task.task,
                },
            ])
    with output_scale_rows.open('a', encoding='utf-8') as handle:
        for row in scale_records:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    return {
        'baseline': mean_metric(baseline_metric_rows),
        'counters': counters,
        'oracle': mean_metric(oracle_metric_rows),
        'oracle_delta': metric_delta(
            mean_metric(baseline_metric_rows),
            mean_metric(oracle_metric_rows),
        ),
        'split': split,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    scale_rows_path = args.output_root / 'scale_rows.jsonl'
    query_rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    scale_rows_path.parent.mkdir(parents=True, exist_ok=True)
    scale_rows_path.write_text('', encoding='utf-8')
    proposals = build_proposals(args)
    tasks = load_tasks(args)
    all_cases, _, _ = m638.build_boundary_cases(tasks, args=args)
    query_rows: list[dict[str, Any]] = []
    split_reports = {
        split: emit_split(
            args=args,
            cases=all_cases[split],
            output_scale_rows=scale_rows_path,
            proposals=proposals,
            query_rows=query_rows,
            split=split,
            tasks=tasks,
        )
        for split in ('dev', 'test')
    }
    with query_rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'config': {
            'proposal_rows': str(args.proposal_rows),
            'proposal_source_split': args.proposal_source_split,
            'proposal_top_n': args.proposal_top_n,
            'query_rows': str(query_rows_path),
            'scale_rows': str(scale_rows_path),
        },
        'outputs': {
            'json': str(output_root / f'{args.run_name}.json'),
            'query_rows': str(query_rows_path),
            'scale_rows': str(scale_rows_path),
        },
        'proposals': proposals,
        'schema': 'm754_global_proposal_context_export_v1',
        'splits': split_reports,
    }
    write_json(output_root / f'{args.run_name}.json', payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'dev_attempts': payload['splits']['dev']['counters']['attempts'],
        'proposal_top_n': payload['config']['proposal_top_n'],
        'schema': payload['schema'],
        'test_attempts': payload['splits']['test']['counters']['attempts'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
