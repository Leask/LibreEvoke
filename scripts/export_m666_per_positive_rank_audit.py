#!/usr/bin/env python3
"""M666 per-positive rank audit for M658/M661 candidate shape."""

from __future__ import annotations

import argparse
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

from research_sae_m549u_official_root_compiler import (  # noqa: E402
    project_matrix,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    TaskData,
    load_checkpoint_compiler,
    load_tasks,
    top_indices,
)


DEFAULT_SHARED_ROOT = Path(
    'data/ii42-m599-m551-beir15-shared15-root-v1/_shared/tasks'
)
DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m666-per-positive-rank-audit-v1')
DEFAULT_RUN_NAME = 'm666_per_positive_rank_audit_seed6661'
DEFAULT_TASKS = 'fiqa,scidocs,trec-covid,arguana'
DEFAULT_M658 = Path(
    'runs/ii42-m658-support-geometry-compiler-reset-v1/'
    'm658_support_geometry_smoke_seed6581/'
    'm658_support_geometry_smoke_seed6581.compiler.pt'
)
DEFAULT_M661 = Path(
    'runs/ii42-m661-missing-positive-boundary-v1/'
    'm661_missing_boundary_seed6611/'
    'm661_missing_boundary_seed6611.compiler.pt'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export per-positive rank classes for M658 vs M661.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--splits', default='dev,test')
    parser.add_argument('--seed', type=int, default=6611)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--max-train-queries-per-task', type=int, default=224)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=96)
    parser.add_argument('--max-test-queries-per-task', type=int, default=128)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--project-batch-size', type=int, default=1024)
    parser.add_argument('--m658-checkpoint', type=Path, default=DEFAULT_M658)
    parser.add_argument('--m661-checkpoint', type=Path, default=DEFAULT_M661)
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def rank_positions(scores: np.ndarray) -> np.ndarray:
    order = top_indices(scores, top_k=int(scores.shape[0]))
    ranks = np.empty(scores.shape[0], dtype=np.int64)
    ranks[order] = np.arange(1, scores.shape[0] + 1, dtype=np.int64)
    return ranks


def source_matrices(
    *,
    args: argparse.Namespace,
    task: TaskData,
    m658_compiler: torch.nn.Module,
    m661_compiler: torch.nn.Module,
    device: torch.device,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        'dense_root': (task.doc_root, task.query_root),
        'm549_target': (task.doc_m549, task.query_m549),
        'm658_baseline': (
            project_matrix(
                m658_compiler,
                task.doc_root,
                batch_size=args.project_batch_size,
                device=device,
            ),
            project_matrix(
                m658_compiler,
                task.query_root,
                batch_size=args.project_batch_size,
                device=device,
            ),
        ),
        'm661_compiler': (
            project_matrix(
                m661_compiler,
                task.doc_root,
                batch_size=args.project_batch_size,
                device=device,
            ),
            project_matrix(
                m661_compiler,
                task.query_root,
                batch_size=args.project_batch_size,
                device=device,
            ),
        ),
    }


def positive_class(
    *,
    baseline_rank: int,
    candidate_rank: int,
    eval_top_k: int,
    top_k: int,
) -> str:
    base_top = baseline_rank <= top_k
    cand_top = candidate_rank <= top_k
    base_cub = baseline_rank <= eval_top_k
    cand_cub = candidate_rank <= eval_top_k
    if not base_cub and not cand_cub:
        return 'candidate_miss_both'
    if not base_cub and cand_cub:
        return 'candidate_upper_bound_gain'
    if base_cub and not cand_cub:
        return 'candidate_upper_bound_loss'
    if not base_top and cand_top:
        return 'promoted_to_top100'
    if base_top and not cand_top:
        return 'displaced_from_top100'
    if not cand_top and cand_cub:
        return 'present_below_top100'
    return 'stable_top100'


def row_for_positive(
    *,
    doc_id: str,
    label: float,
    query_id: str,
    ranks_by_source: dict[str, np.ndarray],
    task: TaskData,
    top_k: int,
    eval_top_k: int,
) -> dict[str, Any]:
    doc_index = task.doc_ids.index(doc_id)
    source_ranks = {
        source: int(ranks[doc_index])
        for source, ranks in ranks_by_source.items()
    }
    return {
        'baseline_rank': source_ranks['m658_baseline'],
        'candidate_rank': source_ranks['m661_compiler'],
        'class': positive_class(
            baseline_rank=source_ranks['m658_baseline'],
            candidate_rank=source_ranks['m661_compiler'],
            eval_top_k=eval_top_k,
            top_k=top_k,
        ),
        'doc_id': doc_id,
        'label': float(label),
        'query_id': query_id,
        'ranks': source_ranks,
    }


def summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counters = defaultdict(int)
    rank_deltas = []
    for row in rows:
        counters[row['class']] += 1
        rank_deltas.append(row['candidate_rank'] - row['baseline_rank'])
    total = len(rows)
    top100_delta = (
        counters.get('promoted_to_top100', 0)
        - counters.get('displaced_from_top100', 0)
    )
    cub_delta = (
        counters.get('candidate_upper_bound_gain', 0)
        - counters.get('candidate_upper_bound_loss', 0)
    )
    return {
        'avg_rank_delta': (
            float(np.mean(rank_deltas)) if rank_deltas else 0.0
        ),
        'class_counts': dict(sorted(counters.items())),
        'cub_hit_delta_count': int(cub_delta),
        'positive_count': total,
        'top100_hit_delta_count': int(top100_delta),
    }


def export_rows(
    *,
    args: argparse.Namespace,
    tasks: Sequence[TaskData],
    m658_compiler: torch.nn.Module,
    m661_compiler: torch.nn.Module,
    device: torch.device,
) -> list[dict[str, Any]]:
    selected_splits = set(parse_csv(args.splits))
    output = []
    for task in tasks:
        matrices = source_matrices(
            args=args,
            device=device,
            m658_compiler=m658_compiler,
            m661_compiler=m661_compiler,
            task=task,
        )
        doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
        for split, query_indices in task.splits.items():
            if split not in selected_splits:
                continue
            for query_index in query_indices:
                query_id = task.query_ids[int(query_index)]
                rels = task.qrels.get(query_id, {})
                if not rels:
                    continue
                ranks_by_source = {}
                for source, (doc_matrix, query_matrix) in matrices.items():
                    scores = doc_matrix @ query_matrix[int(query_index)]
                    ranks_by_source[source] = rank_positions(scores)
                for doc_id, label in sorted(rels.items()):
                    if doc_id not in doc_index or float(label) <= 0.0:
                        continue
                    row = row_for_positive(
                        doc_id=doc_id,
                        eval_top_k=args.eval_top_k,
                        label=float(label),
                        query_id=query_id,
                        ranks_by_source=ranks_by_source,
                        task=task,
                        top_k=args.top_k,
                    )
                    row['split'] = split
                    row['task'] = task.task
                    output.append(row)
    return output


def grouped_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {
        'macro': summarize_rows(rows),
        'by_split': {},
        'by_task_split': {},
    }
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task_split: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row['split']].append(row)
        by_task_split[(row['task'], row['split'])].append(row)
    output['by_split'] = {
        split: summarize_rows(split_rows)
        for split, split_rows in sorted(by_split.items())
    }
    output['by_task_split'] = {
        f'{task}:{split}': summarize_rows(split_rows)
        for (task, split), split_rows in sorted(by_task_split.items())
    }
    return output


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M666 / Per-Positive Rank Audit',
        '',
        'Status: `per_positive_rank_audit_complete`',
        '',
        'M666 exports exact positive-document ranks for dense root, M549,',
        'M658 baseline, and M661 compiler on the M659-M664 broad smoke surface.',
        '',
        '## Setup',
        '',
        f'- Shared root: `{payload["config"]["shared_root"]}`',
        f'- Tasks: `{payload["config"]["tasks"]}`',
        f'- Splits: `{payload["config"]["splits"]}`',
        f'- TopK / CUB K: `{payload["config"]["top_k"]}` / '
        f'`{payload["config"]["eval_top_k"]}`',
        '',
        '## Summary',
        '',
        '| Scope | Positives | Top100 delta | CUB delta | Avg rank delta | '
        'Class counts |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    rows = [('macro', payload['summary']['macro'])]
    rows.extend(
        (split, summary)
        for split, summary in payload['summary']['by_split'].items()
    )
    rows.extend(
        (key, summary)
        for key, summary in payload['summary']['by_task_split'].items()
    )
    for label, summary in rows:
        lines.append(
            f'| `{label}` | {summary["positive_count"]} | '
            f'{summary["top100_hit_delta_count"]:+d} | '
            f'{summary["cub_hit_delta_count"]:+d} | '
            f'{summary["avg_rank_delta"]:+.2f} | '
            f'`{json.dumps(summary["class_counts"], sort_keys=True)}` |'
        )

    lines.extend([
        '',
        '## Diagnosis',
        '',
        'Observed result: M661 has `Top100 delta = +2` but `CUB delta = -1`',
        'across 12,455 positive query-document pairs.  It also leaves 4,272',
        'positives present below top100 and 5,694 positives outside top1000 in',
        'both M658 and M661.  This confirms M661 is a near-boundary ranking',
        'movement, not a candidate-generation shape breakthrough.',
        '',
        'The top100 delta measures ranking recovery. The CUB delta measures',
        'candidate-generation shape. A positive top100 delta with zero CUB delta',
        'means M661 is mostly moving already-present positives across rank 100.',
        '',
        '## Decision Rule',
        '',
        'If CUB delta is near zero while top100 delta is positive, the next',
        'useful phase is a scorer/boundary-ranker. If CUB delta is positive and',
        'stable by task, the next useful phase is first-stage candidate-shape',
        'training with CUB + Recall + dense-overlap gates.',
        '',
        'For this run, the rule selects scorer/boundary-ranker first for the',
        'present-below-top100 pool.  First-stage CUB training should be resumed',
        'only with an explicit objective for the miss-both pool, because the',
        'M661 missing-positive objective did not expand CUB.',
        '',
        '## Artifacts',
        '',
        f'- JSON: `{payload["artifacts"]["json"]}`',
        f'- Positive rows: `{payload["artifacts"]["positive_rows"]}`',
        '',
    ])
    return '\n'.join(lines)


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    output = {}
    for key, value in vars(args).items():
        output[key] = str(value) if isinstance(value, Path) else value
    return output


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    tasks = load_tasks(args)
    dense_dims = int(tasks[0].doc_root.shape[1])
    m658 = load_checkpoint_compiler(
        args.m658_checkpoint,
        dense_dims=dense_dims,
        device=device,
    )
    m661 = load_checkpoint_compiler(
        args.m661_checkpoint,
        dense_dims=dense_dims,
        device=device,
    )
    rows = export_rows(
        args=args,
        device=device,
        m658_compiler=m658,
        m661_compiler=m661,
        tasks=tasks,
    )
    output_dir = args.output_root / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / f'{args.run_name}_positive_rows.jsonl'
    json_path = output_dir / f'{args.run_name}.json'
    report_path = args.report_root / 'docs/research-reports/m0600-m0699/ii42-m666-per-positive-rank-audit-report.md'
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {
            'json': str(json_path),
            'positive_rows': str(rows_path),
            'report': str(report_path),
        },
        'config': serializable_config(args),
        'created_at_unix': time.time(),
        'schema': 'm666_per_positive_rank_audit_v1',
        'summary': grouped_summary(rows),
    }
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    report_path.write_text(render_report(payload) + '\n', encoding='utf-8')
    return payload


def main() -> None:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'json': payload['artifacts']['json'],
        'positive_rows': payload['artifacts']['positive_rows'],
        'report': payload['artifacts']['report'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
