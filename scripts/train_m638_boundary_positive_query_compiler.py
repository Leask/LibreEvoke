#!/usr/bin/env python3
"""M638 boundary-positive query compiler probe.

This stage audits whether frozen M549 already has relevant documents just
outside top100, then trains only on those boundary-positive queries.  It keeps
document postings frozen and does not use BM25, ids, or post-hoc reranking.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
    write_json,
)
from research_sae_m526_corpus_posting_teacher_fit import (  # noqa: E402
    M549_TAIL_GAMMA,
)
from research_sae_m549u_official_root_compiler import (  # noqa: E402
    build_compiler,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    QueryCase,
    load_tasks,
    top_indices,
)
from train_m637_rank_preserving_query_compiler import (  # noqa: E402
    compiler_args,
    evaluate_split,
    gate_decision,
    metric_row,
    train_query_loss,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m638-p1p12-boundary-query-v1')
DEFAULT_TASKS = 'FiQA2018,ArguAna'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M638 boundary-positive query compiler.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--compiler-mode', default='active_locked_bucket_delta')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--active-bucket-count', type=int, default=8)
    parser.add_argument('--active-lock-margin', type=float, default=1.0e-8)
    parser.add_argument('--bucket-scale-limit', type=float, default=0.10)
    parser.add_argument('--delta-hidden-dims', type=int, default=4)
    parser.add_argument('--delta-scale', type=float, default=0.01)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--init-gamma', type=float, default=M549_TAIL_GAMMA)
    parser.add_argument('--learn-gamma',
                        action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--tail-identity-dims', type=int, default=768)
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=256)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=96)
    parser.add_argument('--max-test-queries-per-task', type=int, default=128)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--max-train-steps', type=int, default=320)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--faithfulness-weight', type=float, default=0.50)
    parser.add_argument('--retrieval-weight', type=float, default=0.25)
    parser.add_argument('--dense-rank-weight', type=float, default=0.75)
    parser.add_argument('--dense-margin-weight', type=float, default=0.35)
    parser.add_argument('--recall-boundary-weight', type=float, default=4.0)
    parser.add_argument('--delta-l2-weight', type=float, default=1.0e-4)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument('--dense-temperature', type=float, default=0.04)
    parser.add_argument('--pairwise-margin', type=float, default=0.02)
    parser.add_argument('--dense-margin', type=float, default=0.01)
    parser.add_argument('--dense-top-k', type=int, default=64)
    parser.add_argument('--support-cosine-weight', type=float, default=2.0)
    parser.add_argument('--support-mse-weight', type=float, default=0.5)
    parser.add_argument('--soft-support-kl-weight', type=float, default=0.5)
    parser.add_argument('--active-magnitude-weight', type=float, default=1.0)
    parser.add_argument('--active-margin-weight', type=float, default=0.0)
    parser.add_argument('--active-margin', type=float, default=0.0)
    parser.add_argument('--inactive-weight', type=float, default=0.01)
    parser.add_argument('--root-head-preservation-weight', type=float,
                        default=0.50)
    parser.add_argument('--root-head-preservation-top-k-values',
                        default='20,50,100')
    parser.add_argument('--dense-tail-false-head-weight', type=float,
                        default=0.10)
    parser.add_argument('--dense-tail-false-head-margin', type=float,
                        default=0.0)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--ndcg-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--overlap-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=6381)
    parser.add_argument('--run-name', default='m638_boundary_query_seed6381')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m638] {message}', flush=True)


def limit_indices(indices: list[int], *, limit: int, seed: int) -> list[int]:
    if limit <= 0 or len(indices) <= limit:
        return sorted(indices)
    rng = random.Random(seed)
    selected = list(indices)
    rng.shuffle(selected)
    return sorted(selected[:limit])


def build_boundary_cases(
    tasks: Sequence[Any],
    *,
    args: argparse.Namespace,
) -> tuple[dict[str, list[QueryCase]], dict[str, list[QueryCase]], dict[str, Any]]:
    all_cases = {'dev': [], 'test': [], 'train': []}
    boundary_cases = {'dev': [], 'test': [], 'train': []}
    audit: dict[str, Any] = {
        'splits': {
            'dev': {'boundary_positive_count': 0, 'query_count': 0,
                    'query_with_boundary_positive': 0},
            'test': {'boundary_positive_count': 0, 'query_count': 0,
                     'query_with_boundary_positive': 0},
            'train': {'boundary_positive_count': 0, 'query_count': 0,
                      'query_with_boundary_positive': 0},
        },
        'tasks': {},
    }
    for task_index, task in enumerate(tasks):
        doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
        task_audit = {}
        for split, raw_query_indices in task.splits.items():
            limit = {
                'dev': args.max_dev_queries_per_task,
                'test': args.max_test_queries_per_task,
                'train': args.max_train_queries_per_task,
            }[split]
            query_indices = limit_indices(
                list(raw_query_indices),
                limit=limit,
                seed=args.seed + task_index * 17 + len(split),
            )
            split_query_count = 0
            split_boundary_queries = 0
            split_boundary_positives = 0
            for query_index in query_indices:
                query_id = task.query_ids[int(query_index)]
                rels = task.qrels.get(query_id)
                if not rels:
                    continue
                positive_indices = [
                    doc_index[doc_id]
                    for doc_id, value in rels.items()
                    if value > 0.0 and doc_id in doc_index
                ]
                if not positive_indices:
                    continue
                baseline_scores = task.doc_m549 @ task.query_m549[int(query_index)]
                order = top_indices(baseline_scores, top_k=args.eval_top_k)
                top_boundary = set(order[:args.boundary_top_k].tolist())
                top_eval = set(order.tolist())
                boundary_positive_indices = [
                    index for index in positive_indices
                    if index not in top_boundary and index in top_eval
                ]
                candidate_indices = sorted(
                    set(order[:args.candidate_k].tolist() + positive_indices),
                    key=lambda index: (-float(baseline_scores[int(index)]), int(index)),
                )
                labels = np.asarray([
                    float(rels.get(task.doc_ids[int(index)], 0.0))
                    for index in candidate_indices
                ], dtype=np.float32)
                case = QueryCase(
                    candidate_indices=np.asarray(candidate_indices, dtype=np.int64),
                    labels=labels,
                    query_index=int(query_index),
                    split=split,
                    task_index=task_index,
                )
                all_cases[split].append(case)
                split_query_count += 1
                if boundary_positive_indices:
                    boundary_cases[split].append(case)
                    split_boundary_queries += 1
                    split_boundary_positives += len(boundary_positive_indices)
            split_audit = {
                'boundary_positive_count': split_boundary_positives,
                'query_count': split_query_count,
                'query_with_boundary_positive': split_boundary_queries,
            }
            task_audit[split] = split_audit
            for key, value in split_audit.items():
                audit['splits'][split][key] += value
        audit['tasks'][task.task] = task_audit
    return all_cases, boundary_cases, audit


def combined_gate(
    *,
    all_gate: dict[str, Any],
    boundary_gate: dict[str, Any],
) -> dict[str, Any]:
    checks = {
        'all_dense_overlap_guard': all_gate['checks']['dense_overlap_guard'],
        'all_mrr_guard': all_gate['checks']['mrr_guard'],
        'all_ndcg_guard': all_gate['checks']['ndcg_guard'],
        'boundary_map_non_negative': boundary_gate['checks']['map_non_negative'],
        'boundary_recall_positive': boundary_gate['checks']['recall_positive'],
        'trained_checkpoint_selected': (
            boundary_gate['checks']['trained_checkpoint_selected']
        ),
    }
    failed = [key for key, value in checks.items() if not value]
    return {
        'all_gate': all_gate,
        'boundary_gate': boundary_gate,
        'checks': checks,
        'failed_checks': failed,
        'status': 'smoke_gate_passed' if not failed else 'smoke_gate_failed',
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    all_cases, boundary_cases, audit = build_boundary_cases(tasks, args=args)
    if not boundary_cases['train']:
        raise ValueError('no train boundary-positive query cases')
    dense_dims = int(tasks[0].doc_root.shape[1])
    device = torch.device(args.device)
    compiler = build_compiler(compiler_args(args), dense_dims).to(device)
    optimizer = torch.optim.AdamW(
        [param for param in compiler.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_state = copy.deepcopy(compiler.state_dict())
    best_epoch = 0
    best_step = 0
    best_score = (-1.0, -1.0)
    best_gate: dict[str, Any] | None = None
    global_step = 0
    trace = []
    train_cases = list(boundary_cases['train'])
    for epoch in range(1, args.epochs + 1):
        compiler.train()
        random.Random(args.seed + epoch).shuffle(train_cases)
        values: dict[str, list[float]] = {
            'boundary': [],
            'dense_margin': [],
            'dense_rank': [],
            'faithfulness': [],
            'loss': [],
            'regularizer': [],
            'retrieval': [],
        }
        for case in train_cases:
            global_step += 1
            losses = train_query_loss(
                args=args,
                case=case,
                compiler=compiler,
                device=device,
                tasks=tasks,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(compiler.parameters(), 1.0)
            optimizer.step()
            for key, value in losses.items():
                values[key].append(float(value.detach().cpu()))
            if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                break
        all_dev, _ = evaluate_split(
            args=args,
            cases=all_cases['dev'],
            compiler=compiler,
            device=device,
            split='dev',
            tasks=tasks,
        )
        boundary_dev, _ = evaluate_split(
            args=args,
            cases=boundary_cases['dev'],
            compiler=compiler,
            device=device,
            split='dev_boundary',
            tasks=tasks,
        )
        all_gate = gate_decision(
            args=args,
            baseline=all_dev['macro'].get('m549_frozen', {}),
            candidate=all_dev['macro'].get('m637_query', {}),
            selected_epoch=epoch,
            selected_step=global_step,
        )
        boundary_gate = gate_decision(
            args=args,
            baseline=boundary_dev['macro'].get('m549_frozen', {}),
            candidate=boundary_dev['macro'].get('m637_query', {}),
            selected_epoch=epoch,
            selected_step=global_step,
        )
        gate = combined_gate(all_gate=all_gate, boundary_gate=boundary_gate)
        candidate = boundary_dev['macro'].get('m637_query', {})
        score = (
            float(candidate.get('recall_at_100', 0.0)),
            float(candidate.get('map_at_100', 0.0)),
        )
        if gate['status'] == 'smoke_gate_passed' and score > best_score:
            best_state = copy.deepcopy(compiler.state_dict())
            best_epoch = epoch
            best_step = global_step
            best_score = score
            best_gate = gate
        trace.append({
            'epoch': epoch,
            'gate': gate,
            'global_step': global_step,
            'losses': {
                key: round(float(np.mean(rows)), 8) if rows else 0.0
                for key, rows in values.items()
            },
        })
        log(
            f'epoch={epoch} step={global_step} '
            f"loss={trace[-1]['losses']['loss']:.6f} "
            f"gate={gate.get('status')}",
        )
        if args.max_train_steps > 0 and global_step >= args.max_train_steps:
            break
    compiler.load_state_dict(best_state)
    split_reports = {}
    boundary_reports = {}
    query_rows = []
    for split in ('dev', 'test'):
        split_report, rows = evaluate_split(
            args=args,
            cases=all_cases[split],
            compiler=compiler,
            device=device,
            split=split,
            tasks=tasks,
        )
        boundary_report, boundary_rows = evaluate_split(
            args=args,
            cases=boundary_cases[split],
            compiler=compiler,
            device=device,
            split=f'{split}_boundary',
            tasks=tasks,
        )
        split_reports[split] = split_report
        boundary_reports[split] = boundary_report
        query_rows.extend(rows)
        query_rows.extend(boundary_rows)
    all_gate = gate_decision(
        args=args,
        baseline=split_reports['test']['macro'].get('m549_frozen', {}),
        candidate=split_reports['test']['macro'].get('m637_query', {}),
        selected_epoch=best_epoch,
        selected_step=best_step,
    )
    boundary_gate = gate_decision(
        args=args,
        baseline=boundary_reports['test']['macro'].get('m549_frozen', {}),
        candidate=boundary_reports['test']['macro'].get('m637_query', {}),
        selected_epoch=best_epoch,
        selected_step=best_step,
    )
    decision = combined_gate(all_gate=all_gate, boundary_gate=boundary_gate)
    checkpoint_path = output_root / f'{args.run_name}.query_compiler.pt'
    torch.save({
        'config': {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
        'decision': decision,
        'state_dict': {
            key: value.detach().cpu()
            for key, value in compiler.state_dict().items()
        },
    }, checkpoint_path)
    rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {
            'checkpoint': str(checkpoint_path),
            'query_rows': str(rows_path),
        },
        'audit': audit,
        'baseline_source': 'm549_frozen',
        'case_counts': {
            'all': {key: len(value) for key, value in all_cases.items()},
            'boundary': {
                key: len(value) for key, value in boundary_cases.items()
            },
        },
        'config': {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()},
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'schema': 'm638_boundary_positive_query_canary_v1',
        'splits': split_reports,
        'boundary_splits': boundary_reports,
        'tasks': [task.task for task in tasks],
        'trace': trace,
        'training': {
            'best_epoch': best_epoch,
            'best_gate': best_gate,
            'best_global_step': best_step,
            'global_steps': global_step,
            'selected_trained_checkpoint': best_step > 0,
        },
    }
    write_json(output_root / f'{args.run_name}.json', payload)
    render_reports(args.report_root, output_root / f'{args.run_name}.md', payload)
    return payload


def render_metric_table(macro: dict[str, dict[str, float]]) -> list[str]:
    rows = [
        '| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(macro.items()):
        rows.append(f'| `{source}` | {metric_row(row)} |')
    return rows


def render_reports(report_root: Path, run_md_path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M638 / P1.12 Boundary-Positive Query Canary',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '## Boundary Audit',
        '',
        '```json',
        json.dumps(payload['audit']['splits'], indent=2, sort_keys=True),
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
    run_md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    report = [
        '# M638 / P1.12 Boundary-Positive Query Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'M638 audits and trains only on queries where frozen M549 has a qrels',
        'positive outside top100 but inside top1000.  The goal is to determine',
        'whether M637 failed because there were too few top100 boundary cases',
        'or because the query-side compiler cannot cross that boundary.',
        '',
        '## Boundary Audit',
        '',
        '```json',
        json.dumps(payload['audit']['splits'], indent=2, sort_keys=True),
        '```',
        '',
        '## Dev Boundary Macro',
        '',
        *render_metric_table(payload['boundary_splits']['dev']['macro']),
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
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m638-p1p12-boundary-positive-query-report.md').write_text(
        '\n'.join(report) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    train(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
