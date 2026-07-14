#!/usr/bin/env python3
"""M637 rank-preserving query-side generated-posting canary.

M637 keeps document postings frozen and trains only the query compiler.  The
objective tests whether retrieval supervision can improve recall without
breaking dense top-k geometry.  It is not BM25 fusion and not a reranker.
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
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
    score_ranking,
    write_json,
)
from research_sae_m526_corpus_posting_teacher_fit import (  # noqa: E402
    M549_TAIL_GAMMA,
)
from research_sae_m549u_official_root_compiler import (  # noqa: E402
    build_compiler,
    compiler_losses,
    project_matrix,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    K_VALUES,
    QueryCase,
    build_cases,
    dense_overlap,
    load_tasks,
    make_ranking,
    metric_row,
    retrieval_losses,
    serializable_config,
    source_metrics,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m637-p1p11-rank-preserving-query-v1')
DEFAULT_TASKS = 'FiQA2018,ArguAna'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M637 rank-preserving query-side compiler.',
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
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--max-train-steps', type=int, default=180)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--faithfulness-weight', type=float, default=0.50)
    parser.add_argument('--retrieval-weight', type=float, default=0.35)
    parser.add_argument('--dense-rank-weight', type=float, default=1.0)
    parser.add_argument('--dense-margin-weight', type=float, default=0.50)
    parser.add_argument('--recall-boundary-weight', type=float, default=0.0)
    parser.add_argument('--delta-l2-weight', type=float, default=1.0e-4)
    parser.add_argument('--hard-negatives', type=int, default=48)
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument('--dense-temperature', type=float, default=0.04)
    parser.add_argument('--pairwise-margin', type=float, default=0.02)
    parser.add_argument('--dense-margin', type=float, default=0.01)
    parser.add_argument('--dense-top-k', type=int, default=64)
    parser.add_argument('--boundary-top-k', type=int, default=100)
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
    parser.add_argument('--seed', type=int, default=6371)
    parser.add_argument('--run-name', default='m637_p1p11_query_smoke_seed6371')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m637] {message}', flush=True)


def compiler_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        active_bucket_count=args.active_bucket_count,
        active_dims=args.active_dims,
        active_lock_margin=args.active_lock_margin,
        bucket_scale_limit=args.bucket_scale_limit,
        compiler_mode=args.compiler_mode,
        delta_hidden_dims=args.delta_hidden_dims,
        delta_scale=args.delta_scale,
        dropout=args.dropout,
        init_gamma=args.init_gamma,
        learn_gamma=args.learn_gamma,
        tail_identity_dims=args.tail_identity_dims,
    )


def delta_l2(compiler: torch.nn.Module) -> torch.Tensor:
    values = [
        torch.mean(parameter ** 2)
        for name, parameter in compiler.named_parameters()
        if 'delta_' in name and parameter.requires_grad
    ]
    if not values:
        return next(compiler.parameters()).sum() * 0.0
    return torch.stack(values).mean()


def dense_rank_losses(
    *,
    dense_margin: float,
    dense_scores: torch.Tensor,
    dense_temperature: float,
    dense_top_k: int,
    generated_scores: torch.Tensor,
    hard_negatives: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    teacher = F.softmax(
        dense_scores / max(dense_temperature, 1.0e-5),
        dim=0,
    )
    log_probs = F.log_softmax(
        generated_scores / max(dense_temperature, 1.0e-5),
        dim=0,
    )
    listwise = -(teacher * log_probs).sum()
    top_k = min(max(1, dense_top_k), int(dense_scores.numel()))
    top_indices = torch.topk(dense_scores, k=top_k).indices
    top_mask = torch.zeros_like(dense_scores, dtype=torch.bool)
    top_mask[top_indices] = True
    tail_mask = ~top_mask
    if tail_mask.sum() == 0:
        zero = generated_scores.sum() * 0.0
        return listwise, zero
    top_values = generated_scores[top_mask]
    tail_values = generated_scores[tail_mask]
    if hard_negatives > 0 and len(tail_values) > hard_negatives:
        tail_values = torch.topk(tail_values, k=hard_negatives).values
    margin = F.softplus(
        dense_margin + tail_values[:, None] - top_values[None, :],
    ).mean()
    return listwise, margin


def recall_boundary_loss(
    *,
    baseline_scores: torch.Tensor,
    boundary_top_k: int,
    generated_scores: torch.Tensor,
    hard_negatives: int,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    top_k = min(max(1, boundary_top_k), int(baseline_scores.numel()))
    top_indices = torch.topk(baseline_scores, k=top_k).indices
    top_mask = torch.zeros_like(baseline_scores, dtype=torch.bool)
    top_mask[top_indices] = True
    positives = labels > 0.0
    boundary_positives = positives & ~top_mask
    boundary_negatives = top_mask & ~positives
    if boundary_positives.sum() == 0 or boundary_negatives.sum() == 0:
        return generated_scores.sum() * 0.0
    pos_scores = generated_scores[boundary_positives]
    neg_scores = generated_scores[boundary_negatives]
    if hard_negatives > 0 and len(neg_scores) > hard_negatives:
        neg_scores = torch.topk(neg_scores, k=hard_negatives).values
    return F.softplus(margin + neg_scores[:, None] - pos_scores[None, :]).mean()


def train_query_loss(
    *,
    args: argparse.Namespace,
    case: QueryCase,
    compiler: torch.nn.Module,
    device: torch.device,
    tasks: Sequence[Any],
) -> dict[str, torch.Tensor]:
    task = tasks[case.task_index]
    root_query = torch.tensor(
        task.query_root[case.query_index:case.query_index + 1],
        dtype=torch.float32,
        device=device,
    )
    target_query = torch.tensor(
        task.query_m549[case.query_index:case.query_index + 1],
        dtype=torch.float32,
        device=device,
    )
    doc_postings = torch.tensor(
        task.doc_m549[case.candidate_indices],
        dtype=torch.float32,
        device=device,
    )
    dense_docs = torch.tensor(
        task.doc_root[case.candidate_indices],
        dtype=torch.float32,
        device=device,
    )
    labels = torch.tensor(case.labels, dtype=torch.float32, device=device)
    predicted_query = compiler(root_query)
    generated_scores = doc_postings @ predicted_query[0]
    dense_scores = dense_docs @ root_query[0]
    baseline_scores = doc_postings @ target_query[0]
    retrieval_listwise, retrieval_pairwise = retrieval_losses(
        hard_negatives=args.hard_negatives,
        labels=labels,
        margin=args.pairwise_margin,
        scores=generated_scores,
        temperature=args.temperature,
    )
    dense_listwise, dense_margin = dense_rank_losses(
        dense_margin=args.dense_margin,
        dense_scores=dense_scores.detach(),
        dense_temperature=args.dense_temperature,
        dense_top_k=args.dense_top_k,
        generated_scores=generated_scores,
        hard_negatives=args.hard_negatives,
    )
    boundary = recall_boundary_loss(
        baseline_scores=baseline_scores.detach(),
        boundary_top_k=args.boundary_top_k,
        generated_scores=generated_scores,
        hard_negatives=args.hard_negatives,
        labels=labels,
        margin=args.pairwise_margin,
    )
    faithfulness = compiler_losses(
        args=args,
        predicted=predicted_query,
        root=root_query,
        target=target_query,
    )
    regularizer = delta_l2(compiler)
    retrieval = retrieval_listwise + retrieval_pairwise
    dense_rank = dense_listwise + dense_margin
    loss = (
        args.faithfulness_weight * faithfulness['loss']
        + args.retrieval_weight * retrieval
        + args.dense_rank_weight * dense_listwise
        + args.dense_margin_weight * dense_margin
        + args.recall_boundary_weight * boundary
        + args.delta_l2_weight * regularizer
    )
    return {
        'boundary': boundary,
        'dense_margin': dense_margin,
        'dense_rank': dense_rank,
        'faithfulness': faithfulness['loss'],
        'loss': loss,
        'regularizer': regularizer,
        'retrieval': retrieval,
    }


@torch.no_grad()
def evaluate_split(
    *,
    args: argparse.Namespace,
    cases: Sequence[QueryCase],
    compiler: torch.nn.Module,
    device: torch.device,
    split: str,
    tasks: Sequence[Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grouped: dict[int, list[QueryCase]] = {}
    for case in cases:
        grouped.setdefault(case.task_index, []).append(case)
    task_rows = []
    query_rows = []
    for task_index, task_cases in grouped.items():
        task = tasks[task_index]
        query_generated = project_matrix(
            compiler,
            task.query_root,
            batch_size=args.project_batch_size,
            device=device,
        )
        source_vectors = {
            'dense_root': (task.doc_root, task.query_root),
            'm549_frozen': (task.doc_m549, task.query_m549),
            'm637_query': (task.doc_m549, query_generated),
        }
        source_scores: dict[str, list[dict[str, float]]] = {
            source: [] for source in source_vectors
        }
        for case in task_cases:
            query_id = task.query_ids[case.query_index]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[case.query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            for source, (doc_matrix, query_matrix) in source_vectors.items():
                scores = doc_matrix @ query_matrix[case.query_index]
                order = top_indices(scores, top_k=args.eval_top_k)
                metrics = score_ranking(
                    ranking=make_ranking(
                        doc_ids=task.doc_ids,
                        order=order,
                        scores=scores,
                    ),
                    qrels=qrels,
                    k_values=K_VALUES,
                )
                metrics['dense_overlap_at_100'] = (
                    1.0 if source == 'dense_root'
                    else dense_overlap(order, dense_order, k=100)
                )
                source_scores[source].append(metrics)
                query_rows.append({
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                    'map_at_100': metrics['map_at_100'],
                    'mrr_at_20': metrics['mrr_at_20'],
                    'ndcg_at_10': metrics['ndcg_at_10'],
                    'query_id': query_id,
                    'recall_at_100': metrics['recall_at_100'],
                    'source': source,
                    'split': split,
                    'task': task.task,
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
    return {'macro': macro, 'per_task': task_rows, 'split': split}, query_rows


def gate_decision(
    *,
    args: argparse.Namespace,
    baseline: dict[str, float],
    candidate: dict[str, float],
    selected_epoch: int,
    selected_step: int,
) -> dict[str, Any]:
    deltas = {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }
    checks = {
        'dense_overlap_guard': (
            deltas.get('dense_overlap_at_100', 0.0)
            >= -args.overlap_regression_tolerance
        ),
        'map_non_negative': deltas.get('map_at_100', 0.0) >= -1.0e-12,
        'mrr_guard': (
            deltas.get('mrr_at_20', 0.0) >= -args.mrr_regression_tolerance
        ),
        'ndcg_guard': (
            deltas.get('ndcg_at_10', 0.0) >= -args.ndcg_regression_tolerance
        ),
        'recall_positive': deltas.get('recall_at_100', 0.0) > 0.0,
        'trained_checkpoint_selected': selected_step > 0,
    }
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': deltas,
        'failed_checks': failed,
        'selected_epoch': int(selected_epoch),
        'selected_global_step': int(selected_step),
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
    cases = build_cases(tasks, candidate_k=args.candidate_k)
    if not cases['train']:
        raise ValueError('no train query cases')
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
    train_cases = list(cases['train'])
    for epoch in range(1, args.epochs + 1):
        compiler.train()
        random.Random(args.seed + epoch).shuffle(train_cases)
        values: dict[str, list[float]] = {
            'dense_margin': [],
            'dense_rank': [],
            'boundary': [],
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
        eval_due = epoch % max(1, args.eval_every_epochs) == 0
        if eval_due:
            dev_eval, _ = evaluate_split(
                args=args,
                cases=cases['dev'],
                compiler=compiler,
                device=device,
                split='dev',
                tasks=tasks,
            )
            baseline = dev_eval['macro'].get('m549_frozen', {})
            candidate = dev_eval['macro'].get('m637_query', {})
            gate = gate_decision(
                args=args,
                baseline=baseline,
                candidate=candidate,
                selected_epoch=epoch,
                selected_step=global_step,
            )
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
        else:
            gate = {'status': 'not_evaluated'}
            candidate = {}
        trace.append({
            'epoch': epoch,
            'gate': gate,
            'global_step': global_step,
            'losses': {
                key: round(float(np.mean(rows)), 8) if rows else 0.0
                for key, rows in values.items()
            },
            'recall_at_100': round(
                float(candidate.get('recall_at_100', 0.0)),
                8,
            ),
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
    query_rows = []
    for split in ('dev', 'test'):
        split_report, rows = evaluate_split(
            args=args,
            cases=cases[split],
            compiler=compiler,
            device=device,
            split=split,
            tasks=tasks,
        )
        split_reports[split] = split_report
        query_rows.extend(rows)
    test_baseline = split_reports['test']['macro'].get('m549_frozen', {})
    test_candidate = split_reports['test']['macro'].get('m637_query', {})
    decision = gate_decision(
        args=args,
        baseline=test_baseline,
        candidate=test_candidate,
        selected_epoch=best_epoch,
        selected_step=best_step,
    )
    checkpoint_path = output_root / f'{args.run_name}.query_compiler.pt'
    torch.save({
        'config': serializable_config(args),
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
        'baseline_source': 'm549_frozen',
        'case_counts': {key: len(value) for key, value in cases.items()},
        'config': serializable_config(args),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'schema': 'm637_rank_preserving_query_canary_v1',
        'splits': split_reports,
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
    render_run_markdown(output_root / f'{args.run_name}.md', payload)
    write_repo_reports(args.report_root, payload)
    return payload


def render_run_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M637 / P1.11 Rank-Preserving Query Compiler Canary',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '## Test Macro',
        '',
        '| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(payload['splits']['test']['macro'].items()):
        lines.append(f'| `{source}` | {metric_row(row)} |')
    lines.extend([
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_repo_reports(report_root: Path, payload: dict[str, Any]) -> None:
    design = [
        '# M637 / P1.11 Objective Design',
        '',
        'Status: `implemented_canary_probe`',
        '',
        'M637 freezes document postings and trains only the query-side',
        'generated posting compiler.  The objective combines qrels promotion',
        'with dense-rank preservation so that retrieval gains cannot be bought',
        'by destroying dense top-100 geometry.',
        '',
        'This is a first-stage posting objective.  It uses no BM25, fixed',
        'alpha, learned gate, document id, query id, or post-hoc reranker.',
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m637-p1p11-objective-design-report.md').write_text(
        '\n'.join(design) + '\n',
        encoding='utf-8',
    )
    training = [
        '# M637 / P1.11 Smoke Training Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        f"- Run: `{payload['config']['run_name']}`",
        f"- Tasks: `{', '.join(payload['tasks'])}`",
        f"- Baseline source: `{payload['baseline_source']}`",
        f"- Checkpoint: `{payload['artifacts']['checkpoint']}`",
        f"- Query rows: `{payload['artifacts']['query_rows']}`",
        f"- Case counts: `{payload['case_counts']}`",
        '- Selected trained checkpoint: '
        f"`{payload['training']['selected_trained_checkpoint']}`",
        '',
        '## Trace',
        '',
        '```json',
        json.dumps(payload['trace'], indent=2, sort_keys=True),
        '```',
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m637-p1p11-smoke-training-report.md').write_text(
        '\n'.join(training) + '\n',
        encoding='utf-8',
    )
    gate = [
        '# M637 / P1.11 Smoke Gate Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '- Selected epoch: '
        f"`{payload['decision'].get('selected_epoch')}`",
        '- Selected global step: '
        f"`{payload['decision'].get('selected_global_step')}`",
        '',
        '## Test Macro',
        '',
        '| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(payload['splits']['test']['macro'].items()):
        gate.append(f'| `{source}` | {metric_row(row)} |')
    gate.extend([
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ])
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m637-p1p11-smoke-gate-report.md').write_text(
        '\n'.join(gate) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    train(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
