#!/usr/bin/env python3
"""M792 dense-constrained utility compiler canary.

M790/M791 showed that qrels-derived vector deltas can provide clean ranking
targets, but not clean first-stage boundary targets.  M792 changes the target:
train a small query-output residual compiler to distill only clean utility
targets, while keeping frozen document postings and dense-overlap gates.

This script is deliberately a canary.  It should answer whether clean utility
targets generalize through a query-side compiler before any larger model or
native-index engineering work is attempted.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m654_coordinate_feasibility import query_metrics  # noqa: E402
from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from audit_m790_vector_delta_target_oracle import (  # noqa: E402
    METRICS,
    canonical_metrics,
    clean,
    construct_delta,
    metric_delta,
    normalize,
    positive_indices,
    utility,
)
from audit_m791_protected_projection_delta_oracle import (  # noqa: E402
    project_away,
    protected_indices,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    TaskData,
    load_tasks,
    top_indices,
)


@dataclass(frozen=True)
class QueryExample:
    has_target: bool
    query_index: int
    target: np.ndarray
    task_index: int


class UtilityResidualCompiler(nn.Module):
    """Small query-side residual head initialized as identity."""

    def __init__(
        self,
        *,
        dense_dims: int,
        dropout: float,
        hidden_dims: int,
        residual_scale: float,
        support_masked: bool,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.support_masked = bool(support_masked)
        self.net = nn.Sequential(
            nn.LayerNorm(dense_dims * 2),
            nn.Dropout(dropout),
            nn.Linear(dense_dims * 2, hidden_dims),
            nn.GELU(),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, dense_dims, bias=False),
        )
        with torch.no_grad():
            self.net[-1].weight.zero_()

    def forward(self, root: torch.Tensor, p1_query: torch.Tensor) -> torch.Tensor:
        features = torch.cat([root.float(), p1_query.float()], dim=1)
        delta = self.net(features)
        if self.support_masked:
            delta = delta * (p1_query != 0.0).float()
        output = p1_query.float() + self.residual_scale * delta
        return F.normalize(output, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=7921)
    parser.add_argument('--target-scales', default='0.002,0.005,0.01,0.02,0.04,0.08')
    parser.add_argument('--target-mode', default='support_masked')
    parser.add_argument('--hard-negative-count', type=int, default=32)
    parser.add_argument('--protected-count', type=int, default=128)
    parser.add_argument(
        '--protected-source',
        choices=('p1', 'dense', 'union'),
        default='union',
    )
    parser.add_argument('--renormalize-target', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--residual-scale', type=float, default=0.05)
    parser.add_argument('--support-masked', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--max-train-steps', type=int, default=800)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--target-weight', type=float, default=8.0)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--delta-l2-weight', type=float, default=1.0e-5)
    parser.add_argument('--score-preservation-weight', type=float, default=0.0)
    parser.add_argument('--score-preservation-top-k', type=int, default=100)
    parser.add_argument('--score-preservation-core-k', type=int, default=32)
    parser.add_argument('--score-preservation-neg-k', type=int, default=64)
    parser.add_argument('--score-preservation-margin', type=float, default=0.0)
    parser.add_argument('--overlap-floor', type=float, default=-1.0e-3)
    parser.add_argument('--min-dev-utility', type=float, default=1.0e-5)
    parser.add_argument('--title', default='M792 Dense-Constrained Utility Compiler')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_floats(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(',') if item.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def target_for_query(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    doc_m549: np.ndarray,
    p1_query: np.ndarray,
    qrels: dict[str, float],
    root_query_scores: np.ndarray | None = None,
) -> np.ndarray | None:
    baseline_scores = doc_m549 @ p1_query
    baseline = canonical_metrics(query_metrics(
        dense_order=dense_order,
        doc_ids=doc_ids,
        qrels=qrels,
        scores=baseline_scores,
    ))
    doc_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    positive_set = positive_indices(doc_index=doc_index, qrels=qrels)
    if not positive_set:
        return None
    p1_order = top_indices(baseline_scores, top_k=args.eval_top_k)
    delta = construct_delta(
        baseline_order=p1_order,
        doc_m549=doc_m549,
        hard_negative_count=args.hard_negative_count,
        mode=args.target_mode,
        positive_set=positive_set,
        query=p1_query,
    )
    if delta is None:
        return None
    protected = protected_indices(
        dense_order=dense_order,
        p1_order=p1_order,
        protected_count=args.protected_count,
        source=args.protected_source,
    )
    delta = project_away(delta, doc_m549[protected])
    if args.target_mode == 'support_masked':
        delta = delta * (p1_query != 0.0)
    if float(np.linalg.norm(delta)) <= 1.0e-12:
        return None
    delta = normalize(delta)
    candidates = []
    for scale in parse_floats(args.target_scales):
        candidate = p1_query.astype(np.float32, copy=True) + float(scale) * delta
        if args.renormalize_target:
            candidate = normalize(candidate)
        metrics = canonical_metrics(query_metrics(
            dense_order=dense_order,
            doc_ids=doc_ids,
            qrels=qrels,
            scores=doc_m549 @ candidate,
        ))
        delta_metrics = metric_delta(baseline, metrics)
        if clean(delta_metrics) and utility(delta_metrics) > 1.0e-12:
            candidates.append((utility(delta_metrics), candidate))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1].astype(np.float32, copy=False)


def build_examples(
    *,
    args: argparse.Namespace,
    split: str,
    tasks: Sequence[TaskData],
) -> list[QueryExample]:
    examples = []
    for task_index, task in enumerate(tasks):
        for query_index in task.splits.get(split, []):
            query_id = task.query_ids[int(query_index)]
            qrels = task.qrels.get(query_id)
            p1_query = task.query_m549[int(query_index)]
            target = None
            if qrels:
                dense_scores = task.doc_root @ task.query_root[int(query_index)]
                dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
                target = target_for_query(
                    args=args,
                    dense_order=dense_order,
                    doc_ids=task.doc_ids,
                    doc_m549=task.doc_m549,
                    p1_query=p1_query,
                    qrels=qrels,
                )
            examples.append(QueryExample(
                has_target=target is not None,
                query_index=int(query_index),
                target=p1_query.astype(np.float32, copy=False)
                if target is None else target,
                task_index=task_index,
            ))
    return examples


def batch_tensors(
    *,
    device: torch.device,
    examples: Sequence[QueryExample],
    tasks: Sequence[TaskData],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    roots = []
    p1_queries = []
    targets = []
    weights = []
    for example in examples:
        task = tasks[example.task_index]
        roots.append(task.query_root[example.query_index])
        p1_queries.append(task.query_m549[example.query_index])
        targets.append(example.target)
        weights.append(1.0 if not example.has_target else 0.0)
    return (
        torch.tensor(np.asarray(roots), dtype=torch.float32, device=device),
        torch.tensor(np.asarray(p1_queries), dtype=torch.float32, device=device),
        torch.tensor(np.asarray(targets), dtype=torch.float32, device=device),
        torch.tensor(np.asarray(weights), dtype=torch.float32, device=device),
    )


def train_epoch(
    *,
    args: argparse.Namespace,
    device: torch.device,
    examples: list[QueryExample],
    model: UtilityResidualCompiler,
    optimizer: torch.optim.Optimizer,
    tasks: Sequence[TaskData],
) -> dict[str, float]:
    random.shuffle(examples)
    rows = []
    max_steps = max(1, int(args.max_train_steps))
    for step, offset in enumerate(range(0, len(examples), args.batch_size)):
        if step >= max_steps:
            break
        batch = examples[offset:offset + args.batch_size]
        roots, p1_queries, targets, identity_mask = batch_tensors(
            device=device,
            examples=batch,
            tasks=tasks,
        )
        target_mask = 1.0 - identity_mask
        weights = identity_mask + float(args.target_weight) * target_mask
        predicted = model(roots, p1_queries)
        mse = ((predicted - targets) ** 2).mean(dim=1)
        cosine = 1.0 - F.cosine_similarity(predicted, targets, dim=1)
        delta_l2 = ((predicted - p1_queries) ** 2).mean(dim=1)
        preservation = score_preservation_loss(
            args=args,
            device=device,
            examples=batch,
            predicted=predicted,
            tasks=tasks,
        )
        loss_rows = weights * (
            mse + float(args.cosine_weight) * cosine
        ) + float(args.delta_l2_weight) * delta_l2
        loss = (
            loss_rows.mean()
            + float(args.score_preservation_weight) * preservation
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        rows.append({
            'loss': float(loss.detach().cpu()),
            'target_share': float(target_mask.mean().detach().cpu()),
        })
    if not rows:
        return {'loss': 0.0, 'target_share': 0.0}
    return {
        'loss': float(np.mean([row['loss'] for row in rows])),
        'target_share': float(np.mean([row['target_share'] for row in rows])),
    }


def score_preservation_loss(
    *,
    args: argparse.Namespace,
    device: torch.device,
    examples: Sequence[QueryExample],
    predicted: torch.Tensor,
    tasks: Sequence[TaskData],
) -> torch.Tensor:
    if float(args.score_preservation_weight) <= 0.0:
        return predicted.sum() * 0.0
    losses = []
    top_k = max(1, int(args.score_preservation_top_k))
    core_k = max(1, int(args.score_preservation_core_k))
    neg_k = max(1, int(args.score_preservation_neg_k))
    for row_index, example in enumerate(examples):
        task = tasks[example.task_index]
        p1_query = task.query_m549[example.query_index]
        baseline_scores = task.doc_m549 @ p1_query
        order = top_indices(
            baseline_scores,
            top_k=min(task.doc_m549.shape[0], top_k + neg_k),
        )
        if len(order) <= top_k:
            continue
        pos_start = max(0, top_k - core_k)
        positive_indices = order[pos_start:top_k]
        negative_indices = order[top_k:top_k + neg_k]
        if len(positive_indices) == 0 or len(negative_indices) == 0:
            continue
        doc_indices = np.concatenate([positive_indices, negative_indices])
        docs = torch.tensor(
            task.doc_m549[doc_indices],
            dtype=torch.float32,
            device=device,
        )
        scores = docs @ predicted[row_index]
        pos_scores = scores[:len(positive_indices)]
        neg_scores = scores[len(positive_indices):]
        losses.append(F.softplus(
            float(args.score_preservation_margin)
            + neg_scores[:, None]
            - pos_scores[None, :],
        ).mean())
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in METRICS
    }


@torch.no_grad()
def evaluate_split(
    *,
    args: argparse.Namespace,
    device: torch.device,
    model: UtilityResidualCompiler,
    split: str,
    tasks: Sequence[TaskData],
) -> dict[str, Any]:
    baseline_rows = []
    pred_rows = []
    task_rows: dict[str, list[dict[str, float]]] = {}
    for task in tasks:
        task_pred = []
        for query_index in task.splits.get(split, []):
            query_id = task.query_ids[int(query_index)]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            root = torch.tensor(
                task.query_root[int(query_index):int(query_index) + 1],
                dtype=torch.float32,
                device=device,
            )
            p1 = torch.tensor(
                task.query_m549[int(query_index):int(query_index) + 1],
                dtype=torch.float32,
                device=device,
            )
            pred_query = model(root, p1)[0].detach().cpu().numpy()
            dense_scores = task.doc_root @ task.query_root[int(query_index)]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            baseline = canonical_metrics(query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=task.doc_m549 @ task.query_m549[int(query_index)],
            ))
            pred = canonical_metrics(query_metrics(
                dense_order=dense_order,
                doc_ids=task.doc_ids,
                qrels=qrels,
                scores=task.doc_m549 @ pred_query,
            ))
            baseline_rows.append(baseline)
            pred_rows.append(pred)
            task_pred.append(metric_delta(baseline, pred))
        if task_pred:
            task_rows[task.task] = task_pred
    baseline = mean_metrics(baseline_rows)
    predicted = mean_metrics(pred_rows)
    delta = metric_delta(baseline, predicted)
    negative_tasks = [
        task for task, rows in task_rows.items()
        if utility(mean_metrics([
            {metric: row[metric] for metric in METRICS}
            for row in rows
        ])) < -1.0e-12
    ]
    return {
        'baseline': baseline,
        'delta': delta,
        'gate': (
            delta['dense_overlap_at_100'] >= float(args.overlap_floor)
            and utility(delta) >= float(args.min_dev_utility)
        ),
        'negative_tasks': negative_tasks,
        'predicted': predicted,
        'utility': utility(delta),
    }


def make_decision(payload: dict[str, Any]) -> str:
    test = payload['test']
    if (
        test['gate']
        and not test['negative_tasks']
        and test['delta']['map_at_100'] > 0.0
        and test['delta']['dense_overlap_at_100'] >= payload['config']['overlap_floor']
    ):
        return (
            'M792 found a heldout-clean dense-constrained utility compiler. '
            'Promote to broader native replay and larger training.'
        )
    if test['utility'] > 0.0 and test['delta']['dense_overlap_at_100'] < 0.0:
        return (
            'M792 learns some utility but still spends dense overlap. Keep the '
            'target construction, but strengthen preservation before scaling.'
        )
    return (
        'M792 does not generalize the clean utility target through this small '
        'compiler. Do not scale this architecture.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M792 trains a small query-output residual compiler on clean utility',
        'targets from M790/M791. It is not a boundary-recovery claim.',
        '',
        '## Target Counts',
        '',
        f"- Train examples: {payload['target_counts']['train_examples']}",
        f"- Train target examples: {payload['target_counts']['train_targets']}",
        f"- Dev examples: {payload['target_counts']['dev_examples']}",
        f"- Dev target examples: {payload['target_counts']['dev_targets']}",
        '',
        '## Metrics',
        '',
        '| Split | Gate | Neg Tasks | dMAP | dNDCG | dRecall | dMRR | dCUB | '
        'dO@100 | Utility |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    for split in ('dev', 'test'):
        row = payload[split]
        delta = row['delta']
        lines.append(
            '| {split} | {gate} | {neg} | {dmap} | {dndcg} | {drecall} | '
            '{dmrr} | {dcub} | {doverlap} | {utility} |'.format(
                split=split,
                gate=int(bool(row['gate'])),
                neg=len(row['negative_tasks']),
                dmap=fmt(delta['map_at_100']),
                dndcg=fmt(delta['ndcg_at_10']),
                drecall=fmt(delta['recall_at_100']),
                dmrr=fmt(delta['mrr_at_20']),
                dcub=fmt(delta['candidate_upper_bound']),
                doverlap=fmt(delta['dense_overlap_at_100']),
                utility=fmt(row['utility']),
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
    set_seed(args.seed)
    device = torch.device(args.device)
    tasks = load_tasks(args)
    dense_dims = int(tasks[0].query_root.shape[1])
    train_examples = build_examples(args=args, split='train', tasks=tasks)
    dev_examples = build_examples(args=args, split='dev', tasks=tasks)
    model = UtilityResidualCompiler(
        dense_dims=dense_dims,
        dropout=args.dropout,
        hidden_dims=args.hidden_dims,
        residual_scale=args.residual_scale,
        support_masked=args.support_masked,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    history = []
    best_state = None
    best_dev = None
    for epoch in range(1, int(args.epochs) + 1):
        train_stats = train_epoch(
            args=args,
            device=device,
            examples=train_examples,
            model=model,
            optimizer=optimizer,
            tasks=tasks,
        )
        dev = evaluate_split(
            args=args,
            device=device,
            model=model,
            split='dev',
            tasks=tasks,
        )
        history.append({'dev': dev, 'epoch': epoch, 'train': train_stats})
        rank = (
            bool(dev['gate']),
            dev['delta']['dense_overlap_at_100'],
            dev['utility'],
            dev['delta']['map_at_100'],
        )
        if best_dev is None or rank > best_dev[0]:
            best_dev = (rank, dev, epoch)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    dev = evaluate_split(
        args=args,
        device=device,
        model=model,
        split='dev',
        tasks=tasks,
    )
    test = evaluate_split(
        args=args,
        device=device,
        model=model,
        split='test',
        tasks=tasks,
    )
    payload = {
        'config': {
            'hidden_dims': args.hidden_dims,
            'overlap_floor': args.overlap_floor,
            'protected_count': args.protected_count,
            'residual_scale': args.residual_scale,
            'score_preservation_weight': args.score_preservation_weight,
            'support_masked': bool(args.support_masked),
            'target_mode': args.target_mode,
        },
        'dev': dev,
        'history': history,
        'schema': 'm792_dense_constrained_utility_compiler_v1',
        'target_counts': {
            'dev_examples': len(dev_examples),
            'dev_targets': sum(int(example.has_target) for example in dev_examples),
            'train_examples': len(train_examples),
            'train_targets': sum(int(example.has_target) for example in train_examples),
        },
        'test': test,
    }
    payload['decision'] = make_decision(payload)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'config': payload['config'],
            'state_dict': model.state_dict(),
        }, args.checkpoint)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
