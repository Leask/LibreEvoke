#!/usr/bin/env python3
"""M656 retrieval-constrained masked output-head trainer.

M656 is the next step after M654/M655:

* M654 proved coordinate-level safe movement exists.
* M655 proved a global frozen mask only polishes ranks and cannot cross Recall.

This script trains a query-conditioned output head that can move only inside a
frozen coordinate family.  It directly optimizes boundary-positive crossing
while preserving dense/P1 top100 support.  There is no BM25 signal, no
dataset-specific threshold, and no qrels-time acceptance gate during eval.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m638_boundary_positive_query_compiler as m638  # noqa: E402
from audit_m654_coordinate_feasibility import (  # noqa: E402
    outside_risk_indices,
    query_metrics,
    replaceable_indices,
)
from probe_m653_support_safe_query_update import (  # noqa: E402
    _boundary_and_protected,
)
from probe_m655_masked_coordinate_compiler import (  # noqa: E402
    MaskProfile,
    build_mask_profile,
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


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m656-masked-head-v1')
DEFAULT_RUN_NAME = 'm656_masked_head_seed6561'
DEFAULT_TASKS = 'FiQA2018,ArguAna'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M656 retrieval-constrained masked output head.',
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

    # Mask discovery, inherited from M655.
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
    parser.add_argument('--mask-profile-splits', default='train,dev')

    # Trainable masked head.
    parser.add_argument('--input-source', choices=('m549', 'root'), default='m549')
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--max-delta', type=float, default=0.03)
    parser.add_argument('--init-logit-bias', type=float, default=-5.0)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--max-train-steps', type=int, default=480)
    parser.add_argument('--learning-rate', type=float, default=5.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--crossing-weight', type=float, default=1.0)
    parser.add_argument('--protected-drop-weight-train', type=float, default=5.0)
    parser.add_argument('--protected-mse-weight', type=float, default=0.5)
    parser.add_argument('--support-rank-weight', type=float, default=0.0)
    parser.add_argument('--support-rank-margin', type=float, default=0.0)
    parser.add_argument('--support-rank-negatives', type=int, default=128)
    parser.add_argument('--delta-l2-weight', type=float, default=0.10)
    parser.add_argument('--activation-l1-weight', type=float, default=0.02)
    parser.add_argument('--pairwise-margin', type=float, default=0.01)
    parser.add_argument('--protected-margin', type=float, default=0.0)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--project-batch-size', type=int, default=256)
    parser.add_argument('--overlap-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--map-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--ndcg-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float,
                        default=0.001)
    parser.add_argument('--seed', type=int, default=6561)
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--report-name', default='docs/research-reports/m0600-m0699/ii42-m656-masked-head-report.md')
    parser.add_argument('--stage-label',
                        default='M656 / Retrieval-Constrained Masked Head')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m656] {message}', flush=True)


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def metric_table(macro: dict[str, dict[str, float]]) -> list[str]:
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


def deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def macro_from_tasks(task_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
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


def positive_indices(
    *,
    doc_index: dict[str, int],
    qrels: dict[str, float],
) -> set[int]:
    return {
        doc_index[doc_id]
        for doc_id, value in qrels.items()
        if value > 0.0 and doc_id in doc_index
    }


def local_positions(
    *,
    global_indices: Sequence[int],
    solve_indices: np.ndarray,
) -> list[int]:
    lookup = {int(index): pos for pos, index in enumerate(solve_indices.tolist())}
    return [lookup[int(index)] for index in global_indices if int(index) in lookup]


def solve_indices_for_case(
    *,
    args: argparse.Namespace,
    baseline_order: np.ndarray,
    boundary: Sequence[int],
    case: QueryCase,
    protected: Sequence[int],
    outside: Sequence[int] | None = None,
) -> np.ndarray:
    values = set(int(index) for index in case.candidate_indices.tolist())
    values.update(int(index) for index in baseline_order[:args.boundary_top_k].tolist())
    values.update(int(index) for index in boundary)
    if outside is not None:
        values.update(int(index) for index in outside)
    values.update(int(index) for index in protected)
    return np.asarray(sorted(values), dtype=np.int64)


class MaskedOutputHead(torch.nn.Module):
    """Small query-conditioned head constrained to frozen mask coordinates."""

    def __init__(
        self,
        *,
        directions: np.ndarray,
        hidden_dims: int,
        input_dims: int,
        init_logit_bias: float,
        mask_dims: np.ndarray,
        output_dims: int,
        max_delta: float,
    ) -> None:
        super().__init__()
        self.output_dims = int(output_dims)
        self.max_delta = float(max_delta)
        self.register_buffer(
            'mask_dims',
            torch.tensor(mask_dims, dtype=torch.long),
        )
        self.register_buffer(
            'directions',
            torch.tensor(directions, dtype=torch.float32),
        )
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dims, hidden_dims),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dims, len(mask_dims)),
        )
        final = self.net[-1]
        assert isinstance(final, torch.nn.Linear)
        torch.nn.init.zeros_(final.weight)
        torch.nn.init.constant_(final.bias, float(init_logit_bias))

    def amplitudes(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.max_delta * torch.sigmoid(self.net(inputs))

    def delta(self, inputs: torch.Tensor) -> torch.Tensor:
        amps = self.amplitudes(inputs) * self.directions[None, :]
        output = torch.zeros(
            (inputs.shape[0], self.output_dims),
            dtype=inputs.dtype,
            device=inputs.device,
        )
        output[:, self.mask_dims] = amps
        return output

    def forward(self, base_query: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        return base_query + self.delta(inputs)


def build_head(
    *,
    args: argparse.Namespace,
    profile: MaskProfile,
    input_dims: int,
    output_dims: int,
) -> MaskedOutputHead:
    if not profile.entries:
        raise ValueError('mask profile has no entries')
    mask_dims = np.asarray([entry.dim for entry in profile.entries], dtype=np.int64)
    directions = np.asarray(
        [entry.direction for entry in profile.entries],
        dtype=np.float32,
    )
    return MaskedOutputHead(
        directions=directions,
        hidden_dims=args.hidden_dims,
        input_dims=input_dims,
        init_logit_bias=args.init_logit_bias,
        mask_dims=mask_dims,
        output_dims=output_dims,
        max_delta=args.max_delta,
    )


def input_query(
    *,
    args: argparse.Namespace,
    query_index: int,
    task: Any,
) -> np.ndarray:
    if args.input_source == 'root':
        return task.query_root[query_index]
    return task.query_m549[query_index]


def train_loss(
    *,
    args: argparse.Namespace,
    case: QueryCase,
    device: torch.device,
    head: MaskedOutputHead,
    task: Any,
) -> dict[str, torch.Tensor]:
    query_id = task.query_ids[case.query_index]
    qrels = task.qrels.get(query_id)
    if not qrels:
        zero = next(head.parameters()).sum() * 0.0
        return {'loss': zero, 'crossing': zero, 'protected': zero,
                'mse': zero, 'delta_l2': zero, 'activation_l1': zero}
    doc_index = {doc_id: index for index, doc_id in enumerate(task.doc_ids)}
    dense_scores = task.doc_root @ task.query_root[case.query_index]
    dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
    baseline_query = task.query_m549[case.query_index]
    baseline_scores = task.doc_m549 @ baseline_query
    baseline_order = top_indices(baseline_scores, top_k=args.eval_top_k)
    boundary, protected = _boundary_and_protected(
        baseline_order=baseline_order,
        dense_order=dense_order,
        doc_index=doc_index,
        eval_top_k=args.eval_top_k,
        qrels=qrels,
        top_k=args.boundary_top_k,
    )
    if not boundary:
        zero = next(head.parameters()).sum() * 0.0
        return {'loss': zero, 'crossing': zero, 'protected': zero,
                'mse': zero, 'delta_l2': zero, 'activation_l1': zero}
    positive_set = positive_indices(doc_index=doc_index, qrels=qrels)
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
    if not replaceable:
        zero = next(head.parameters()).sum() * 0.0
        return {'loss': zero, 'crossing': zero, 'protected': zero,
                'mse': zero, 'delta_l2': zero, 'activation_l1': zero}
    solve_indices = solve_indices_for_case(
        args=args,
        baseline_order=baseline_order,
        boundary=boundary,
        case=case,
        outside=outside if args.support_rank_weight > 0.0 else None,
        protected=protected,
    )
    boundary_local = local_positions(
        global_indices=boundary,
        solve_indices=solve_indices,
    )
    replaceable_local = local_positions(
        global_indices=replaceable,
        solve_indices=solve_indices,
    )
    protected_local = local_positions(
        global_indices=protected,
        solve_indices=solve_indices,
    )
    outside_local = local_positions(
        global_indices=outside,
        solve_indices=solve_indices,
    )
    if not boundary_local or not replaceable_local:
        zero = next(head.parameters()).sum() * 0.0
        return {'loss': zero, 'crossing': zero, 'protected': zero,
                'mse': zero, 'delta_l2': zero, 'activation_l1': zero}
    docs = torch.tensor(
        task.doc_m549[solve_indices],
        dtype=torch.float32,
        device=device,
    )
    base = torch.tensor(
        baseline_query[None, :],
        dtype=torch.float32,
        device=device,
    )
    inputs = torch.tensor(
        input_query(args=args, query_index=case.query_index, task=task)[None, :],
        dtype=torch.float32,
        device=device,
    )
    generated_query = head(base, inputs)[0]
    generated_scores = docs @ generated_query
    baseline_local = torch.tensor(
        baseline_scores[solve_indices],
        dtype=torch.float32,
        device=device,
    )
    pos = torch.tensor(boundary_local, dtype=torch.long, device=device)
    neg = torch.tensor(replaceable_local, dtype=torch.long, device=device)
    protected_tensor = torch.tensor(
        protected_local,
        dtype=torch.long,
        device=device,
    )
    neg_scores = generated_scores[neg]
    if args.hard_negatives > 0 and int(neg_scores.numel()) > args.hard_negatives:
        neg_scores = torch.topk(neg_scores, k=args.hard_negatives).values
    pos_scores = generated_scores[pos]
    crossing = F.softplus(
        args.pairwise_margin + neg_scores[:, None] - pos_scores[None, :],
    ).mean()
    protected_drop = F.softplus(
        args.protected_margin
        + baseline_local[protected_tensor].detach()
        - generated_scores[protected_tensor],
    ).mean()
    protected_mse = F.mse_loss(
        generated_scores[protected_tensor],
        baseline_local[protected_tensor].detach(),
    )
    delta = generated_query - base[0]
    delta_l2 = torch.mean(delta ** 2)
    activation_l1 = torch.mean(head.amplitudes(inputs))
    if (
        args.support_rank_weight > 0.0
        and protected_local
        and outside_local
    ):
        outside_tensor = torch.tensor(
            outside_local,
            dtype=torch.long,
            device=device,
        )
        outside_scores = generated_scores[outside_tensor]
        if (
            args.support_rank_negatives > 0
            and int(outside_scores.numel()) > args.support_rank_negatives
        ):
            outside_scores = torch.topk(
                outside_scores,
                k=args.support_rank_negatives,
            ).values
        protected_scores = generated_scores[protected_tensor]
        support_rank = F.softplus(
            args.support_rank_margin
            + outside_scores[:, None]
            - protected_scores[None, :],
        ).mean()
    else:
        support_rank = generated_scores.sum() * 0.0
    loss = (
        args.crossing_weight * crossing
        + args.protected_drop_weight_train * protected_drop
        + args.protected_mse_weight * protected_mse
        + args.support_rank_weight * support_rank
        + args.delta_l2_weight * delta_l2
        + args.activation_l1_weight * activation_l1
    )
    return {
        'activation_l1': activation_l1,
        'crossing': crossing,
        'delta_l2': delta_l2,
        'loss': loss,
        'mse': protected_mse,
        'protected': protected_drop,
        'support_rank': support_rank,
    }


@torch.no_grad()
def project_queries(
    *,
    args: argparse.Namespace,
    device: torch.device,
    head: MaskedOutputHead,
    task: Any,
) -> np.ndarray:
    head.eval()
    output = task.query_m549.astype(np.float32, copy=True)
    for start in range(0, len(task.query_ids), max(1, args.project_batch_size)):
        end = min(start + max(1, args.project_batch_size), len(task.query_ids))
        base = torch.tensor(task.query_m549[start:end], dtype=torch.float32,
                            device=device)
        if args.input_source == 'root':
            inputs_np = task.query_root[start:end]
        else:
            inputs_np = task.query_m549[start:end]
        inputs = torch.tensor(inputs_np, dtype=torch.float32, device=device)
        generated = head(base, inputs).detach().cpu().numpy()
        output[start:end] = generated.astype(np.float32, copy=False)
    return output


@torch.no_grad()
def evaluate_cases(
    *,
    args: argparse.Namespace,
    cases: Sequence[QueryCase],
    device: torch.device,
    head: MaskedOutputHead,
    split: str,
    tasks: Sequence[Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grouped: dict[int, list[QueryCase]] = defaultdict(list)
    for case in cases:
        grouped[case.task_index].append(case)
    task_rows = []
    query_rows = []
    for task_index, task_cases in grouped.items():
        task = tasks[task_index]
        generated_queries = project_queries(
            args=args,
            device=device,
            head=head,
            task=task,
        )
        source_scores: dict[str, list[dict[str, float]]] = {
            'dense_root': [],
            'm549_frozen': [],
            'm656_masked_head': [],
        }
        for case in task_cases:
            query_id = task.query_ids[case.query_index]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[case.query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            rows = {
                'dense_root': dense_scores,
                'm549_frozen': task.doc_m549 @ task.query_m549[case.query_index],
                'm656_masked_head': task.doc_m549 @ generated_queries[case.query_index],
            }
            for source, scores in rows.items():
                metrics = query_metrics(
                    dense_order=dense_order,
                    doc_ids=task.doc_ids,
                    qrels=qrels,
                    scores=scores,
                )
                if source == 'dense_root':
                    metrics['dense_overlap_at_100'] = 1.0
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
    return {
        'macro': macro_from_tasks(task_rows),
        'per_task': task_rows,
        'split': split,
    }, query_rows


def combined_decision(
    *,
    all_report: dict[str, Any],
    boundary_report: dict[str, Any],
    selected_epoch: int,
    selected_step: int,
) -> dict[str, Any]:
    all_delta = deltas(
        all_report['macro'].get('m549_frozen', {}),
        all_report['macro'].get('m656_masked_head', {}),
    )
    boundary_delta = deltas(
        boundary_report['macro'].get('m549_frozen', {}),
        boundary_report['macro'].get('m656_masked_head', {}),
    )
    return decision_from_deltas(
        all_delta=all_delta,
        boundary_delta=boundary_delta,
        selected_epoch=selected_epoch,
        selected_step=selected_step,
    )


def decision_from_deltas(
    *,
    all_delta: dict[str, float],
    boundary_delta: dict[str, float],
    selected_epoch: int,
    selected_step: int,
) -> dict[str, Any]:
    checks = {
        'all_overlap_safe': all_delta.get('dense_overlap_at_100', 0.0) >= -0.001,
        'all_map_safe': all_delta.get('map_at_100', 0.0) >= -0.001,
        'all_mrr_safe': all_delta.get('mrr_at_20', 0.0) >= -0.001,
        'all_ndcg_safe': all_delta.get('ndcg_at_10', 0.0) >= -0.001,
        'boundary_overlap_safe': (
            boundary_delta.get('dense_overlap_at_100', 0.0) >= -0.001
        ),
        'boundary_recall_positive': boundary_delta.get('recall_at_100', 0.0) > 0.0,
        'trained_checkpoint_selected': selected_step > 0,
    }
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': {
            'all': all_delta,
            'boundary': boundary_delta,
        },
        'failed_checks': failed,
        'selected_epoch': int(selected_epoch),
        'selected_global_step': int(selected_step),
        'status': 'masked_head_passed' if not failed else 'masked_head_failed',
    }


def selection_score(decision: dict[str, Any]) -> tuple[float, float, float, float]:
    delta = decision['deltas']['boundary']
    all_delta = decision['deltas']['all']
    overlap_penalty = min(0.0, all_delta.get('dense_overlap_at_100', 0.0) + 0.001)
    return (
        float(delta.get('recall_at_100', 0.0)),
        float(delta.get('map_at_100', 0.0)),
        float(all_delta.get('map_at_100', 0.0)),
        float(overlap_penalty),
    )


def train(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    all_cases, boundary_cases, boundary_audit = m638.build_boundary_cases(
        tasks,
        args=args,
    )
    profile_cases = []
    for split in parse_csv(args.mask_profile_splits):
        profile_cases.extend(boundary_cases[split])
    profile, profile_audit = build_mask_profile(
        args=args,
        cases=profile_cases,
        tasks=tasks,
    )
    input_dims = int(tasks[0].query_root.shape[1])
    if args.input_source == 'm549':
        input_dims = int(tasks[0].query_m549.shape[1])
    output_dims = int(tasks[0].query_m549.shape[1])
    device = torch.device(args.device)
    head = build_head(
        args=args,
        profile=profile,
        input_dims=input_dims,
        output_dims=output_dims,
    ).to(device)
    optimizer = torch.optim.AdamW(
        [param for param in head.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_state = copy.deepcopy(head.state_dict())
    best_decision: dict[str, Any] | None = None
    best_epoch = 0
    best_score = (-1.0e9, -1.0e9, -1.0e9, -1.0e9)
    best_step = 0
    global_step = 0
    trace = []
    train_cases = list(boundary_cases['train'])
    if not train_cases:
        raise ValueError('no train boundary cases')
    for epoch in range(1, args.epochs + 1):
        head.train()
        random.Random(args.seed + epoch).shuffle(train_cases)
        values: dict[str, list[float]] = defaultdict(list)
        for case in train_cases:
            global_step += 1
            losses = train_loss(
                args=args,
                case=case,
                device=device,
                head=head,
                task=tasks[case.task_index],
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            for key, value in losses.items():
                values[key].append(float(value.detach().cpu()))
            if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                break
        all_dev, _ = evaluate_cases(
            args=args,
            cases=all_cases['dev'],
            device=device,
            head=head,
            split='dev',
            tasks=tasks,
        )
        boundary_dev, _ = evaluate_cases(
            args=args,
            cases=boundary_cases['dev'],
            device=device,
            head=head,
            split='dev_boundary',
            tasks=tasks,
        )
        dev_decision = combined_decision(
            all_report=all_dev,
            boundary_report=boundary_dev,
            selected_epoch=epoch,
            selected_step=global_step,
        )
        score = selection_score(dev_decision)
        if score > best_score:
            best_state = copy.deepcopy(head.state_dict())
            best_decision = dev_decision
            best_epoch = epoch
            best_score = score
            best_step = global_step
        trace.append({
            'decision': dev_decision,
            'epoch': epoch,
            'global_step': global_step,
            'losses': {
                key: round(float(np.mean(rows)), 8) if rows else 0.0
                for key, rows in sorted(values.items())
            },
        })
        log(
            f'epoch={epoch} step={global_step} '
            f"loss={trace[-1]['losses'].get('loss', 0.0):.6f} "
            f"dev={dev_decision['status']}",
        )
        if args.max_train_steps > 0 and global_step >= args.max_train_steps:
            break
    head.load_state_dict(best_state)
    split_reports = {}
    boundary_reports = {}
    query_rows = []
    for split in ('dev', 'test'):
        split_report, rows = evaluate_cases(
            args=args,
            cases=all_cases[split],
            device=device,
            head=head,
            split=split,
            tasks=tasks,
        )
        boundary_report, boundary_rows = evaluate_cases(
            args=args,
            cases=boundary_cases[split],
            device=device,
            head=head,
            split=f'{split}_boundary',
            tasks=tasks,
        )
        split_reports[split] = split_report
        boundary_reports[split] = boundary_report
        query_rows.extend(rows)
        query_rows.extend(boundary_rows)
    decision = combined_decision(
        all_report=split_reports['test'],
        boundary_report=boundary_reports['test'],
        selected_epoch=best_epoch,
        selected_step=best_step,
    )
    checkpoint_path = output_root / f'{args.run_name}.masked_head.pt'
    torch.save({
        'config': serializable_config(args),
        'decision': decision,
        'mask_profile': profile_to_json(profile),
        'state_dict': {
            key: value.detach().cpu()
            for key, value in head.state_dict().items()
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
        'boundary_audit': boundary_audit,
        'case_counts': {
            'all': {key: len(value) for key, value in all_cases.items()},
            'boundary': {key: len(value) for key, value in boundary_cases.items()},
        },
        'config': serializable_config(args),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'mask_profile': profile_to_json(profile),
        'profile_audit': profile_audit,
        'schema': 'm656_retrieval_constrained_masked_head_v1',
        'splits': split_reports,
        'boundary_splits': boundary_reports,
        'tasks': [task.task for task in tasks],
        'trace': trace,
        'training': {
            'best_dev_decision': best_decision,
            'best_epoch': best_epoch,
            'best_global_step': best_step,
            'global_steps': global_step,
            'selected_trained_checkpoint': best_step > 0,
        },
    }
    json_path = output_root / f'{args.run_name}.json'
    md_path = output_root / f'{args.run_name}.md'
    write_json(json_path, payload)
    render_reports(output_md=md_path, payload=payload, report_root=args.report_root)
    return payload


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def profile_to_json(profile: MaskProfile) -> dict[str, Any]:
    return {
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
    }


def render_reports(
    *,
    output_md: Path,
    payload: dict[str, Any],
    report_root: Path,
) -> None:
    lines = [
        f"# {payload['config'].get('stage_label', 'M656 / Masked Head')}",
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        '## Test Boundary Macro',
        '',
        *metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *metric_table(payload['splits']['test']['macro']),
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ]
    output_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    report = [
        f"# {payload['config'].get('stage_label', 'M656 / Masked Head')} Report",
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'M656 trains a query-conditioned output head constrained to the',
        'coordinate family discovered by M654/M655.  It is the first attempt',
        'to turn the coordinate feasibility signal into a learned model with',
        'no qrels-time acceptance gate.',
        '',
        '## Mask Profile',
        '',
        f"- entries: {len(payload['mask_profile']['entries'])}",
        f"- source counts: `{payload['mask_profile']['source_counts']}`",
        '',
        '## Test Boundary Macro',
        '',
        *metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *metric_table(payload['splits']['test']['macro']),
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
    report_name = str(payload['config'].get(
        'report_name',
        'docs/research-reports/m0600-m0699/ii42-m656-masked-head-report.md',
    ))
    (report_root / report_name).write_text(
        '\n'.join(report) + '\n',
        encoding='utf-8',
    )


def conclusion(payload: dict[str, Any]) -> str:
    decision = payload['decision']
    if decision['status'] == 'masked_head_passed':
        return (
            'M656 produced the first learned masked-head Recall improvement '
            'under support guards.  The next step is broader validation and '
            'a larger non-boundary surface.'
        )
    deltas_row = decision['deltas']['boundary']
    if deltas_row.get('recall_at_100', 0.0) > 0.0:
        return (
            'M656 learned boundary crossing, but failed one or more support '
            'guards.  The next step is to tighten preservation rather than '
            'increase model freedom.'
        )
    return (
        'M656 did not learn held-out boundary Recall crossing.  This indicates '
        'that the current mask family is useful for rank polishing but not yet '
        'sufficient for generated-posting recall recovery.'
    )


def main() -> int:
    train(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
