#!/usr/bin/env python3
"""M639 rank-safe boundary-positive query compiler probe.

M639 keeps the M638 boundary-positive mining and conservative gate, but changes
the training objective.  Boundary positives compete only with the top100 edge
band, while top-ranked and already-in-top100 positives are anchored so a Recall
gain cannot be bought by damaging MAP/NDCG ordering.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m638_boundary_positive_query_compiler as m638  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import write_json  # noqa: E402
from research_sae_m549u_official_root_compiler import (  # noqa: E402
    compiler_losses,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    retrieval_losses,
)
from train_m637_rank_preserving_query_compiler import (  # noqa: E402
    DEFAULT_OUTPUT_ROOT as M637_OUTPUT_ROOT,
)
from train_m637_rank_preserving_query_compiler import (  # noqa: E402
    DEFAULT_TASKS as M637_TASKS,
)
from train_m637_rank_preserving_query_compiler import (  # noqa: E402
    compiler_args,
    delta_l2,
    dense_rank_losses,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m639-p1p13-rank-safe-boundary-query-v1')
DEFAULT_RUN_NAME = 'm639_rank_safe_boundary_seed6391'


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == '':
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == '':
        return default
    return int(raw)


def parse_args() -> Any:
    args = m638.parse_args()
    if '--output-root' not in sys.argv:
        args.output_root = DEFAULT_OUTPUT_ROOT
    if '--run-name' not in sys.argv:
        args.run_name = DEFAULT_RUN_NAME
    if '--tasks' not in sys.argv and args.tasks == M637_TASKS:
        args.tasks = 'FiQA2018,ArguAna'
    if args.output_root == M637_OUTPUT_ROOT:
        args.output_root = DEFAULT_OUTPUT_ROOT
    args.boundary_edge_width = _env_int('BOUNDARY_EDGE_WIDTH', 24)
    args.rank_safe_top_anchor_k = _env_int('RANK_SAFE_TOP_ANCHOR_K', 50)
    args.rank_safe_top_anchor_weight = _env_float(
        'RANK_SAFE_TOP_ANCHOR_WEIGHT',
        0.75,
    )
    args.rank_safe_positive_anchor_weight = _env_float(
        'RANK_SAFE_POSITIVE_ANCHOR_WEIGHT',
        0.50,
    )
    args.rank_safe_anchor_temperature = _env_float(
        'RANK_SAFE_ANCHOR_TEMPERATURE',
        0.06,
    )
    args.schema = 'm639_rank_safe_boundary_query_canary_v1'
    return args


def log(message: str) -> None:
    print(f'[m639] {message}', flush=True)


def _top_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    limit = min(max(1, int(k)), int(scores.numel()))
    indices = torch.topk(scores, k=limit).indices
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[indices] = True
    return mask


def edge_boundary_loss(
    *,
    baseline_scores: torch.Tensor,
    boundary_top_k: int,
    edge_width: int,
    generated_scores: torch.Tensor,
    hard_negatives: int,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Promote boundary positives only against the top100 edge band.

    M638 compared boundary positives against the whole top100 non-relevant set.
    That is too blunt because it encourages the positive to jump above high
    confidence head items.  M639 asks it to cross the boundary, not reorder the
    head.
    """
    top_k = min(max(1, boundary_top_k), int(baseline_scores.numel()))
    order = torch.topk(baseline_scores, k=top_k).indices
    top_mask = torch.zeros_like(baseline_scores, dtype=torch.bool)
    top_mask[order] = True
    positives = labels > 0.0
    boundary_positives = positives & ~top_mask
    if boundary_positives.sum() == 0:
        return generated_scores.sum() * 0.0
    edge_start = max(0, top_k - max(1, edge_width))
    edge_indices = order[edge_start:top_k]
    edge_mask = torch.zeros_like(baseline_scores, dtype=torch.bool)
    edge_mask[edge_indices] = True
    edge_negatives = edge_mask & ~positives
    if edge_negatives.sum() == 0:
        edge_negatives = top_mask & ~positives
    if edge_negatives.sum() == 0:
        return generated_scores.sum() * 0.0
    pos_scores = generated_scores[boundary_positives]
    neg_scores = generated_scores[edge_negatives]
    if hard_negatives > 0 and len(neg_scores) > hard_negatives:
        neg_scores = torch.topk(neg_scores, k=hard_negatives).values
    return F.softplus(margin + neg_scores[:, None] - pos_scores[None, :]).mean()


def top_anchor_loss(
    *,
    anchor_top_k: int,
    baseline_scores: torch.Tensor,
    generated_scores: torch.Tensor,
    margin: float,
    temperature: float,
) -> torch.Tensor:
    """Preserve the local ordering and distribution of the top head."""
    top_k = min(max(2, anchor_top_k), int(baseline_scores.numel()))
    order = torch.topk(baseline_scores, k=top_k).indices
    teacher_scores = baseline_scores[order]
    student_scores = generated_scores[order]
    teacher = F.softmax(
        teacher_scores / max(temperature, 1.0e-5),
        dim=0,
    )
    log_probs = F.log_softmax(
        student_scores / max(temperature, 1.0e-5),
        dim=0,
    )
    listwise = -(teacher * log_probs).sum()
    adjacent = F.softplus(
        margin + student_scores[1:] - student_scores[:-1],
    ).mean()
    return listwise + adjacent


def positive_anchor_loss(
    *,
    baseline_scores: torch.Tensor,
    boundary_top_k: int,
    generated_scores: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Keep existing top100 positives ahead of newly promoted positives."""
    top_mask = _top_mask(baseline_scores, boundary_top_k)
    positives = labels > 0.0
    inner_positives = positives & top_mask
    boundary_positives = positives & ~top_mask
    if inner_positives.sum() == 0 or boundary_positives.sum() == 0:
        return generated_scores.sum() * 0.0
    inner_scores = generated_scores[inner_positives]
    boundary_scores = generated_scores[boundary_positives]
    return F.softplus(
        margin + boundary_scores[:, None] - inner_scores[None, :],
    ).mean()


def train_query_loss(
    *,
    args: Any,
    case: Any,
    compiler: torch.nn.Module,
    device: torch.device,
    tasks: list[Any],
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
    edge_boundary = edge_boundary_loss(
        baseline_scores=baseline_scores.detach(),
        boundary_top_k=args.boundary_top_k,
        edge_width=args.boundary_edge_width,
        generated_scores=generated_scores,
        hard_negatives=args.hard_negatives,
        labels=labels,
        margin=args.pairwise_margin,
    )
    top_anchor = top_anchor_loss(
        anchor_top_k=args.rank_safe_top_anchor_k,
        baseline_scores=baseline_scores.detach(),
        generated_scores=generated_scores,
        margin=args.pairwise_margin,
        temperature=args.rank_safe_anchor_temperature,
    )
    positive_anchor = positive_anchor_loss(
        baseline_scores=baseline_scores.detach(),
        boundary_top_k=args.boundary_top_k,
        generated_scores=generated_scores,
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
        + args.recall_boundary_weight * edge_boundary
        + args.rank_safe_top_anchor_weight * top_anchor
        + args.rank_safe_positive_anchor_weight * positive_anchor
        + args.delta_l2_weight * regularizer
    )
    return {
        'boundary': edge_boundary,
        'dense_margin': dense_margin,
        'dense_rank': dense_rank,
        'faithfulness': faithfulness['loss'],
        'loss': loss,
        'regularizer': regularizer,
        'retrieval': retrieval,
    }


def render_reports(
    report_root: Path,
    run_md_path: Path,
    payload: dict[str, Any],
) -> None:
    lines = [
        '# M639 / P1.13 Rank-Safe Boundary Query Canary',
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
        *m638.render_metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *m638.render_metric_table(payload['splits']['test']['macro']),
        '',
        '## Trace',
        '',
        '```json',
        json.dumps(payload['trace'], indent=2, sort_keys=True),
        '```',
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ]
    run_md_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    report = [
        '# M639 / P1.13 Rank-Safe Boundary Query Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'M639 keeps M638 boundary-positive mining but replaces blunt boundary',
        'promotion with rank-safe promotion.  Boundary positives compete only',
        'with the top100 edge band, while top-head ordering and existing',
        'top100 positives are anchored.',
        '',
        '## Boundary Audit',
        '',
        '```json',
        json.dumps(payload['audit']['splits'], indent=2, sort_keys=True),
        '```',
        '',
        '## Test Boundary Macro',
        '',
        *m638.render_metric_table(payload['boundary_splits']['test']['macro']),
        '',
        '## Test All Macro',
        '',
        *m638.render_metric_table(payload['splits']['test']['macro']),
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(payload['decision'], indent=2, sort_keys=True),
        '```',
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m639-p1p13-rank-safe-boundary-query-report.md').write_text(
        '\n'.join(report) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    m638.train_query_loss = train_query_loss
    m638.render_reports = render_reports
    m638.log = log
    payload = m638.train(args)
    payload['schema'] = args.schema
    output_root = args.output_root / args.run_name
    write_json(output_root / f'{args.run_name}.json', payload)
    render_reports(args.report_root, output_root / f'{args.run_name}.md', payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
