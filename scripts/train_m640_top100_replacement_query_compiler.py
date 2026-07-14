#!/usr/bin/env python3
"""M640 top100 replacement query compiler probe.

M640 keeps M638 boundary-positive mining, but trains a direct top100 replacement
surrogate.  A boundary positive must beat the lowest non-relevant top100
candidate while head positives and dense-local geometry are anchored.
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
    delta_l2,
    dense_rank_losses,
)
from train_m639_rank_safe_boundary_query_compiler import (  # noqa: E402
    positive_anchor_loss,
    top_anchor_loss,
)


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m640-p1p14-top100-replacement-query-v1')
DEFAULT_RUN_NAME = 'm640_top100_replacement_seed6401'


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
    args.replacement_tail_width = _env_int('REPLACEMENT_TAIL_WIDTH', 12)
    args.replacement_weight = _env_float('REPLACEMENT_WEIGHT', 5.0)
    args.replacement_margin = _env_float('REPLACEMENT_MARGIN', 0.005)
    args.head_anchor_k = _env_int('HEAD_ANCHOR_K', 40)
    args.head_anchor_weight = _env_float('HEAD_ANCHOR_WEIGHT', 0.25)
    args.positive_anchor_weight = _env_float('POSITIVE_ANCHOR_WEIGHT', 0.15)
    args.anchor_temperature = _env_float('ANCHOR_TEMPERATURE', 0.06)
    args.schema = 'm640_top100_replacement_query_canary_v1'
    return args


def log(message: str) -> None:
    print(f'[m640] {message}', flush=True)


def replacement_threshold_loss(
    *,
    baseline_scores: torch.Tensor,
    boundary_top_k: int,
    generated_scores: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
    tail_width: int,
) -> torch.Tensor:
    """Push boundary positives just above replaceable top100 tail negatives."""
    top_k = min(max(1, int(boundary_top_k)), int(baseline_scores.numel()))
    order = torch.topk(baseline_scores, k=top_k).indices
    top_mask = torch.zeros_like(baseline_scores, dtype=torch.bool)
    top_mask[order] = True
    positives = labels > 0.0
    boundary_positives = positives & ~top_mask
    if boundary_positives.sum() == 0:
        return generated_scores.sum() * 0.0
    tail_start = max(0, top_k - max(1, int(tail_width)))
    tail_indices = order[tail_start:top_k]
    tail_mask = torch.zeros_like(baseline_scores, dtype=torch.bool)
    tail_mask[tail_indices] = True
    replaceable = tail_mask & ~positives
    if replaceable.sum() == 0:
        replaceable = top_mask & ~positives
    if replaceable.sum() == 0:
        return generated_scores.sum() * 0.0
    pos_scores = generated_scores[boundary_positives]
    threshold = generated_scores[replaceable].mean()
    return F.softplus(margin + threshold - pos_scores).mean()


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
    replacement = replacement_threshold_loss(
        baseline_scores=baseline_scores.detach(),
        boundary_top_k=args.boundary_top_k,
        generated_scores=generated_scores,
        labels=labels,
        margin=args.replacement_margin,
        tail_width=args.replacement_tail_width,
    )
    head_anchor = top_anchor_loss(
        anchor_top_k=args.head_anchor_k,
        baseline_scores=baseline_scores.detach(),
        generated_scores=generated_scores,
        margin=args.pairwise_margin,
        temperature=args.anchor_temperature,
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
        + args.replacement_weight * replacement
        + args.head_anchor_weight * head_anchor
        + args.positive_anchor_weight * positive_anchor
        + args.delta_l2_weight * regularizer
    )
    return {
        'boundary': replacement,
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
        '# M640 / P1.14 Top100 Replacement Query Canary',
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
        '# M640 / P1.14 Top100 Replacement Query Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        'M640 replaces scalar boundary blending with an explicit top100',
        'replacement surrogate.  Boundary positives must beat the lowest',
        'non-relevant top100 tail candidates while head positives and dense',
        'local geometry are anchored.',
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
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m640-p1p14-top100-replacement-query-report.md').write_text(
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
