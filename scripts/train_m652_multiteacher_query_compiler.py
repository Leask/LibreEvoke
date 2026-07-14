#!/usr/bin/env python3
"""M652 multi-teacher query-side generated-posting canary.

M652 keeps the M637-M640 constraint that document postings and index geometry
are frozen.  It changes only the query-side generated posting objective.

The objective combines:

- dense/rank preservation from M637,
- boundary crossing from M640,
- rank-safe positive anchoring from M639,
- a narrow tail precision auxiliary inspired by M650.

This is intentionally a small canary, not a full-matrix evaluator.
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


DEFAULT_OUTPUT_ROOT = Path('runs/ii42-m652-p1p16-multiteacher-query-v1')
DEFAULT_RUN_NAME = 'm652_multiteacher_query_seed6521'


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
    args.pair_replacement_tail_width = _env_int(
        'PAIR_REPLACEMENT_TAIL_WIDTH',
        16,
    )
    args.pair_replacement_weight = _env_float(
        'PAIR_REPLACEMENT_WEIGHT',
        4.0,
    )
    args.precision_tail_width = _env_int('PRECISION_TAIL_WIDTH', 6)
    args.precision_auxiliary_weight = _env_float(
        'PRECISION_AUXILIARY_WEIGHT',
        0.75,
    )
    args.tail_anchor_width = _env_int('TAIL_ANCHOR_WIDTH', 32)
    args.tail_anchor_weight = _env_float('TAIL_ANCHOR_WEIGHT', 0.55)
    args.head_anchor_k = _env_int('HEAD_ANCHOR_K', 40)
    args.head_anchor_weight = _env_float('HEAD_ANCHOR_WEIGHT', 0.25)
    args.positive_anchor_weight = _env_float(
        'POSITIVE_ANCHOR_WEIGHT',
        0.30,
    )
    args.anchor_temperature = _env_float('ANCHOR_TEMPERATURE', 0.06)
    args.schema = 'm652_multiteacher_query_canary_v1'
    return args


def log(message: str) -> None:
    print(f'[m652] {message}', flush=True)


def _zero_like_score(scores: torch.Tensor) -> torch.Tensor:
    return scores.sum() * 0.0


def _top_order(scores: torch.Tensor, top_k: int) -> torch.Tensor:
    limit = min(max(1, int(top_k)), int(scores.numel()))
    return torch.topk(scores, k=limit).indices


def _mask_from_indices(
    scores: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[indices] = True
    return mask


def pairwise_replacement_loss(
    *,
    baseline_scores: torch.Tensor,
    boundary_top_k: int,
    generated_scores: torch.Tensor,
    hard_negatives: int,
    labels: torch.Tensor,
    margin: float,
    tail_width: int,
) -> torch.Tensor:
    """Push boundary positives above replaceable top100 tail negatives.

    M640 compared each boundary positive with a tail-score mean.  M652 makes
    the signal pairwise and query-local so one bad negative cannot be hidden by
    the mean threshold.
    """
    order = _top_order(baseline_scores, boundary_top_k)
    top_mask = _mask_from_indices(baseline_scores, order)
    positives = labels > 0.0
    boundary_positives = positives & ~top_mask
    if boundary_positives.sum() == 0:
        return _zero_like_score(generated_scores)
    tail_start = max(0, int(order.numel()) - max(1, int(tail_width)))
    tail_mask = _mask_from_indices(baseline_scores, order[tail_start:])
    replaceable = tail_mask & ~positives
    if replaceable.sum() == 0:
        replaceable = top_mask & ~positives
    if replaceable.sum() == 0:
        return _zero_like_score(generated_scores)
    pos_scores = generated_scores[boundary_positives]
    neg_scores = generated_scores[replaceable]
    if hard_negatives > 0 and int(neg_scores.numel()) > hard_negatives:
        neg_scores = torch.topk(neg_scores, k=hard_negatives).values
    return F.softplus(margin + neg_scores[:, None] - pos_scores[None, :]).mean()


def tail_anchor_loss(
    *,
    baseline_scores: torch.Tensor,
    boundary_top_k: int,
    generated_scores: torch.Tensor,
    margin: float,
    tail_width: int,
    temperature: float,
) -> torch.Tensor:
    """Preserve top100 edge geometry while allowing boundary crossing."""
    order = _top_order(baseline_scores, boundary_top_k)
    if int(order.numel()) < 2:
        return _zero_like_score(generated_scores)
    tail_start = max(0, int(order.numel()) - max(2, int(tail_width)))
    tail_indices = order[tail_start:]
    if int(tail_indices.numel()) < 2:
        return _zero_like_score(generated_scores)
    teacher_scores = baseline_scores[tail_indices]
    student_scores = generated_scores[tail_indices]
    scale = max(float(temperature), 1.0e-5)
    teacher = F.softmax(teacher_scores / scale, dim=0)
    log_probs = F.log_softmax(student_scores / scale, dim=0)
    listwise = -(teacher * log_probs).sum()
    adjacent = F.softplus(
        margin + student_scores[1:] - student_scores[:-1],
    ).mean()
    return listwise + adjacent


def combined_gate(
    *,
    all_gate: dict[str, Any],
    boundary_gate: dict[str, Any],
) -> dict[str, Any]:
    """Use M638 selection checks plus explicit M652 strict diagnostics."""
    checks = {
        'all_dense_overlap_guard': all_gate['checks']['dense_overlap_guard'],
        'all_map_non_negative': all_gate['checks']['map_non_negative'],
        'all_mrr_guard': all_gate['checks']['mrr_guard'],
        'all_ndcg_guard': all_gate['checks']['ndcg_guard'],
        'boundary_map_non_negative': (
            boundary_gate['checks']['map_non_negative']
        ),
        'boundary_recall_positive': boundary_gate['checks']['recall_positive'],
        'trained_checkpoint_selected': (
            boundary_gate['checks']['trained_checkpoint_selected']
        ),
    }
    strict_checks = {
        **checks,
        'all_recall_positive': all_gate['checks']['recall_positive'],
        'boundary_ndcg_guard': boundary_gate['checks']['ndcg_guard'],
        'boundary_mrr_guard': boundary_gate['checks']['mrr_guard'],
    }
    failed = [key for key, value in checks.items() if not value]
    strict_failed = [
        key for key, value in strict_checks.items()
        if not value
    ]
    return {
        'all_gate': all_gate,
        'boundary_gate': boundary_gate,
        'checks': checks,
        'failed_checks': failed,
        'status': 'smoke_gate_passed' if not failed else 'smoke_gate_failed',
        'strict_failed_checks': strict_failed,
        'strict_promotion_status': (
            'strict_gate_passed' if not strict_failed else 'strict_gate_failed'
        ),
    }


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
    pair_replacement = pairwise_replacement_loss(
        baseline_scores=baseline_scores.detach(),
        boundary_top_k=args.boundary_top_k,
        generated_scores=generated_scores,
        hard_negatives=args.hard_negatives,
        labels=labels,
        margin=args.pairwise_margin,
        tail_width=args.pair_replacement_tail_width,
    )
    precision_auxiliary = pairwise_replacement_loss(
        baseline_scores=baseline_scores.detach(),
        boundary_top_k=args.boundary_top_k,
        generated_scores=generated_scores,
        hard_negatives=args.hard_negatives,
        labels=labels,
        margin=args.pairwise_margin,
        tail_width=args.precision_tail_width,
    )
    tail_anchor = tail_anchor_loss(
        baseline_scores=baseline_scores.detach(),
        boundary_top_k=args.boundary_top_k,
        generated_scores=generated_scores,
        margin=args.pairwise_margin,
        tail_width=args.tail_anchor_width,
        temperature=args.anchor_temperature,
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
    boundary = pair_replacement + precision_auxiliary
    loss = (
        args.faithfulness_weight * faithfulness['loss']
        + args.retrieval_weight * retrieval
        + args.dense_rank_weight * dense_listwise
        + args.dense_margin_weight * dense_margin
        + args.pair_replacement_weight * pair_replacement
        + args.precision_auxiliary_weight * precision_auxiliary
        + args.tail_anchor_weight * tail_anchor
        + args.head_anchor_weight * head_anchor
        + args.positive_anchor_weight * positive_anchor
        + args.delta_l2_weight * regularizer
    )
    return {
        'boundary': boundary,
        'dense_margin': dense_margin,
        'dense_rank': dense_rank + tail_anchor + head_anchor,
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
    config = payload.get('config', {})
    lines = [
        '# M652 / P1.16 Multi-Teacher Query Canary',
        '',
        f"Status: `{payload['decision']['status']}`",
        f"Strict: `{payload['decision'].get('strict_promotion_status')}`",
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
        '## Key Config',
        '',
        '```json',
        json.dumps({
            'pair_replacement_tail_width': config.get(
                'pair_replacement_tail_width',
            ),
            'pair_replacement_weight': config.get('pair_replacement_weight'),
            'precision_auxiliary_weight': config.get(
                'precision_auxiliary_weight',
            ),
            'precision_tail_width': config.get('precision_tail_width'),
            'tail_anchor_weight': config.get('tail_anchor_weight'),
            'tail_anchor_width': config.get('tail_anchor_width'),
        }, indent=2, sort_keys=True),
        '```',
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
        '# M652 / P1.16 Multi-Teacher Query Report',
        '',
        f"Status: `{payload['decision']['status']}`",
        f"Strict: `{payload['decision'].get('strict_promotion_status')}`",
        '',
        'M652 is the first canary after the M651 target audit.  It keeps',
        'document postings frozen and combines replacement crossing, dense',
        'rank preservation, top/head anchoring, positive anchoring, and a',
        'narrow-tail precision auxiliary.  This tests whether first-stage',
        'query-side generated postings can absorb the useful parts of the',
        'M646 recall teacher and the M650 precision teacher without returning',
        'to a post-hoc reranker.',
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
        '',
        '## Conclusion',
        '',
        _conclusion(payload),
    ]
    (report_root / 'docs/research-reports/m0600-m0699/ii42-m652-p1p16-multiteacher-query-report.md').write_text(
        '\n'.join(report) + '\n',
        encoding='utf-8',
    )


def _conclusion(payload: dict[str, Any]) -> str:
    decision = payload.get('decision', {})
    strict = decision.get('strict_promotion_status')
    if strict == 'strict_gate_passed':
        return (
            'M652 passed the strict canary gate.  The next step is to rerun '
            'with a larger query budget before any shared15 expansion.'
        )
    failed = decision.get('strict_failed_checks', [])
    return (
        'M652 did not pass the strict promotion gate.  Treat this as a '
        f'target-shape diagnostic; failed checks: {failed}.'
    )


def main() -> int:
    args = parse_args()
    m638.combined_gate = combined_gate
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
