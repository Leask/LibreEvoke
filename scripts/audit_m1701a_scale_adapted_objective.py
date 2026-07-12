#!/usr/bin/env python3
"""Audit the scale-adapted M1701A retrieval objective."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from audit_m1701_objective_gradients import (
    combined_cosine,
    combined_norm,
    contrastive_loss,
    flops_loss,
    listwise_kl,
    load_rows,
    mean_entropy,
    score_scale_summary,
    term_gradient,
    verify_teacher_summary,
)
from train_m1690_paired_sparse_kd import (
    load_model,
    pooled_impacts,
    set_seed,
    source_signature,
)


SCHEMA = 'm1701a_scale_adapted_gradient_audit_v1'
Gradient = tuple[torch.Tensor, torch.Tensor]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-data', type=Path, required=True)
    parser.add_argument('--teacher-summary', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=32)
    parser.add_argument('--candidates', type=int, default=16)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=192)
    parser.add_argument('--document-batch-size', type=int, default=32)
    parser.add_argument('--teacher-temperature', type=float, default=0.3)
    parser.add_argument('--contrastive-temperature', type=float, default=0.01)
    parser.add_argument('--contrastive-weight', type=float, default=0.1)
    parser.add_argument('--false-negative-ratio', type=float, default=0.6)
    parser.add_argument('--dominance-limit', type=float, default=20.0)
    parser.add_argument('--entropy-gap-limit', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=1701)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def normalized_contrastive_loss(
    queries: torch.Tensor,
    documents: torch.Tensor,
    candidate_ids: list[list[str]],
    teacher_scores: torch.Tensor,
    *,
    temperature: float,
    false_negative_ratio: float,
) -> torch.Tensor:
    """Apply CADET InfoNCE on the normalized representation it assumes."""
    normalized_queries = torch.nn.functional.normalize(queries, dim=1)
    normalized_documents = torch.nn.functional.normalize(documents, dim=2)
    return contrastive_loss(
        normalized_queries,
        normalized_documents,
        candidate_ids,
        teacher_scores,
        temperature=temperature,
        false_negative_ratio=false_negative_ratio,
    )


def gradient_dot(left: Gradient, right: Gradient) -> float:
    value = torch.sum(left[0].double() * right[0].double())
    value += torch.sum(left[1].double() * right[1].double())
    return float(value)


def add_gradients(left: Gradient, right: Gradient) -> Gradient:
    return left[0] + right[0], left[1] + right[1]


def project_against_constraint(
    candidate: Gradient,
    reference: Gradient,
) -> tuple[Gradient, bool]:
    """Project a gradient into the non-conflicting GEM half-space."""
    dot = gradient_dot(candidate, reference)
    if dot >= 0.0:
        return candidate, False
    denominator = combined_norm(*reference) ** 2
    if denominator <= 0.0:
        raise ValueError('cannot project against a zero gradient')
    coefficient = dot / denominator
    projected = (
        candidate[0] - coefficient * reference[0],
        candidate[1] - coefficient * reference[1],
    )
    return projected, True


def audit_gate(
    *,
    term_norms: Mapping[str, float],
    entropy_gap: float,
    contrastive_loss_value: float,
    contrastive_gradient_norm: float,
    retrieval_vs_primary_dot: float,
    projected_vs_cost_dot: float,
    dominance_limit: float,
    entropy_gap_limit: float,
) -> dict[str, Any]:
    values = list(term_norms.values())
    finite = all(math.isfinite(value) and value > 0.0 for value in values)
    retrieval_norms = [
        term_norms['listwise'],
        term_norms['contrastive'],
    ]
    dominance = max(retrieval_norms) / max(min(retrieval_norms), 1.0e-30)
    checks = {
        'finite_nonzero_terms': finite,
        'entropy_calibrated': entropy_gap <= entropy_gap_limit,
        'contrastive_active': (
            math.isfinite(contrastive_loss_value)
            and contrastive_loss_value > 1.0e-8
            and contrastive_gradient_norm > 1.0e-8
        ),
        'retrieval_term_balance': dominance <= dominance_limit,
        'primary_descent_preserved': retrieval_vs_primary_dot >= -1.0e-8,
        'cost_constraint_preserved': projected_vs_cost_dot >= -1.0e-8,
    }
    return {
        'checks': checks,
        'pass': all(checks.values()),
        'retrieval_term_dominance': dominance,
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1701A Scale-Adapted Objective Audit',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Term | Raw loss | Weight/role | Gradient norm |',
        '| --- | ---: | --- | ---: |',
    ]
    for name, row in payload['terms'].items():
        lines.append(
            f"| {name} | {row['raw_loss']:.6f} | {row['role']} | "
            f"{row['gradient_norm']:.6f} |"
        )
    lines.extend(
        [
            '',
            f"- Selected student temperature: "
            f"`{payload['score_scale']['selected_student_temperature']:.6f}`",
            f"- Selected/teacher entropy gap: "
            f"`{payload['score_scale']['selected_entropy_gap']:.6f}`",
            f"- Auxiliary projection applied: "
            f"`{payload['projection']['auxiliary_applied']}`",
            f"- Cost projection applied: "
            f"`{payload['projection']['cost_applied']}`",
            f"- Retrieval-term dominance: "
            f"`{payload['gate']['retrieval_term_dominance']:.6f}`",
            '',
            '## Checks',
            '',
        ]
    )
    for name, passed in payload['gate']['checks'].items():
        lines.append(f'- {name}: `{passed}`')
    lines.append('')
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    locked = (
        args.rows == 32
        and args.candidates == 16
        and args.teacher_temperature == 0.3
        and args.contrastive_temperature == 0.01
        and args.contrastive_weight == 0.1
        and args.false_negative_ratio == 0.6
        and args.dominance_limit == 20.0
        and args.entropy_gap_limit == 0.15
    )
    if not locked:
        raise ValueError('M1701A objective audit arguments are locked')

    teacher_summary = verify_teacher_summary(args.teacher_summary)
    rows = load_rows(
        args.teacher_data,
        count=args.rows,
        candidates=args.candidates,
    )
    set_seed(args.seed)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    tokenizer, model = load_model(args.model_path, device)
    model.eval()
    with torch.no_grad():
        queries = pooled_impacts(
            model,
            tokenizer,
            [str(row['query']) for row in rows],
            device=device,
            max_length=args.query_max_length,
        ).float()
        flat_texts = [
            str(text)
            for row in rows
            for text in row['candidate_texts']
        ]
        document_batches = []
        for start in range(0, len(flat_texts), args.document_batch_size):
            document_batches.append(
                pooled_impacts(
                    model,
                    tokenizer,
                    flat_texts[start:start + args.document_batch_size],
                    device=device,
                    max_length=args.document_max_length,
                ).float()
            )
        documents = torch.cat(document_batches).reshape(
            args.rows,
            args.candidates,
            -1,
        )

    teacher_scores = torch.tensor(
        [row['teacher_scores'] for row in rows],
        dtype=torch.float32,
        device=device,
    )
    candidate_ids = [row['candidate_doc_ids'] for row in rows]
    student_scores = torch.einsum('bd,bld->bl', queries, documents)
    scale = score_scale_summary(
        student_scores,
        teacher_scores,
        student_temperature=0.05,
        teacher_temperature=args.teacher_temperature,
    )
    selected_temperature = scale['entropy_matched_student_temperature']
    selected_entropy = mean_entropy(
        student_scores,
        temperature=selected_temperature,
    )
    entropy_gap = abs(selected_entropy - scale['teacher_entropy'])
    scale.update(
        {
            'selected_student_temperature': selected_temperature,
            'selected_student_entropy': selected_entropy,
            'selected_entropy_gap': entropy_gap,
        }
    )

    listwise_raw, listwise_query, listwise_document = term_gradient(
        queries,
        documents,
        lambda q, d: listwise_kl(
            q,
            d,
            teacher_scores,
            student_temperature=selected_temperature,
            teacher_temperature=args.teacher_temperature,
        ),
        weight=1.0,
    )
    contrastive_raw, contrastive_query, contrastive_document = term_gradient(
        queries,
        documents,
        lambda q, d: normalized_contrastive_loss(
            q,
            d,
            candidate_ids,
            teacher_scores,
            temperature=args.contrastive_temperature,
            false_negative_ratio=args.false_negative_ratio,
        ),
        weight=args.contrastive_weight,
    )
    cost_raw, cost_query, cost_document = term_gradient(
        queries,
        documents,
        lambda _q, d: flops_loss(d),
        weight=1.0,
    )

    listwise_gradient = (listwise_query, listwise_document)
    contrastive_gradient = (contrastive_query, contrastive_document)
    cost_gradient = (cost_query, cost_document)
    projected_auxiliary, auxiliary_applied = project_against_constraint(
        contrastive_gradient,
        listwise_gradient,
    )
    retrieval_gradient = add_gradients(
        listwise_gradient,
        projected_auxiliary,
    )
    projected_retrieval, cost_applied = project_against_constraint(
        retrieval_gradient,
        cost_gradient,
    )

    terms = {
        'listwise': {
            'raw_loss': listwise_raw,
            'role': 'primary; weight=1.0',
            'gradient_norm': combined_norm(*listwise_gradient),
        },
        'contrastive': {
            'raw_loss': contrastive_raw,
            'role': f'auxiliary; weight={args.contrastive_weight}',
            'gradient_norm': combined_norm(*contrastive_gradient),
        },
        'document_flops': {
            'raw_loss': cost_raw,
            'role': 'hard constraint; no scalar weight',
            'gradient_norm': combined_norm(*cost_gradient),
        },
    }
    projection = {
        'auxiliary_applied': auxiliary_applied,
        'cost_applied': cost_applied,
        'listwise_vs_contrastive_cosine': combined_cosine(
            listwise_gradient,
            contrastive_gradient,
        ),
        'retrieval_vs_cost_cosine_before': combined_cosine(
            retrieval_gradient,
            cost_gradient,
        ),
        'retrieval_vs_cost_cosine_after': combined_cosine(
            projected_retrieval,
            cost_gradient,
        ),
        'retrieval_vs_primary_dot': gradient_dot(
            retrieval_gradient,
            listwise_gradient,
        ),
        'projected_vs_cost_dot': gradient_dot(
            projected_retrieval,
            cost_gradient,
        ),
        'retrieval_gradient_norm': combined_norm(*retrieval_gradient),
        'projected_gradient_norm': combined_norm(*projected_retrieval),
    }
    gate = audit_gate(
        term_norms={name: row['gradient_norm'] for name, row in terms.items()},
        entropy_gap=entropy_gap,
        contrastive_loss_value=contrastive_raw,
        contrastive_gradient_norm=terms['contrastive']['gradient_norm'],
        retrieval_vs_primary_dot=projection['retrieval_vs_primary_dot'],
        projected_vs_cost_dot=projection['projected_vs_cost_dot'],
        dominance_limit=args.dominance_limit,
        entropy_gap_limit=args.entropy_gap_limit,
    )
    decision = (
        'authorize_m1701a_projected_four_update_canary'
        if gate['pass']
        else 'stop_m1701a_scale_adapted_objective'
    )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            **vars(args),
            'teacher_data': source_signature(args.teacher_data),
            'teacher_summary': source_signature(args.teacher_summary),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
        },
        'teacher_revision': teacher_summary['config']['teacher_revision'],
        'score_scale': scale,
        'terms': terms,
        'projection': projection,
        'gate': gate,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(decision)


if __name__ == '__main__':
    main()
