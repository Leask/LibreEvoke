#!/usr/bin/env python3
"""Audit M1701 listwise, contrastive, and sparse-cost gradients."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from train_m1690_paired_sparse_kd import (
    load_model,
    pooled_impacts,
    set_seed,
    source_signature,
)


SCHEMA = 'm1701_objective_gradient_audit_v1'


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
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--document-batch-size', type=int, default=32)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.3)
    parser.add_argument('--contrastive-temperature', type=float, default=0.01)
    parser.add_argument('--contrastive-weight', type=float, default=0.1)
    parser.add_argument('--cost-weight', type=float, default=0.05)
    parser.add_argument('--false-negative-ratio', type=float, default=0.6)
    parser.add_argument('--dominance-limit', type=float, default=20.0)
    parser.add_argument('--seed', type=int, default=1701)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def verify_teacher_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != 'm1701_cross_teacher_v1':
        raise ValueError('unexpected M1701 teacher schema')
    if not bool(payload.get('gate', {}).get('pass')):
        raise ValueError('M1701 teacher gate did not pass')
    config = payload.get('config', {})
    if config.get('teacher_kind') != 'rankt5':
        raise ValueError('objective audit requires the pinned RankT5 teacher')
    if int(config.get('rows', 0)) != 2048:
        raise ValueError('objective audit requires the locked 2,048 rows')
    return payload


def load_rows(
    path: Path,
    *,
    count: int,
    candidates: int,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as parquet

    columns = [
        'query_id',
        'query',
        'candidate_doc_ids',
        'candidate_texts',
        'teacher_scores',
        'teacher_positive_top1',
    ]
    rows = parquet.read_table(path, columns=columns).slice(0, count).to_pylist()
    if len(rows) != count:
        raise ValueError(f'expected {count} teacher rows, found {len(rows)}')
    for row in rows:
        for key in ('candidate_doc_ids', 'candidate_texts', 'teacher_scores'):
            if len(row[key]) != candidates:
                raise ValueError(f'{key} does not have {candidates} values')
        if not bool(row['teacher_positive_top1']):
            raise ValueError('teacher eligible data contains a failed row')
    return rows


def listwise_kl(
    queries: torch.Tensor,
    documents: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    student_temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    if documents.ndim != 3 or queries.ndim != 2:
        raise ValueError('listwise representations have invalid ranks')
    if documents.shape[0] != queries.shape[0]:
        raise ValueError('listwise batch dimensions differ')
    student_scores = torch.einsum('bd,bld->bl', queries, documents)
    student_log = torch.nn.functional.log_softmax(
        student_scores / student_temperature,
        dim=1,
    )
    teacher_log = torch.nn.functional.log_softmax(
        teacher_scores / teacher_temperature,
        dim=1,
    )
    return torch.nn.functional.kl_div(
        student_log,
        teacher_log,
        reduction='batchmean',
        log_target=True,
    )


def contrastive_loss(
    queries: torch.Tensor,
    documents: torch.Tensor,
    candidate_ids: Sequence[Sequence[str]],
    teacher_scores: torch.Tensor,
    *,
    temperature: float,
    false_negative_ratio: float,
) -> torch.Tensor:
    batch, candidates, dimensions = documents.shape
    if queries.shape != (batch, dimensions):
        raise ValueError('contrastive query/document dimensions differ')
    flat_documents = documents.reshape(batch * candidates, dimensions)
    logits = flat_documents @ queries.T / temperature
    valid = torch.ones_like(logits, dtype=torch.bool)
    flat_ids = [doc_id for row in candidate_ids for doc_id in row]
    for query_index, row_ids in enumerate(candidate_ids):
        positive_score = teacher_scores[query_index, 0]
        protected = {
            doc_id
            for doc_id, score in zip(
                row_ids,
                teacher_scores[query_index],
                strict=True,
            )
            if score > false_negative_ratio * positive_score
        }
        own_positive = query_index * candidates
        for document_index, doc_id in enumerate(flat_ids):
            if doc_id in protected and document_index != own_positive:
                valid[document_index, query_index] = False
    logits = logits.masked_fill(~valid, -torch.inf)
    positive_indices = torch.arange(batch, device=queries.device) * candidates
    query_indices = torch.arange(batch, device=queries.device)
    positive_logits = logits[positive_indices, query_indices]
    denominator = torch.logsumexp(logits, dim=0)
    return torch.mean(denominator - positive_logits)


def flops_loss(documents: torch.Tensor) -> torch.Tensor:
    if documents.ndim != 3:
        raise ValueError('FLOPS input must be a candidate matrix')
    flat = documents.reshape(-1, documents.shape[-1])
    return torch.square(flat.abs().mean(dim=0)).sum()


def mean_entropy(scores: torch.Tensor, *, temperature: float) -> float:
    log_probabilities = torch.nn.functional.log_softmax(
        scores / temperature,
        dim=1,
    )
    probabilities = torch.exp(log_probabilities)
    return float(torch.mean(-torch.sum(probabilities * log_probabilities, dim=1)))


def score_scale_summary(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    student_temperature: float,
    teacher_temperature: float,
) -> dict[str, float]:
    student_std = float(torch.median(torch.std(student_scores, dim=1)))
    teacher_std = float(torch.median(torch.std(teacher_scores, dim=1)))
    matched_temperature = (
        student_std / max(teacher_std, 1.0e-12) * teacher_temperature
    )
    return {
        'student_row_std_p50': student_std,
        'teacher_row_std_p50': teacher_std,
        'locked_student_temperature': student_temperature,
        'teacher_temperature': teacher_temperature,
        'entropy_matched_student_temperature': matched_temperature,
        'student_entropy_locked': mean_entropy(
            student_scores,
            temperature=student_temperature,
        ),
        'student_entropy_matched': mean_entropy(
            student_scores,
            temperature=matched_temperature,
        ),
        'teacher_entropy': mean_entropy(
            teacher_scores,
            temperature=teacher_temperature,
        ),
    }


def term_gradient(
    queries: torch.Tensor,
    documents: torch.Tensor,
    loss_fn: Any,
    *,
    weight: float,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    query_leaf = queries.detach().requires_grad_(True)
    document_leaf = documents.detach().requires_grad_(True)
    raw_loss = loss_fn(query_leaf, document_leaf)
    weighted_loss = raw_loss * weight
    query_gradient, document_gradient = torch.autograd.grad(
        weighted_loss,
        (query_leaf, document_leaf),
        allow_unused=True,
    )
    if query_gradient is None:
        query_gradient = torch.zeros_like(query_leaf)
    if document_gradient is None:
        document_gradient = torch.zeros_like(document_leaf)
    return float(raw_loss.detach()), query_gradient, document_gradient


def combined_norm(
    query_gradient: torch.Tensor,
    document_gradient: torch.Tensor,
) -> float:
    squared = torch.sum(query_gradient.double() ** 2)
    squared += torch.sum(document_gradient.double() ** 2)
    return float(torch.sqrt(squared))


def combined_cosine(
    left: tuple[torch.Tensor, torch.Tensor],
    right: tuple[torch.Tensor, torch.Tensor],
) -> float:
    numerator = torch.sum(left[0].double() * right[0].double())
    numerator += torch.sum(left[1].double() * right[1].double())
    left_norm = combined_norm(*left)
    right_norm = combined_norm(*right)
    return float(numerator / max(left_norm * right_norm, 1.0e-30))


def objective_gate(
    norms: Mapping[str, float],
    cosines: Mapping[str, float],
    *,
    dominance_limit: float,
) -> dict[str, Any]:
    values = list(norms.values())
    finite = all(math.isfinite(value) and value > 0.0 for value in values)
    finite = finite and all(math.isfinite(value) for value in cosines.values())
    dominance = max(values) / max(min(values), 1.0e-30)
    conflict = any(value < 0.0 for value in cosines.values())
    projection = dominance > dominance_limit or conflict
    return {
        'finite': finite,
        'dominance_ratio': dominance,
        'dominance_pass': dominance <= dominance_limit,
        'negative_cosine': conflict,
        'requires_projection': projection,
        'pass': finite,
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1701 Objective Gradient Audit',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Term | Raw loss | Applied weight | Combined gradient norm |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name, row in payload['terms'].items():
        lines.append(
            f"| {name} | {row['raw_loss']:.6f} | {row['weight']:.6f} | "
            f"{row['gradient_norm']:.6f} |"
        )
    lines.extend(['', '| Pair | Cosine |', '| --- | ---: |'])
    for name, value in payload['cosines'].items():
        lines.append(f'| {name} | {value:.6f} |')
    lines.extend(
        [
            '',
            f"- Dominance ratio: `{payload['gate']['dominance_ratio']:.6f}`",
            f"- Projection required: `{payload['gate']['requires_projection']}`",
            f"- Locked student entropy: "
            f"`{payload['score_scale']['student_entropy_locked']:.6f}`",
            f"- Teacher entropy: "
            f"`{payload['score_scale']['teacher_entropy']:.6f}`",
            f"- Entropy-matched student temperature: "
            f"`{payload['score_scale']['entropy_matched_student_temperature']:.6f}`",
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    locked = (
        args.rows == 32
        and args.candidates == 16
        and args.student_temperature == 0.05
        and args.teacher_temperature == 0.3
        and args.contrastive_temperature == 0.01
        and args.contrastive_weight == 0.1
        and args.cost_weight == 0.05
        and args.false_negative_ratio == 0.6
        and args.dominance_limit == 20.0
    )
    if not locked:
        raise ValueError('M1701 objective audit arguments are locked')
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
        student_temperature=args.student_temperature,
        teacher_temperature=args.teacher_temperature,
    )
    specifications = {
        'listwise': (
            1.0,
            lambda q, d: listwise_kl(
                q,
                d,
                teacher_scores,
                student_temperature=args.student_temperature,
                teacher_temperature=args.teacher_temperature,
            ),
        ),
        'contrastive': (
            args.contrastive_weight,
            lambda q, d: contrastive_loss(
                q,
                d,
                candidate_ids,
                teacher_scores,
                temperature=args.contrastive_temperature,
                false_negative_ratio=args.false_negative_ratio,
            ),
        ),
        'document_flops': (
            args.cost_weight,
            lambda _q, d: flops_loss(d),
        ),
    }
    gradients = {}
    terms = {}
    for name, (weight, loss_fn) in specifications.items():
        raw_loss, query_gradient, document_gradient = term_gradient(
            queries,
            documents,
            loss_fn,
            weight=weight,
        )
        gradients[name] = (query_gradient, document_gradient)
        terms[name] = {
            'raw_loss': raw_loss,
            'weight': weight,
            'gradient_norm': combined_norm(
                query_gradient,
                document_gradient,
            ),
        }
    names = tuple(gradients)
    cosines = {
        f'{names[left]}_vs_{names[right]}': combined_cosine(
            gradients[names[left]],
            gradients[names[right]],
        )
        for left in range(len(names))
        for right in range(left + 1, len(names))
    }
    gate = objective_gate(
        {name: row['gradient_norm'] for name, row in terms.items()},
        cosines,
        dominance_limit=args.dominance_limit,
    )
    if not gate['pass']:
        decision = 'stop_m1701_nonfinite_objective'
    elif gate['requires_projection']:
        decision = 'require_projected_constraint_canary'
    else:
        decision = 'authorize_scalar_objective_canary'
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
        'cosines': cosines,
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
