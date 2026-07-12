#!/usr/bin/env python3
"""Run the fixed four-update M1701A projected GradCache canary."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch

from audit_m1700_positive_pair_memory import gradients_finite
from audit_m1701_objective_gradients import (
    flops_loss,
    listwise_kl,
    term_gradient,
    verify_teacher_summary,
)
from audit_m1701a_scale_adapted_objective import (
    normalized_contrastive_loss,
)
from train_m1690_paired_sparse_kd import (
    load_model,
    set_seed,
    source_signature,
)
from train_m1700_gradcache_canary import (
    cached_representations,
    maybe_start_clearml,
    replay_representation_gradients,
)


SCHEMA = 'm1701a_projected_gradcache_canary_v1'
ParameterGradient = dict[str, torch.Tensor]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-data', type=Path, required=True)
    parser.add_argument('--teacher-summary', type=Path, required=True)
    parser.add_argument('--gradient-audit', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--row-batch-size', type=int, default=32)
    parser.add_argument('--train-offset', type=int, default=32)
    parser.add_argument('--candidates', type=int, default=16)
    parser.add_argument('--microbatch-size', type=int, default=32)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=192)
    parser.add_argument('--teacher-temperature', type=float, default=0.3)
    parser.add_argument('--contrastive-temperature', type=float, default=0.01)
    parser.add_argument('--contrastive-weight', type=float, default=0.1)
    parser.add_argument('--false-negative-ratio', type=float, default=0.6)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--max-reserved-ratio', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=1701)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1701')
    parser.add_argument(
        '--clearml-task',
        default='m1701a-s1-projected-gradcache-canary',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def verify_gradient_audit(path: Path) -> tuple[dict[str, Any], float]:
    payload = load_json(path)
    if payload.get('schema') != 'm1701a_scale_adapted_gradient_audit_v1':
        raise ValueError('unexpected M1701A gradient-audit schema')
    if not bool(payload.get('gate', {}).get('pass')):
        raise ValueError('M1701A gradient audit did not pass')
    expected = 'authorize_m1701a_projected_four_update_canary'
    if payload.get('decision') != expected:
        raise ValueError('M1701A gradient audit did not authorize training')
    temperature = float(
        payload['score_scale']['selected_student_temperature']
    )
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError('invalid selected student temperature')
    return payload, temperature


def load_training_rows(
    path: Path,
    *,
    offset: int,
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
    rows = (
        parquet.read_table(path, columns=columns)
        .slice(offset, count)
        .to_pylist()
    )
    if len(rows) != count:
        raise ValueError(f'expected {count} training rows, found {len(rows)}')
    for row in rows:
        for key in ('candidate_doc_ids', 'candidate_texts', 'teacher_scores'):
            if len(row[key]) != candidates:
                raise ValueError(f'{key} does not have {candidates} values')
        if not bool(row['teacher_positive_top1']):
            raise ValueError('training data contains an ineligible teacher row')
    return rows


def positive_metrics(scores: torch.Tensor) -> dict[str, float]:
    order = torch.argsort(scores, dim=1, descending=True)
    ranks = torch.argmax((order == 0).to(torch.int64), dim=1) + 1
    return {
        'positive_top1': float((ranks == 1).float().mean()),
        'positive_mrr': float((1.0 / ranks.float()).mean()),
    }


def parameter_gradients(model: Any) -> ParameterGradient:
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def parameter_dot(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
) -> float:
    value = 0.0
    for name in left.keys() & right.keys():
        value += float(
            torch.sum(left[name].double() * right[name].double())
        )
    return value


def parameter_norm(gradient: Mapping[str, torch.Tensor]) -> float:
    squared = sum(
        float(torch.sum(value.double() ** 2))
        for value in gradient.values()
    )
    return math.sqrt(squared)


def parameter_cosine(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
) -> float:
    denominator = parameter_norm(left) * parameter_norm(right)
    return parameter_dot(left, right) / max(denominator, 1.0e-30)


def add_parameter_gradients(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
) -> ParameterGradient:
    names = left.keys() | right.keys()
    return {
        name: (
            left[name] + right[name]
            if name in left and name in right
            else (left[name] if name in left else right[name]).clone()
        )
        for name in names
    }


def project_parameter_gradient(
    candidate: Mapping[str, torch.Tensor],
    reference: Mapping[str, torch.Tensor],
) -> tuple[ParameterGradient, bool]:
    dot = parameter_dot(candidate, reference)
    if dot >= 0.0:
        return {name: value.clone() for name, value in candidate.items()}, False
    denominator = parameter_norm(reference) ** 2
    if denominator <= 0.0:
        raise ValueError('cannot project against a zero parameter gradient')
    coefficient = dot / denominator
    result = {}
    for name, value in candidate.items():
        result[name] = value.clone()
        if name in reference:
            result[name].add_(reference[name], alpha=-coefficient)
    return result, True


def apply_parameter_gradients(
    model: Any,
    gradient: Mapping[str, torch.Tensor],
) -> None:
    for name, parameter in model.named_parameters():
        parameter.grad = (
            gradient[name].to(parameter.device, dtype=parameter.dtype)
            if name in gradient else None
        )


def replay_term_gradient(
    model: Any,
    tokenizer: Any,
    *,
    query_texts: list[str],
    document_texts: list[str],
    query_gradient: torch.Tensor,
    document_gradient: torch.Tensor,
    query_states: list[Any],
    document_states: list[Any],
    device: torch.device,
    query_max_length: int,
    document_max_length: int,
    microbatch_size: int,
) -> ParameterGradient:
    model.zero_grad(set_to_none=True)
    if bool(torch.count_nonzero(query_gradient)):
        replay_representation_gradients(
            model,
            tokenizer,
            query_texts,
            query_gradient,
            query_states,
            device=device,
            max_length=query_max_length,
            microbatch_size=microbatch_size,
        )
    replay_representation_gradients(
        model,
        tokenizer,
        document_texts,
        document_gradient.reshape(len(document_texts), -1),
        document_states,
        device=device,
        max_length=document_max_length,
        microbatch_size=microbatch_size,
    )
    return parameter_gradients(model)


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1701A Projected GradCache Canary',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        f"- student temperature: `{payload['student_temperature']:.6f}`",
        f"- peak reserved ratio: `{payload['memory']['reserved_ratio']:.2%}`",
        '',
        '| Step | KL | CL | FLOPS | Top1 | MRR | Aux proj | Cost proj |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for row in payload['updates']:
        lines.append(
            f"| {row['step']} | {row['listwise_kl']:.6f} | "
            f"{row['contrastive_loss']:.6f} | "
            f"{row['document_flops']:.6f} | "
            f"{row['positive_top1']:.6f} | "
            f"{row['positive_mrr']:.6f} | "
            f"{row['auxiliary_projection']} | "
            f"{row['cost_projection']} |"
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    locked = (
        args.steps == 4
        and args.row_batch_size == 32
        and args.train_offset == 32
        and args.candidates == 16
        and args.microbatch_size == 32
        and args.teacher_temperature == 0.3
        and args.contrastive_temperature == 0.01
        and args.contrastive_weight == 0.1
        and args.false_negative_ratio == 0.6
        and args.learning_rate == 2.0e-5
    )
    if not locked:
        raise ValueError('M1701A canary arguments are locked')

    teacher_summary = verify_teacher_summary(args.teacher_summary)
    gradient_audit, student_temperature = verify_gradient_audit(
        args.gradient_audit
    )
    row_count = args.steps * args.row_batch_size
    rows = load_training_rows(
        args.teacher_data,
        offset=args.train_offset,
        count=row_count,
        candidates=args.candidates,
    )
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    tokenizer, model = load_model(args.model_path, device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    task = maybe_start_clearml(args)
    logger = task.get_logger() if task is not None else None
    # External trackers may consume RNG during initialization. Training starts
    # from one locked state regardless of tracker availability.
    set_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    updates = []
    checkpoints = {}
    all_finite = True
    for step in range(1, args.steps + 1):
        start = (step - 1) * args.row_batch_size
        batch = rows[start:start + args.row_batch_size]
        query_texts = [str(row['query']) for row in batch]
        document_texts = [
            str(text)
            for row in batch
            for text in row['candidate_texts']
        ]
        candidate_ids = [row['candidate_doc_ids'] for row in batch]
        teacher_scores = torch.tensor(
            [row['teacher_scores'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        query_rep, query_states = cached_representations(
            model,
            tokenizer,
            query_texts,
            device=device,
            max_length=args.query_max_length,
            microbatch_size=args.microbatch_size,
        )
        flat_document_rep, document_states = cached_representations(
            model,
            tokenizer,
            document_texts,
            device=device,
            max_length=args.document_max_length,
            microbatch_size=args.microbatch_size,
        )
        document_rep = flat_document_rep.reshape(
            args.row_batch_size,
            args.candidates,
            -1,
        )
        scores = torch.einsum('bd,bld->bl', query_rep, document_rep)
        metrics = positive_metrics(scores)

        listwise_raw, listwise_query, listwise_document = term_gradient(
            query_rep,
            document_rep,
            lambda q, d: listwise_kl(
                q,
                d,
                teacher_scores,
                student_temperature=student_temperature,
                teacher_temperature=args.teacher_temperature,
            ),
            weight=1.0,
        )
        contrastive_raw, contrastive_query, contrastive_document = (
            term_gradient(
                query_rep,
                document_rep,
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
        )
        cost_raw, cost_query, cost_document = term_gradient(
            query_rep,
            document_rep,
            lambda _q, d: flops_loss(d),
            weight=1.0,
        )
        del query_rep, document_rep, flat_document_rep, scores

        listwise_parameters = replay_term_gradient(
            model,
            tokenizer,
            query_texts=query_texts,
            document_texts=document_texts,
            query_gradient=listwise_query,
            document_gradient=listwise_document,
            query_states=query_states,
            document_states=document_states,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
            microbatch_size=args.microbatch_size,
        )
        contrastive_parameters = replay_term_gradient(
            model,
            tokenizer,
            query_texts=query_texts,
            document_texts=document_texts,
            query_gradient=contrastive_query,
            document_gradient=contrastive_document,
            query_states=query_states,
            document_states=document_states,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
            microbatch_size=args.microbatch_size,
        )
        cost_parameters = replay_term_gradient(
            model,
            tokenizer,
            query_texts=query_texts,
            document_texts=document_texts,
            query_gradient=cost_query,
            document_gradient=cost_document,
            query_states=query_states,
            document_states=document_states,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
            microbatch_size=args.microbatch_size,
        )

        projected_auxiliary, auxiliary_applied = (
            project_parameter_gradient(
                contrastive_parameters,
                listwise_parameters,
            )
        )
        retrieval_parameters = add_parameter_gradients(
            listwise_parameters,
            projected_auxiliary,
        )
        projected_parameters, cost_applied = project_parameter_gradient(
            retrieval_parameters,
            cost_parameters,
        )
        listwise_vs_contrastive = parameter_cosine(
            listwise_parameters,
            contrastive_parameters,
        )
        retrieval_vs_cost_before = parameter_cosine(
            retrieval_parameters,
            cost_parameters,
        )
        retrieval_vs_cost_after = parameter_cosine(
            projected_parameters,
            cost_parameters,
        )
        apply_parameter_gradients(model, projected_parameters)
        finite = gradients_finite(model)
        all_finite = all_finite and finite
        gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        checkpoint = args.output_dir / f'checkpoint-step{step}'
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        checkpoints[str(step)] = str(checkpoint.resolve())

        update = {
            'step': step,
            'listwise_kl': listwise_raw,
            'contrastive_loss': contrastive_raw,
            'document_flops': cost_raw,
            **metrics,
            'listwise_parameter_norm': parameter_norm(listwise_parameters),
            'contrastive_parameter_norm': parameter_norm(
                contrastive_parameters
            ),
            'cost_parameter_norm': parameter_norm(cost_parameters),
            'projected_parameter_norm': parameter_norm(projected_parameters),
            'listwise_vs_contrastive_cosine': listwise_vs_contrastive,
            'retrieval_vs_cost_cosine_before': retrieval_vs_cost_before,
            'retrieval_vs_cost_cosine_after': retrieval_vs_cost_after,
            'auxiliary_projection': auxiliary_applied,
            'cost_projection': cost_applied,
            'clipped_parameter_norm': gradient_norm,
            'finite_gradients': finite,
        }
        updates.append(update)
        if logger is not None:
            for name, value in update.items():
                if name != 'step' and isinstance(value, (bool, float, int)):
                    logger.report_scalar(
                        'train',
                        name,
                        value=float(value),
                        iteration=step,
                    )
        print(
            f"[m1701a] step={step} kl={listwise_raw:.6f} "
            f"cl={contrastive_raw:.6f} flops={cost_raw:.6f} "
            f"top1={metrics['positive_top1']:.6f} "
            f"aux_proj={auxiliary_applied} cost_proj={cost_applied}",
            flush=True,
        )
        del (
            listwise_query,
            listwise_document,
            contrastive_query,
            contrastive_document,
            cost_query,
            cost_document,
            listwise_parameters,
            contrastive_parameters,
            cost_parameters,
            projected_auxiliary,
            retrieval_parameters,
            projected_parameters,
        )

    checkpoint = args.output_dir / 'checkpoint-step4'
    if device.type == 'cuda':
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        total_bytes = torch.cuda.get_device_properties(device).total_memory
    else:
        peak_allocated = 0
        peak_reserved = 0
        total_bytes = 1
    reserved_ratio = peak_reserved / max(total_bytes, 1)
    gate = {
        'finite_gradients': all_finite,
        'memory_pass': reserved_ratio < args.max_reserved_ratio,
        'all_cost_constraints_satisfied': all(
            row['retrieval_vs_cost_cosine_after'] >= -1.0e-6
            for row in updates
        ),
    }
    gate['pass'] = all(gate.values())
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_m1701a_disjoint_surface_validation'
            if gate['pass'] else 'stop_m1701a_projected_canary'
        ),
        'config': {
            **vars(args),
            'teacher_data': source_signature(args.teacher_data),
            'teacher_summary': source_signature(args.teacher_summary),
            'gradient_audit': source_signature(args.gradient_audit),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
        },
        'teacher_revision': teacher_summary['config']['teacher_revision'],
        'gradient_audit_decision': gradient_audit['decision'],
        'student_temperature': student_temperature,
        'updates': updates,
        'memory': {
            'peak_allocated_bytes': peak_allocated,
            'peak_reserved_bytes': peak_reserved,
            'total_bytes': total_bytes,
            'reserved_ratio': reserved_ratio,
        },
        'gate': gate,
        'checkpoint': str(checkpoint.resolve()),
        'checkpoints': checkpoints,
        'clearml_task_id': task.id if task is not None else None,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1701a_gradcache_summary', payload)
        task.close()
    print(payload['decision'])


if __name__ == '__main__':
    main()
