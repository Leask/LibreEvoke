#!/usr/bin/env python3
"""Run the fixed 50-update M1700 exact-GradCache broad curriculum."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from audit_m1700_positive_pair_memory import gradients_finite
from train_m1690_paired_sparse_kd import (
    load_model,
    set_seed,
    source_signature,
)
from train_m1700_gradcache_canary import (
    cached_representations,
    load_rows,
    maybe_start_clearml,
    positive_infonce,
    replay_representation_gradients,
)


SCHEMA = 'm1700_gradcache_broad_v1'
CHECKPOINT_STEPS = (10, 25, 50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--effective-batch-size', type=int, default=2048)
    parser.add_argument('--microbatch-size', type=int, default=32)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=192)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--warmup-steps', type=int, default=3)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--document-flops-lambda', type=float, default=0.05)
    parser.add_argument('--flops-ramp-steps', type=int, default=200)
    parser.add_argument('--max-reserved-ratio', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=1700)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1700')
    parser.add_argument(
        '--clearml-task',
        default='m1700-s1-fixed-50-update-broad',
    )
    return parser.parse_args()


def flops_loss(representations: torch.Tensor) -> torch.Tensor:
    if representations.ndim != 2:
        raise ValueError('FLOPS input must be a matrix')
    return torch.square(representations.abs().mean(dim=0)).sum()


def flops_weight(step: int, *, target: float, ramp_steps: int) -> float:
    return target * (min(step, ramp_steps) / ramp_steps) ** 2


def learning_rate_scale(step: int, *, steps: int, warmup_steps: int) -> float:
    if step <= 0 or step > steps:
        raise ValueError('step outside schedule')
    if step <= warmup_steps:
        return step / max(warmup_steps, 1)
    return (steps - step + 1) / max(steps - warmup_steps + 1, 1)


def representation_gradients(
    queries: torch.Tensor,
    documents: torch.Tensor,
    *,
    document_flops_weight: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    query_leaf = queries.detach().requires_grad_(True)
    document_leaf = documents.detach().requires_grad_(True)
    ranking, scores = positive_infonce(query_leaf, document_leaf)
    regularizer = flops_loss(document_leaf)
    total = ranking + document_flops_weight * regularizer
    query_gradient, document_gradient = torch.autograd.grad(
        total,
        (query_leaf, document_leaf),
    )
    return (
        total.detach(),
        ranking.detach(),
        regularizer.detach(),
        scores.detach(),
        query_gradient.detach(),
        document_gradient.detach(),
    )


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1700 Fixed 50-Update Broad Curriculum',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        f"- effective batch: `{payload['config']['effective_batch_size']}`",
        f"- updates: `{payload['config']['steps']}`",
        f"- document FLOPS target: "
        f"`{payload['config']['document_flops_lambda']}`",
        f"- FLOPS ramp: `{payload['config']['flops_ramp_steps']}`",
        f"- peak reserved ratio: `{payload['memory']['reserved_ratio']:.2%}`",
        '',
        '| Update | Total | InfoNCE | FLOPS | Lambda | Top1 | Grad | LR |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for metric in payload['updates']:
        lines.append(
            f"| {metric['step']} | {metric['total_loss']:.6f} | "
            f"{metric['infonce']:.6f} | {metric['document_flops']:.6f} | "
            f"{metric['document_flops_weight']:.8f} | "
            f"{metric['positive_top1']:.6f} | "
            f"{metric['gradient_norm']:.6f} | "
            f"{metric['learning_rate']:.8f} |"
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if (
        args.steps != 50
        or args.effective_batch_size != 2048
        or args.microbatch_size != 32
        or args.document_flops_lambda != 0.05
        or args.flops_ramp_steps != 200
    ):
        raise ValueError('M1700 S1 is locked to the author-derived schedule')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    rows = load_rows(args.data, args.steps * args.effective_batch_size)
    tokenizer, model = load_model(args.model_path, device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    task = maybe_start_clearml(args)
    logger = task.get_logger() if task is not None else None
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    updates = []
    all_finite = True
    checkpoints = {}
    for step in range(1, args.steps + 1):
        start = (step - 1) * args.effective_batch_size
        batch = rows[start:start + args.effective_batch_size]
        queries = [row['query'] for row in batch]
        documents = [row['positive_text'] for row in batch]
        lr = args.learning_rate * learning_rate_scale(
            step,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
        )
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        query_rep, query_states = cached_representations(
            model,
            tokenizer,
            queries,
            device=device,
            max_length=args.query_max_length,
            microbatch_size=args.microbatch_size,
        )
        document_rep, document_states = cached_representations(
            model,
            tokenizer,
            documents,
            device=device,
            max_length=args.document_max_length,
            microbatch_size=args.microbatch_size,
        )
        regularizer_weight = flops_weight(
            step,
            target=args.document_flops_lambda,
            ramp_steps=args.flops_ramp_steps,
        )
        (
            total,
            ranking,
            regularizer,
            scores,
            query_gradient,
            document_gradient,
        ) = representation_gradients(
            query_rep,
            document_rep,
            document_flops_weight=regularizer_weight,
        )
        labels = torch.arange(args.effective_batch_size, device=device)
        positive_top1 = float(
            (scores.argmax(dim=1) == labels).float().mean()
        )
        del query_rep, document_rep, scores
        replay_representation_gradients(
            model,
            tokenizer,
            queries,
            query_gradient,
            query_states,
            device=device,
            max_length=args.query_max_length,
            microbatch_size=args.microbatch_size,
        )
        replay_representation_gradients(
            model,
            tokenizer,
            documents,
            document_gradient,
            document_states,
            device=device,
            max_length=args.document_max_length,
            microbatch_size=args.microbatch_size,
        )
        finite = gradients_finite(model)
        all_finite = all_finite and finite and bool(torch.isfinite(total))
        gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )
        )
        optimizer.step()
        metric = {
            'step': step,
            'total_loss': float(total),
            'infonce': float(ranking),
            'document_flops': float(regularizer),
            'document_flops_weight': regularizer_weight,
            'positive_top1': positive_top1,
            'gradient_norm': gradient_norm,
            'learning_rate': lr,
            'finite_gradients': finite,
        }
        updates.append(metric)
        if logger is not None:
            for name in (
                'total_loss',
                'infonce',
                'document_flops',
                'positive_top1',
                'gradient_norm',
                'learning_rate',
            ):
                logger.report_scalar(
                    'train',
                    name,
                    value=metric[name],
                    iteration=step,
                )
        print(
            f"[m1700-broad] step={step} total={metric['total_loss']:.6f} "
            f"nce={metric['infonce']:.6f} "
            f"flops={metric['document_flops']:.6f} "
            f"top1={positive_top1:.6f} grad={gradient_norm:.6f}",
            flush=True,
        )
        if step in CHECKPOINT_STEPS:
            checkpoint = args.output_dir / f'checkpoint-step{step}'
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            checkpoints[str(step)] = str(checkpoint.resolve())
        del query_gradient, document_gradient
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
        'pass': all_finite and reserved_ratio < args.max_reserved_ratio,
    }
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_fixed_checkpoint_validation'
            if gate['pass'] else 'stop_broad_curriculum'
        ),
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
            'checkpoint_steps': CHECKPOINT_STEPS,
        },
        'updates': updates,
        'memory': {
            'peak_allocated_bytes': peak_allocated,
            'peak_reserved_bytes': peak_reserved,
            'total_bytes': total_bytes,
            'reserved_ratio': reserved_ratio,
        },
        'gate': gate,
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
        task.upload_artifact('m1700_broad_summary', payload)
        task.close()
    print(payload['decision'])


if __name__ == '__main__':
    main()
