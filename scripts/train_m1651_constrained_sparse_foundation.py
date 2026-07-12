#!/usr/bin/env python3
"""Train M1651 with root-relative sparse cost constraints."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit_m1650_teacher_observability import source_signature
from research_sae_m1540_latent_terms_reproduction import (
    init_clearml,
    resolve_device,
)
from train_m1650_sparse_foundation import (
    EVAL_STEPS,
    batch_scores,
    candidate_kl,
    checkpoint_gate,
    evaluate,
    gate_passes,
    load_model,
    load_rows_by_source,
    save_checkpoint,
    set_seed,
)


SCHEMA = 'm1651_root_relative_cost_constraint_v1'
CONSTRAINT_KEYS = (
    'query_mass',
    'query_flops',
    'document_mass',
    'document_flops',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--teacher-surface', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=4096)
    parser.add_argument('--validation-rows', type=int, default=512)
    parser.add_argument('--negatives', type=int, default=3)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2.0e-6)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--dual-step', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=1650)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--clearml-project', default='II42/M1651')
    parser.add_argument(
        '--clearml-task',
        default='m1651-root-relative-cost-canary',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1651] {message}', flush=True)


def activation_costs(
    queries: torch.Tensor,
    documents: torch.Tensor,
) -> dict[str, torch.Tensor]:
    document_rows = documents.reshape(-1, documents.shape[-1])
    query_mean = queries.mean(dim=0)
    document_mean = document_rows.mean(dim=0)
    return {
        'query_mass': queries.sum(dim=1).mean(),
        'query_flops': torch.square(query_mean).sum(),
        'document_mass': document_rows.sum(dim=1).mean(),
        'document_flops': torch.square(document_mean).sum(),
    }


def cost_ratios(
    student: Mapping[str, torch.Tensor],
    root: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        key: student[key] / root[key].detach().clamp_min(1.0e-8)
        for key in CONSTRAINT_KEYS
    }


def constraint_penalty(
    ratios: Mapping[str, torch.Tensor],
    duals: Mapping[str, float],
) -> torch.Tensor:
    return sum(
        float(duals[key]) * torch.relu(ratios[key] - 1.0)
        for key in CONSTRAINT_KEYS
    )


def update_duals(
    duals: Mapping[str, float],
    ratios: Mapping[str, float],
    *,
    step_size: float,
) -> dict[str, float]:
    return {
        key: max(0.0, float(duals[key]) + step_size * (ratios[key] - 1.0))
        for key in CONSTRAINT_KEYS
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1651 Root-Relative Cost Canary',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Step | Ensemble KL | KL gain | Pair acc. | Anchor rho | Q nnz | D nnz | Cost pass | Pass |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for row in payload['evaluations']:
        metrics = row['metrics']
        gate = row['gate']
        lines.append(
            f"| {row['step']} | {metrics['ensemble_kl']:.6f} | "
            f"{gate['kl_improvement']:.2%} | "
            f"{metrics['pair_accuracy']:.6f} | "
            f"{metrics['anchor_spearman']:.6f} | "
            f"{metrics['cost']['query_mean_nonzero']:.1f} | "
            f"{metrics['cost']['document_mean_nonzero']:.1f} | "
            f"{'yes' if gate['cost_pass'] else 'no'} | "
            f"{'yes' if row['pass'] else 'no'} |"
        )
    lines.extend(
        [
            '',
            '## Final Duals',
            '',
            '```json',
            json.dumps(payload['final_duals'], indent=2, sort_keys=True),
            '```',
            '',
            '## Selection',
            '',
            '```json',
            json.dumps(payload['selection'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.steps != 500 or args.dual_step != 0.1:
        raise ValueError('M1651 steps and dual step are locked')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    task = init_clearml(args)
    device = resolve_device(args.device)
    teacher = np.load(args.teacher_surface, allow_pickle=False)
    source_indices = teacher['source_indices']
    expected = args.train_rows + args.validation_rows
    if len(source_indices) != expected:
        raise RuntimeError('teacher row count mismatch')
    rows = load_rows_by_source(
        args.data,
        source_indices.tolist(),
        negatives=args.negatives,
    )
    ensemble = teacher['ensemble_scores'].astype(np.float32, copy=False)
    anchor = teacher['sparse_scores'].astype(np.float32, copy=False)
    train_rows = rows[:args.train_rows]
    validation_rows = rows[args.train_rows:]
    train_teacher = ensemble[:args.train_rows]
    validation_teacher = ensemble[args.train_rows:]
    validation_anchor = anchor[args.train_rows:]

    tokenizer, root_model = load_model(args.model_path, device)
    root_model.eval()
    for parameter in root_model.parameters():
        parameter.requires_grad_(False)
    _student_tokenizer, student = load_model(args.model_path, device)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    baseline = evaluate(
        student,
        tokenizer,
        validation_rows,
        validation_teacher,
        validation_anchor,
        args=args,
        device=device,
    )
    evaluations = [
        {
            'step': 0,
            'metrics': baseline,
            'gate': checkpoint_gate(baseline, baseline, step=0),
            'pass': False,
            'duals': {key: 0.0 for key in CONSTRAINT_KEYS},
        }
    ]
    duals = {key: 0.0 for key in CONSTRAINT_KEYS}
    selected: dict[str, Any] | None = None
    order = list(range(len(train_rows)))
    cursor = len(order)
    generator = random.Random(args.seed)
    for step in range(1, args.steps + 1):
        if cursor + args.batch_size > len(order):
            generator.shuffle(order)
            cursor = 0
        offsets = order[cursor:cursor + args.batch_size]
        cursor += args.batch_size
        batch = [train_rows[offset] for offset in offsets]
        with torch.no_grad():
            _root_scores, root_queries, root_documents = batch_scores(
                root_model,
                tokenizer,
                batch,
                device=device,
                query_max_length=args.query_max_length,
                document_max_length=args.document_max_length,
            )
        scores, student_queries, student_documents = batch_scores(
            student,
            tokenizer,
            batch,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
        )
        target = torch.as_tensor(
            train_teacher[offsets],
            dtype=torch.float32,
            device=device,
        )
        kl = candidate_kl(scores, target)
        ratios = cost_ratios(
            activation_costs(student_queries, student_documents),
            activation_costs(root_queries, root_documents),
        )
        penalty = constraint_penalty(ratios, duals)
        loss = kl + penalty
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
        optimizer.step()
        detached_ratios = {
            key: float(value.detach().cpu()) for key, value in ratios.items()
        }
        duals = update_duals(
            duals,
            detached_ratios,
            step_size=args.dual_step,
        )
        if step % 25 == 0:
            log(
                f'step={step} kl={float(kl.detach().cpu()):.6f} '
                f'penalty={float(penalty.detach().cpu()):.6f} '
                f"d_mass={detached_ratios['document_mass']:.4f} "
                f"d_flops={detached_ratios['document_flops']:.4f}"
            )
        if step not in EVAL_STEPS:
            continue
        metrics = evaluate(
            student,
            tokenizer,
            validation_rows,
            validation_teacher,
            validation_anchor,
            args=args,
            device=device,
        )
        gate = checkpoint_gate(metrics, baseline, step=step)
        passed = gate_passes(gate)
        evaluation = {
            'step': step,
            'metrics': metrics,
            'gate': gate,
            'pass': passed,
            'duals': dict(duals),
        }
        evaluations.append(evaluation)
        log(
            f"eval step={step} kl={metrics['ensemble_kl']:.6f} "
            f"gain={gate['kl_improvement']:.2%} "
            f"pair={metrics['pair_accuracy']:.6f} "
            f"rho={metrics['anchor_spearman']:.6f} pass={passed}"
        )
        if passed and (
            selected is None
            or metrics['ensemble_kl'] < selected['metrics']['ensemble_kl']
        ):
            selected = evaluation
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                student,
                step=step,
                metrics=metrics,
            )

    decision = (
        'authorize_m1651_shared3'
        if selected is not None
        else 'stop_dense_sparse_continuation'
    )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'teacher_surface': source_signature(args.teacher_surface),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'eval_steps': list(EVAL_STEPS),
        },
        'evaluations': evaluations,
        'final_duals': duals,
        'selection': (
            {
                'selected_step': selected['step'],
                'selected_metrics': selected['metrics'],
            }
            if selected is not None
            else {'selected_step': None}
        ),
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
        logger = task.get_logger()
        for evaluation in evaluations:
            step = evaluation['step']
            metrics = evaluation['metrics']
            logger.report_scalar(
                'validation',
                'ensemble_kl',
                metrics['ensemble_kl'],
                step,
            )
            logger.report_scalar(
                'validation',
                'pair_accuracy',
                metrics['pair_accuracy'],
                step,
            )
        task.close()
    log(f'decision={decision}')


if __name__ == '__main__':
    main()
