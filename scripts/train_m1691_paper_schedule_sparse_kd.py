#!/usr/bin/env python3
"""Run one M1691 paper-schedule sparse KD branch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np
import torch

from audit_m1690_full_candidate_teacher import (
    load_rows,
    source_signature,
    unique_documents,
)
from train_m1690_paired_sparse_kd import (
    BRANCHES,
    EVAL_STEPS,
    batch_scores,
    candidate_kl,
    checkpoint_gate,
    document_flops,
    evaluate,
    flops_weight,
    gate_passes,
    init_clearml,
    load_model,
    load_training_rows,
    set_seed,
)


SCHEMA = 'm1691_paper_schedule_sparse_kd_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--branch', choices=BRANCHES, required=True)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--warmup-steps', type=int, default=6000)
    parser.add_argument('--schedule-total-steps', type=int, default=100000)
    parser.add_argument('--flops-lambda', type=float, default=0.08)
    parser.add_argument('--flops-ramp-steps', type=int, default=40000)
    parser.add_argument('--flops-threshold', type=int, default=150)
    parser.add_argument('--max-seq-length', type=int, default=512)
    parser.add_argument('--validation-batch-size', type=int, default=4)
    parser.add_argument('--score-scale', type=float, default=30.0)
    parser.add_argument('--seed', type=int, default=1690)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1691')
    parser.add_argument('--clearml-task', default='m1691-paper-schedule-kd')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1691] {message}', flush=True)


def linear_learning_rate(
    step: int,
    *,
    base: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    if warmup_steps <= 0 or total_steps <= warmup_steps:
        raise ValueError('invalid absolute LR schedule')
    if step <= warmup_steps:
        return base * step / warmup_steps
    remaining = max(total_steps - step, 0)
    return base * remaining / (total_steps - warmup_steps)


def save_checkpoint(
    path: Path,
    model: Any,
    payload: Mapping[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(
        {
            'schema': SCHEMA,
            **payload,
            'state_dict': {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
        },
        temporary,
    )
    temporary.replace(path)


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        f'# M1691 {payload["branch"]}',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Step | LR | KL | KL gain | Top1 | Pair | Spearman | Pass |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for evaluation in payload['evaluations']:
        metrics = evaluation['metrics']
        gate = evaluation['gate']
        lines.append(
            f"| {evaluation['step']} | {evaluation['learning_rate']:.8g} | "
            f"{metrics['normalized_kl']:.6f} | "
            f"{gate['kl_improvement']:.2%} | "
            f"{metrics['top1_agreement']:.6f} | "
            f"{metrics['pairwise_agreement']:.6f} | "
            f"{metrics['row_spearman']:.6f} | "
            f"{'yes' if evaluation['pass'] else 'no'} |"
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    if args.steps != 2000:
        raise ValueError('M1691 is locked to 2,000 steps')
    if args.batch_size != 20:
        raise ValueError('M1691 is locked to batch 20')
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    task = init_clearml(args)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    training_rows = load_training_rows(args.data, args.branch)
    validation_rows = load_rows(
        args.validation_data,
        offset=0,
        limit=2048,
        candidate_count=100,
    )
    validation_queries = [row.query for row in validation_rows]
    validation_documents, validation_offsets = unique_documents(validation_rows)
    validation_cross = np.asarray(
        [row.cross_scores for row in validation_rows],
        dtype=np.float32,
    )
    tokenizer, model = load_model(args.model_path, device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    generator = random.Random(args.seed)
    order = list(range(len(training_rows)))
    generator.shuffle(order)
    pointer = 0

    baseline, step_zero_scores = evaluate(
        model,
        tokenizer,
        query_texts=validation_queries,
        document_texts=validation_documents,
        candidate_offsets=validation_offsets,
        cross_scores=validation_cross,
        device=device,
        batch_size=args.validation_batch_size,
        max_length=args.max_seq_length,
        score_scale=args.score_scale,
    )
    step_zero_path = args.output_dir / 'step-zero-scores.npz'
    np.savez_compressed(step_zero_path, student_scores=step_zero_scores)
    evaluations = [
        {
            'step': 0,
            'learning_rate': 0.0,
            'metrics': baseline,
            'gate': checkpoint_gate(baseline, baseline, step=0),
            'pass': False,
        }
    ]
    selected = None
    log(
        f'branch={args.branch} train_rows={len(training_rows)} '
        f'validation_rows={len(validation_rows)} batch={args.batch_size}'
    )

    for step in range(1, args.steps + 1):
        if pointer + args.batch_size > len(order):
            generator.shuffle(order)
            pointer = 0
        batch_indices = order[pointer:pointer + args.batch_size]
        pointer += args.batch_size
        batch = [training_rows[index] for index in batch_indices]
        learning_rate = linear_learning_rate(
            step,
            base=args.learning_rate,
            warmup_steps=args.warmup_steps,
            total_steps=args.schedule_total_steps,
        )
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        scores, _queries, documents = batch_scores(
            model,
            tokenizer,
            batch,
            device=device,
            max_length=args.max_seq_length,
        )
        teacher = torch.as_tensor(
            [row['teacher'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        ranking_loss = candidate_kl(scores, teacher)
        flops = document_flops(documents, threshold=args.flops_threshold)
        weight = flops_weight(
            step,
            target=args.flops_lambda,
            ramp_steps=args.flops_ramp_steps,
        )
        loss = ranking_loss + weight * flops
        loss.backward()
        optimizer.step()
        if step % 25 == 0:
            log(
                f'step={step} lr={learning_rate:.8g} '
                f'loss={float(loss.detach()):.6f} '
                f'kl={float(ranking_loss.detach()):.6f} '
                f'flops={float(flops.detach()):.3f} lambda={weight:.8f}'
            )
        if step not in EVAL_STEPS:
            continue
        metrics, _scores = evaluate(
            model,
            tokenizer,
            query_texts=validation_queries,
            document_texts=validation_documents,
            candidate_offsets=validation_offsets,
            cross_scores=validation_cross,
            device=device,
            batch_size=args.validation_batch_size,
            max_length=args.max_seq_length,
            score_scale=args.score_scale,
        )
        gate = checkpoint_gate(metrics, baseline, step=step)
        passed = gate_passes(gate)
        evaluation = {
            'step': step,
            'learning_rate': learning_rate,
            'metrics': metrics,
            'gate': gate,
            'pass': passed,
        }
        evaluations.append(evaluation)
        log(
            f'eval step={step} kl={metrics["normalized_kl"]:.6f} '
            f'gain={gate["kl_improvement"]:.2%} '
            f'top1={metrics["top1_agreement"]:.6f} '
            f'pair={metrics["pairwise_agreement"]:.6f} '
            f'rho={metrics["row_spearman"]:.6f} '
            f'max_cost={max(gate["cost_ratios"].values()):.4f} '
            f'pass={passed}'
        )
        if passed and (
            selected is None
            or metrics['normalized_kl'] < selected['metrics']['normalized_kl']
        ):
            selected = evaluation
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                model,
                {
                    'branch': args.branch,
                    'step': step,
                    'metrics': metrics,
                },
            )

    decision = 'candidate_branch_pass' if selected else 'branch_stop'
    payload = {
        'schema': SCHEMA,
        'branch': args.branch,
        'decision': decision,
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'validation_data': source_signature(args.validation_data),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'eval_steps': list(EVAL_STEPS),
            'gradient_clipping': None,
        },
        'step_zero_scores': {
            **source_signature(step_zero_path),
            'array_sha256': hashlib.sha256(
                step_zero_scores.tobytes(order='C')
            ).hexdigest(),
        },
        'evaluations': evaluations,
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
            for name in (
                'normalized_kl',
                'top1_agreement',
                'pairwise_agreement',
                'row_spearman',
            ):
                logger.report_scalar(
                    'validation',
                    name,
                    float(evaluation['metrics'][name]),
                    evaluation['step'],
                )
        task.close()
    log(f'decision={decision}')


if __name__ == '__main__':
    main()
