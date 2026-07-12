#!/usr/bin/env python3
"""Train one branch of the paired M1670 score-spectrum canary."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit_m1650_teacher_observability import CandidateRow, source_signature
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
    set_seed,
)
from train_m1651_constrained_sparse_foundation import (
    CONSTRAINT_KEYS,
    activation_costs,
    constraint_penalty,
    cost_ratios,
    update_duals,
)


SCHEMA = 'm1670_score_spectrum_branch_v1'
SOURCES = ('legacy_first3', 'cross_stratified3')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--teacher-surface', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source', choices=SOURCES, required=True)
    parser.add_argument('--train-rows', type=int, default=1536)
    parser.add_argument('--validation-rows', type=int, default=512)
    parser.add_argument('--negatives', type=int, default=8)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2.0e-6)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--dual-step', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=1670)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--clearml-project', default='II42/M1670')
    parser.add_argument('--clearml-task', required=True)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1670-s1] {message}', flush=True)


def select_rows(
    rows: Sequence[CandidateRow],
    indices: np.ndarray,
) -> list[CandidateRow]:
    if indices.shape != (len(rows), 4):
        raise ValueError('selection matrix must contain four candidates per row')
    output = []
    for row, offsets in zip(rows, indices, strict=True):
        selected_offsets = [int(value) for value in offsets]
        if selected_offsets[0] != 0 or len(set(selected_offsets)) != 4:
            raise ValueError('selection must contain one positive and three unique negatives')
        output.append(
            CandidateRow(
                source_index=row.source_index,
                query=row.query,
                documents=tuple(row.documents[index] for index in selected_offsets),
                cross_scores=tuple(
                    row.cross_scores[index] for index in selected_offsets
                ),
            )
        )
    return output


def select_scores(scores: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if scores.shape[0] != indices.shape[0]:
        raise ValueError('score and selection row counts differ')
    return np.take_along_axis(scores, indices, axis=1)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    *,
    source: str,
    step: int,
    metrics: Mapping[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(
        {
            'schema': SCHEMA,
            'source': source,
            'step': step,
            'metrics': dict(metrics),
            'state_dict': {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
        },
        temporary,
    )
    temporary.replace(path)


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1670 S1 Score-Spectrum Branch',
        '',
        f"Source: `{payload['config']['source']}`",
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Step | Full9 KL | KL gain | Pair | Anchor rho | Q nnz | D nnz | Cost | Pass |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for row in payload['evaluations']:
        metrics = row['metrics']
        result_gate = row['gate']
        lines.append(
            f"| {row['step']} | {metrics['ensemble_kl']:.6f} | "
            f"{result_gate['kl_improvement']:.2%} | "
            f"{metrics['pair_accuracy']:.6f} | "
            f"{metrics['anchor_spearman']:.6f} | "
            f"{metrics['cost']['query_mean_nonzero']:.1f} | "
            f"{metrics['cost']['document_mean_nonzero']:.1f} | "
            f"{'yes' if result_gate['cost_pass'] else 'no'} | "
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
        raise ValueError('M1670 S1 steps and dual step are locked')
    if args.negatives != 8:
        raise ValueError('M1670 S1 full validation requires eight negatives')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    task = init_clearml(args)
    device = resolve_device(args.device)
    teacher = np.load(args.teacher_surface, allow_pickle=False)
    expected = args.train_rows + args.validation_rows
    source_indices = teacher['source_indices']
    if len(source_indices) != expected:
        raise RuntimeError('teacher row count mismatch')
    full_rows = load_rows_by_source(
        args.data,
        source_indices.tolist(),
        negatives=args.negatives,
    )
    tri_teacher = teacher['dense_sparse_cross_scores'].astype(
        np.float32,
        copy=False,
    )
    anchor = teacher['sparse_scores'].astype(np.float32, copy=False)
    selection = teacher[f'{args.source}_indices'].astype(
        np.int64,
        copy=False,
    )
    train_full_rows = full_rows[:args.train_rows]
    train_indices = selection[:args.train_rows]
    train_rows = select_rows(train_full_rows, train_indices)
    train_teacher = select_scores(
        tri_teacher[:args.train_rows],
        train_indices,
    )
    validation_rows = full_rows[args.train_rows:]
    validation_teacher = tri_teacher[args.train_rows:]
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
    selected_evaluation: dict[str, Any] | None = None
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
            key: float(value.detach().cpu())
            for key, value in ratios.items()
        }
        duals = update_duals(
            duals,
            detached_ratios,
            step_size=args.dual_step,
        )
        if step % 25 == 0:
            log(
                f'source={args.source} step={step} '
                f'kl={float(kl.detach().cpu()):.6f} '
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
        result_gate = checkpoint_gate(metrics, baseline, step=step)
        passed = gate_passes(result_gate)
        evaluation = {
            'step': step,
            'metrics': metrics,
            'gate': result_gate,
            'pass': passed,
            'duals': dict(duals),
        }
        evaluations.append(evaluation)
        log(
            f"eval source={args.source} step={step} "
            f"kl={metrics['ensemble_kl']:.6f} "
            f"gain={result_gate['kl_improvement']:.2%} "
            f"pair={metrics['pair_accuracy']:.6f} "
            f"rho={metrics['anchor_spearman']:.6f} pass={passed}"
        )
        if passed and (
            selected_evaluation is None
            or metrics['ensemble_kl']
            < selected_evaluation['metrics']['ensemble_kl']
        ):
            selected_evaluation = evaluation
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                student,
                source=args.source,
                step=step,
                metrics=metrics,
            )

    decision = (
        'branch_pass_pending_pair_comparison'
        if selected_evaluation is not None
        else 'branch_no_conjunctive_checkpoint'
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
            'validation_surface': 'full9',
        },
        'evaluations': evaluations,
        'final_duals': duals,
        'selection': (
            {
                'selected_step': selected_evaluation['step'],
                'selected_metrics': selected_evaluation['metrics'],
            }
            if selected_evaluation is not None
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
            logger.report_scalar(
                'validation_full9',
                'ensemble_kl',
                evaluation['metrics']['ensemble_kl'],
                evaluation['step'],
            )
            logger.report_scalar(
                'validation_full9',
                'pair_accuracy',
                evaluation['metrics']['pair_accuracy'],
                evaluation['step'],
            )
        task.close()
    log(f'source={args.source} decision={decision}')


if __name__ == '__main__':
    main()
