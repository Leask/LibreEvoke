#!/usr/bin/env python3
"""Run M1902 fixed-depth selection and disjoint confirmation."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

import train_m1901_paired_sae_splade_canary as base


SCHEMA = 'm1902_sae_splade_depth_confirmation_v1'
MILESTONES = (20, 40, 60, 80, 100)
CONTROL_REVISION = '269e6638b2c4f648996691f6d751495285d8f330'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--control-model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=4096)
    parser.add_argument('--selection-rows', type=int, default=128)
    parser.add_argument('--confirmation-rows', type=int, default=512)
    parser.add_argument('--sae-width', type=int, default=65_536)
    parser.add_argument('--sae-topk', type=int, default=8)
    parser.add_argument('--sae-aux-topk', type=int, default=16)
    parser.add_argument('--sae-dead-token-threshold', type=int, default=10_000_000)
    parser.add_argument('--sae-steps', type=int, default=100)
    parser.add_argument('--ir-steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--sae-learning-rate', type=float, default=5.0e-5)
    parser.add_argument('--ir-learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--warmup-steps', type=int, default=20)
    parser.add_argument('--flops-ramp-steps', type=int, default=6000)
    parser.add_argument('--lambda-query', type=float, default=0.06)
    parser.add_argument('--lambda-document', type=float, default=0.04)
    parser.add_argument('--margin-weight', type=float, default=0.05)
    parser.add_argument('--aux-reconstruction-weight', type=float, default=0.0625)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--query-max-length', type=int, default=32)
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--eval-batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1902)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1900')
    parser.add_argument(
        '--clearml-task',
        default='m1902-sae-splade-depth-confirmation',
    )
    parser.add_argument('--smoke', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1902] {message}', flush=True)


def split_validation(
    rows: Sequence[Mapping[str, Any]],
    *,
    selection_rows: int,
    confirmation_rows: int,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    required = selection_rows + confirmation_rows
    if len(rows) < required:
        raise ValueError(f'need {required} validation rows, found {len(rows)}')
    selection = list(rows[:selection_rows])
    confirmation = list(rows[selection_rows:required])
    return selection, confirmation


def selection_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        float(metrics['pairwise_agreement']),
        float(metrics['positive_top1']),
        float(metrics['teacher_top1_agreement']),
        -float(metrics['kl']),
        -float(metrics['margin_mse']),
    )


def select_evaluation(
    evaluations: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    eligible = [evaluation for evaluation in evaluations if evaluation['gate']['pass']]
    if not eligible:
        return None
    return max(eligible, key=lambda evaluation: selection_key(evaluation['metrics']))


def clone_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def train_depth_branch(
    name: str,
    model: base.StandardSplade | base.SAESplade,
    tokenizer: Any,
    training_rows: Sequence[Mapping[str, Any]],
    selection_rows: Sequence[Mapping[str, Any]],
    confirmation_rows: Sequence[Mapping[str, Any]],
    schedule: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    task: Any | None,
    milestones: Sequence[int] = MILESTONES,
) -> dict[str, Any]:
    selection_baseline = base.evaluate_ir(
        model,
        tokenizer,
        selection_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    confirmation_baseline = base.evaluate_ir(
        model,
        tokenizer,
        confirmation_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.ir_learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: base.learning_rate_scale(
            max(step, 1),
            steps=args.ir_steps,
            warmup=args.warmup_steps,
        ),
    )
    evaluations = []
    best_key: tuple[float, ...] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_step: int | None = None
    model.train()
    for step in range(1, args.ir_steps + 1):
        batch = [training_rows[int(index)] for index in schedule[step - 1]]
        with base.autocast_context(device):
            queries = base.encode_texts(
                model,
                tokenizer,
                [row['query'] for row in batch],
                device=device,
                max_length=args.query_max_length,
            )
            documents = base.encode_texts(
                model,
                tokenizer,
                [
                    text
                    for row in batch
                    for text in (row['pos'], *row['negs'][:8])
                ],
                device=device,
                max_length=args.document_max_length,
            ).reshape(len(batch), 9, -1)
            student = torch.einsum('bv,bcv->bc', queries, documents)
            teacher = torch.tensor(
                [
                    [row['pos_score'], *row['neg_scores'][:8]]
                    for row in batch
                ],
                dtype=torch.float32,
                device=device,
            )
            kl, margin = base.distillation_losses(student, teacher)
            loss = (
                kl
                + args.margin_weight * margin
                + base.flops_weight(
                    step,
                    target=args.lambda_query,
                    ramp_steps=args.flops_ramp_steps,
                ) * base.flops_loss(queries)
                + base.flops_weight(
                    step,
                    target=args.lambda_document,
                    ramp_steps=args.flops_ramp_steps,
                ) * base.flops_loss(
                    documents.reshape(-1, documents.shape[-1])
                )
            )
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite {name} loss at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if task is not None:
            logger = task.get_logger()
            logger.report_scalar(name, 'loss', float(loss.detach()), step)
            logger.report_scalar(name, 'kl', float(kl.detach()), step)
        if step not in milestones:
            continue
        metrics = base.evaluate_ir(
            model,
            tokenizer,
            selection_rows,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
            batch_size=args.eval_batch_size,
        )
        gate = base.branch_gate(selection_baseline, metrics)
        evaluation = {'step': step, 'metrics': metrics, 'gate': gate}
        evaluations.append(evaluation)
        if gate['pass']:
            key = selection_key(metrics)
            if best_key is None or key > best_key:
                best_key = key
                best_state = clone_state(model)
                best_step = step
        log(
            f"branch={name} step={step} pass={gate['pass']} "
            f"pair={metrics['pairwise_agreement']:.6f} "
            f"top1={metrics['positive_top1']:.6f} "
            f"kl={metrics['kl']:.6f} "
            f"d_nnz={metrics['document_cost']['mean_nonzero']:.1f}"
        )
        model.train()
    selected = select_evaluation(evaluations)
    if selected is None or best_state is None or best_step is None:
        return {
            'selection_baseline': selection_baseline,
            'selection_evaluations': evaluations,
            'selected_step': None,
            'confirmation_baseline': confirmation_baseline,
            'confirmation': None,
            'confirmation_gate': None,
        }
    if int(selected['step']) != best_step:
        raise RuntimeError('selection state and pure selection rule diverged')
    model.load_state_dict(best_state, strict=True)
    confirmation = base.evaluate_ir(
        model,
        tokenizer,
        confirmation_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    confirmation_gate = base.branch_gate(
        confirmation_baseline,
        confirmation,
    )
    base.save_checkpoint(
        args.output_dir / f'{name}_selected_step{best_step}.pt',
        model,
        stage=f'ir_selected_step{best_step}',
    )
    return {
        'selection_baseline': selection_baseline,
        'selection_evaluations': evaluations,
        'selected_step': best_step,
        'confirmation_baseline': confirmation_baseline,
        'confirmation': confirmation,
        'confirmation_gate': confirmation_gate,
    }


def ratio_metrics(
    candidate: Mapping[str, Any],
    control: Mapping[str, Any],
) -> dict[str, float]:
    return {
        f'{side}_{metric}': (
            float(candidate[side][metric])
            / max(float(control[side][metric]), 1.0e-12)
        )
        for side in ('query_cost', 'document_cost')
        for metric in ('mean_nonzero', 'flops', 'max_df')
    }


def final_gate(
    branches: Mapping[str, Any],
    control: Mapping[str, Any],
) -> dict[str, Any]:
    if any(branches[name]['confirmation'] is None for name in base.BRANCHES):
        return {
            'checks': {'both_branches_selected': False},
            'control_cost_ratios': None,
            'authorize_native_fiqa': False,
        }
    paired_branches = {
        name: {
            'evaluations': [{'metrics': branches[name]['confirmation']}],
            'gate': branches[name]['confirmation_gate'],
        }
        for name in base.BRANCHES
    }
    paired = base.paired_gate(paired_branches)
    sae = branches['sae_splade']['confirmation']
    ratios = ratio_metrics(sae, control)
    control_checks = {
        'sae_positive_top1_safe_vs_control': (
            sae['positive_top1'] >= control['positive_top1'] - 0.005
        ),
        'sae_pairwise_safe_vs_control': (
            sae['pairwise_agreement']
            >= control['pairwise_agreement'] - 0.005
        ),
        'sae_teacher_fit_safe_vs_control': (
            sae['kl'] <= control['kl']
            or sae['margin_mse'] <= control['margin_mse']
        ),
        'sae_document_cost_safe_vs_control': all(
            ratios[f'document_cost_{metric}'] <= 1.15
            for metric in ('mean_nonzero', 'flops', 'max_df')
        ),
    }
    checks = {
        'both_branches_selected': True,
        'paired_confirmation_pass': paired['authorize_native_fiqa'],
        **control_checks,
    }
    return {
        'checks': checks,
        'paired_gate': paired,
        'control_cost_ratios': ratios,
        'authorize_native_fiqa': all(checks.values()),
    }


def render(payload: Mapping[str, Any]) -> str:
    decision = 'PASS' if payload['gate']['authorize_native_fiqa'] else 'STOP'
    lines = [
        '# M1902 SAE-SPLADE Depth And Confirmation',
        '',
        f'Decision: **{decision}**',
        '',
        '## Selection Depth Curve',
        '',
    ]
    for name in base.BRANCHES:
        branch = payload['branches'][name]
        lines.extend([
            f'### {name}',
            '',
            '| Step | Pass | KL | Margin | Pos top1 | Pairwise | D nnz | D maxDF |',
            '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for evaluation in branch['selection_evaluations']:
            metrics = evaluation['metrics']
            lines.append(
                f"| {evaluation['step']} | {evaluation['gate']['pass']} | "
                f"{metrics['kl']:.6f} | {metrics['margin_mse']:.6f} | "
                f"{metrics['positive_top1']:.6f} | "
                f"{metrics['pairwise_agreement']:.6f} | "
                f"{metrics['document_cost']['mean_nonzero']:.1f} | "
                f"{metrics['document_cost']['max_df']:.6f} |"
            )
        lines.extend(['', f"Selected: `{branch['selected_step']}`", ''])
    lines.extend([
        '## Disjoint Confirmation',
        '',
        '| Branch | KL | Margin | Pos top1 | Pairwise | D nnz | D maxDF |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name in (*base.BRANCHES, 'opensearch_control'):
        metrics = (
            payload['control']
            if name == 'opensearch_control'
            else payload['branches'][name]['confirmation']
        )
        if metrics is None:
            lines.append(f'| {name} | n/a | n/a | n/a | n/a | n/a | n/a |')
            continue
        lines.append(
            f"| {name} | {metrics['kl']:.6f} | "
            f"{metrics['margin_mse']:.6f} | "
            f"{metrics['positive_top1']:.6f} | "
            f"{metrics['pairwise_agreement']:.6f} | "
            f"{metrics['document_cost']['mean_nonzero']:.1f} | "
            f"{metrics['document_cost']['max_df']:.6f} |"
        )
    lines.extend(['', '## Final Gate', ''])
    for name, passed in payload['gate']['checks'].items():
        lines.append(f"- `{name}`: `{'pass' if passed else 'fail'}`")
    lines.append('')
    return '\n'.join(lines)


def validate_locked_config(args: argparse.Namespace) -> None:
    if args.smoke:
        return
    expected = {
        'train_rows': 4096,
        'selection_rows': 128,
        'confirmation_rows': 512,
        'sae_width': 65_536,
        'sae_topk': 8,
        'sae_aux_topk': 16,
        'sae_steps': 100,
        'ir_steps': 100,
        'batch_size': 4,
        'warmup_steps': 20,
        'flops_ramp_steps': 6000,
        'query_max_length': 32,
        'document_max_length': 256,
    }
    mismatches = {
        name: (getattr(args, name), expected_value)
        for name, expected_value in expected.items()
        if getattr(args, name) != expected_value
    }
    if mismatches:
        raise ValueError(f'M1902 locked config mismatch: {mismatches}')


def main() -> None:
    args = parse_args()
    validate_locked_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = base.resolve_device(args.device)
    task = base.init_clearml(args)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    training_rows = base.load_rows(args.train_data, args.train_rows)
    all_validation = base.load_rows(
        args.validation_data,
        args.selection_rows + args.confirmation_rows,
    )
    selection_rows, confirmation_rows = split_validation(
        all_validation,
        selection_rows=args.selection_rows,
        confirmation_rows=args.confirmation_rows,
    )
    ir_schedule = base.paired_schedule(
        rows=len(training_rows),
        steps=args.ir_steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    training_documents = base.document_pool(training_rows)
    sae_schedule = base.paired_schedule(
        rows=len(training_documents),
        steps=args.sae_steps,
        batch_size=args.batch_size,
        seed=args.seed + 1,
    )
    branches: dict[str, Any] = {}

    torch.manual_seed(args.seed)
    standard = base.build_standard_model(args.model_path, device)
    branches['standard_splade'] = train_depth_branch(
        'standard_splade',
        standard,
        tokenizer,
        training_rows,
        selection_rows,
        confirmation_rows,
        ir_schedule,
        args=args,
        device=device,
        task=task,
    )
    del standard
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    torch.manual_seed(args.seed)
    sae_model = base.build_sae_model(args.model_path, device, args)
    sae_stage = base.train_sae_stage(
        sae_model,
        tokenizer,
        training_documents,
        base.document_pool(selection_rows[:16]),
        sae_schedule,
        args=args,
        device=device,
        task=task,
    )
    branches['sae_splade'] = train_depth_branch(
        'sae_splade',
        sae_model,
        tokenizer,
        training_rows,
        selection_rows,
        confirmation_rows,
        ir_schedule,
        args=args,
        device=device,
        task=task,
    )
    branches['sae_splade']['sae_stage'] = sae_stage
    del sae_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    control_tokenizer = AutoTokenizer.from_pretrained(
        args.control_model_path,
        local_files_only=True,
    )
    control_model = base.build_standard_model(args.control_model_path, device)
    control = base.evaluate_ir(
        control_model,
        control_tokenizer,
        confirmation_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    del control_model

    payload: dict[str, Any] = {
        'schema': SCHEMA,
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'milestones': list(MILESTONES),
            'selection_rule': (
                'pairwise_positive_top1_teacher_top1_negative_kl_margin'
            ),
            'control_revision': CONTROL_REVISION,
        },
        'branches': branches,
        'control': control,
    }
    payload['gate'] = final_gate(branches, control)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1902_summary', payload)
        task.close()
    log(
        'decision='
        f"{'authorize_native_fiqa' if payload['gate']['authorize_native_fiqa'] else 'stop'}"
    )


if __name__ == '__main__':
    main()
