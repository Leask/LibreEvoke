#!/usr/bin/env python3
"""Run the locked M1903 medium-depth SAE-SPLADE experiment."""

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
import train_m1902_sae_splade_depth_confirmation as depth


SCHEMA = 'm1903_sae_splade_medium_depth_v1'
SAE_MILESTONES = (100, 500, 1000, 2000, 4000)
IR_MILESTONES = (100, 250, 500, 1000, 1500, 2000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--control-model-path', type=Path, required=True)
    parser.add_argument('--m1902-summary', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=10_000)
    parser.add_argument('--selection-rows', type=int, default=128)
    parser.add_argument('--confirmation-rows', type=int, default=512)
    parser.add_argument('--sae-width', type=int, default=65_536)
    parser.add_argument('--sae-topk', type=int, default=8)
    parser.add_argument('--sae-aux-topk', type=int, default=16)
    parser.add_argument('--sae-dead-token-threshold', type=int, default=10_000_000)
    parser.add_argument('--sae-steps', type=int, default=4000)
    parser.add_argument('--ir-steps', type=int, default=2000)
    parser.add_argument('--sae-batch-size', type=int, default=32)
    parser.add_argument('--ir-batch-size', type=int, default=8)
    parser.add_argument('--sae-learning-rate', type=float, default=5.0e-5)
    parser.add_argument('--ir-learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--sae-warmup-steps', type=int, default=100)
    parser.add_argument('--ir-warmup-steps', type=int, default=40)
    parser.add_argument('--flops-ramp-steps', type=int, default=6000)
    parser.add_argument('--lambda-query', type=float, default=0.06)
    parser.add_argument('--lambda-document', type=float, default=0.04)
    parser.add_argument('--margin-weight', type=float, default=0.05)
    parser.add_argument('--aux-reconstruction-weight', type=float, default=0.0625)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--query-max-length', type=int, default=32)
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--eval-batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1903)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1900')
    parser.add_argument(
        '--clearml-task',
        default='m1903-sae-splade-medium-depth',
    )
    parser.add_argument('--smoke', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1903] {message}', flush=True)


def clone_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def reconstruction_key(evaluation: Mapping[str, Any]) -> tuple[float, float]:
    metrics = evaluation['reconstruction']
    return (
        -float(metrics['reconstruction_mse']),
        -float(evaluation['raw_ir']['document_cost']['max_df']),
    )


def train_sae_medium(
    model: base.SAESplade,
    tokenizer: Any,
    training_documents: Sequence[str],
    selection_documents: Sequence[str],
    selection_rows: Sequence[Mapping[str, Any]],
    schedule: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    task: Any | None,
) -> dict[str, Any]:
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(False)
    baseline_reconstruction = base.evaluate_reconstruction(
        model,
        tokenizer,
        selection_documents,
        device=device,
        max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    baseline_raw_ir = base.evaluate_ir(
        model,
        tokenizer,
        selection_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    optimizer = torch.optim.AdamW(
        model.sae.parameters(),
        lr=args.sae_learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: base.learning_rate_scale(
            max(step, 1),
            steps=args.sae_steps,
            warmup=args.sae_warmup_steps,
        ),
    )
    evaluations = []
    best_key: tuple[float, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_step: int | None = None
    model.train()
    for step in range(1, args.sae_steps + 1):
        texts = [training_documents[int(index)] for index in schedule[step - 1]]
        encoded = base.tokenize(
            tokenizer,
            texts,
            device=device,
            max_length=args.document_max_length,
        )
        with torch.no_grad(), base.autocast_context(device):
            hidden = model.backbone(
                **base.model_inputs(model.backbone, encoded)
            ).last_hidden_state
            hidden = hidden[encoded['attention_mask'].bool()]
        with base.autocast_context(device):
            reconstruction, auxiliary, train_metrics = (
                model.sae.reconstruction_losses(hidden)
            )
            loss = reconstruction + args.aux_reconstruction_weight * auxiliary
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite SAE loss at step {step}')
        loss.backward()
        model.sae.adjust_decoder_gradient()
        torch.nn.utils.clip_grad_norm_(model.sae.parameters(), args.max_grad_norm)
        optimizer.step()
        model.sae.normalize_decoder()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if task is not None:
            logger = task.get_logger()
            logger.report_scalar('sae_medium', 'loss', float(loss.detach()), step)
            logger.report_scalar(
                'sae_medium',
                'dead_ratio',
                train_metrics['dead_ratio'],
                step,
            )
        if step not in SAE_MILESTONES:
            continue
        reconstruction_metrics = base.evaluate_reconstruction(
            model,
            tokenizer,
            selection_documents,
            device=device,
            max_length=args.document_max_length,
            batch_size=args.eval_batch_size,
        )
        raw_ir = base.evaluate_ir(
            model,
            tokenizer,
            selection_rows,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
            batch_size=args.eval_batch_size,
        )
        evaluation = {
            'step': step,
            'reconstruction': reconstruction_metrics,
            'raw_ir': raw_ir,
        }
        evaluations.append(evaluation)
        key = reconstruction_key(evaluation)
        if best_key is None or key > best_key:
            best_key = key
            best_state = clone_state(model)
            best_step = step
        log(
            f"sae_step={step} reconstruction="
            f"{reconstruction_metrics['reconstruction_mse']:.6f} "
            f"dead={reconstruction_metrics['dead_ratio']:.6f} "
            f"d_nnz={raw_ir['document_cost']['mean_nonzero']:.1f} "
            f"d_maxdf={raw_ir['document_cost']['max_df']:.6f}"
        )
        model.train()
    if best_state is None or best_step is None:
        raise RuntimeError('M1903 SAE stage produced no selectable milestone')
    model.load_state_dict(best_state, strict=True)
    selected = next(
        item for item in evaluations if int(item['step']) == best_step
    )
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(True)
    return {
        'baseline_reconstruction': baseline_reconstruction,
        'baseline_raw_ir': baseline_raw_ir,
        'evaluations': evaluations,
        'selected_step': best_step,
        'selected': selected,
    }


def load_reference(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != depth.SCHEMA:
        raise ValueError(f'not an M1902 summary: {path}')
    branch = payload['branches']['sae_splade']
    if branch['confirmation'] is None:
        raise ValueError('M1902 reference lacks SAE confirmation')
    return {
        'sae_confirmation': branch['confirmation'],
        'control': payload['control'],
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
    *,
    sae_stage: Mapping[str, Any],
    ir_branch: Mapping[str, Any],
    control: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    confirmation = ir_branch['confirmation']
    if confirmation is None:
        return {
            'checks': {'ir_checkpoint_selected': False},
            'authorize_official_data_scale': False,
            'authorize_native_fiqa': False,
        }
    previous = reference['sae_confirmation']
    reconstruction_ratio = (
        sae_stage['selected']['reconstruction']['reconstruction_mse']
        / sae_stage['baseline_reconstruction']['reconstruction_mse']
    )
    previous_ratios = ratio_metrics(confirmation, previous)
    control_ratios = ratio_metrics(confirmation, control)
    progress_checks = {
        'ir_checkpoint_selected': True,
        'confirmation_gate_pass': ir_branch['confirmation_gate']['pass'],
        'reconstruction_improves_10pct': reconstruction_ratio <= 0.90,
        'pairwise_improves_002': (
            confirmation['pairwise_agreement']
            >= previous['pairwise_agreement'] + 0.02
        ),
        'positive_top1_improves_002': (
            confirmation['positive_top1'] >= previous['positive_top1'] + 0.02
        ),
        'document_nnz_safe_vs_m1902': (
            previous_ratios['document_cost_mean_nonzero'] <= 1.15
        ),
        'document_maxdf_improves': (
            confirmation['document_cost']['max_df']
            <= previous['document_cost']['max_df'] * 0.95
            or confirmation['document_cost']['max_df'] < 0.90
        ),
    }
    product_checks = {
        'ranking_safe_vs_control': (
            confirmation['positive_top1'] >= control['positive_top1'] - 0.005
            and confirmation['pairwise_agreement']
            >= control['pairwise_agreement'] - 0.005
        ),
        'teacher_fit_safe_vs_control': (
            confirmation['kl'] <= control['kl']
            or confirmation['margin_mse'] <= control['margin_mse']
        ),
        'document_cost_safe_vs_control': all(
            control_ratios[f'document_cost_{metric}'] <= 1.15
            for metric in ('mean_nonzero', 'flops', 'max_df')
        ),
    }
    return {
        'checks': progress_checks,
        'product_checks': product_checks,
        'reconstruction_ratio': reconstruction_ratio,
        'm1902_cost_ratios': previous_ratios,
        'control_cost_ratios': control_ratios,
        'authorize_official_data_scale': all(progress_checks.values()),
        'authorize_native_fiqa': (
            all(progress_checks.values()) and all(product_checks.values())
        ),
    }


def render(payload: Mapping[str, Any]) -> str:
    gate = payload['gate']
    lines = [
        '# M1903 SAE-SPLADE Medium Depth',
        '',
        f"Official-data scale: **{'PASS' if gate['authorize_official_data_scale'] else 'STOP'}**",
        '',
        f"Native FiQA: **{'PASS' if gate['authorize_native_fiqa'] else 'STOP'}**",
        '',
        '## SAE Depth',
        '',
        '| Step | Reconstruction | Dead ratio | Raw D nnz | Raw D maxDF |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ]
    for evaluation in payload['sae_stage']['evaluations']:
        reconstruction = evaluation['reconstruction']
        raw_ir = evaluation['raw_ir']
        lines.append(
            f"| {evaluation['step']} | "
            f"{reconstruction['reconstruction_mse']:.6f} | "
            f"{reconstruction['dead_ratio']:.6f} | "
            f"{raw_ir['document_cost']['mean_nonzero']:.1f} | "
            f"{raw_ir['document_cost']['max_df']:.6f} |"
        )
    lines.extend([
        '',
        f"Selected SAE step: `{payload['sae_stage']['selected_step']}`",
        '',
        '## IR Depth',
        '',
        '| Step | Pass | KL | Pos top1 | Pairwise | D nnz | D maxDF |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for evaluation in payload['ir_branch']['selection_evaluations']:
        metrics = evaluation['metrics']
        lines.append(
            f"| {evaluation['step']} | {evaluation['gate']['pass']} | "
            f"{metrics['kl']:.6f} | {metrics['positive_top1']:.6f} | "
            f"{metrics['pairwise_agreement']:.6f} | "
            f"{metrics['document_cost']['mean_nonzero']:.1f} | "
            f"{metrics['document_cost']['max_df']:.6f} |"
        )
    lines.extend([
        '',
        f"Selected IR step: `{payload['ir_branch']['selected_step']}`",
        '',
        '## Progress Gate',
        '',
    ])
    for name, passed in gate['checks'].items():
        lines.append(f"- `{name}`: `{'pass' if passed else 'fail'}`")
    lines.extend(['', '## Product Gate', ''])
    for name, passed in gate.get('product_checks', {}).items():
        lines.append(f"- `{name}`: `{'pass' if passed else 'fail'}`")
    lines.append('')
    return '\n'.join(lines)


def validate_locked_config(args: argparse.Namespace) -> None:
    if args.smoke:
        return
    expected = {
        'train_rows': 10_000,
        'selection_rows': 128,
        'confirmation_rows': 512,
        'sae_width': 65_536,
        'sae_topk': 8,
        'sae_aux_topk': 16,
        'sae_steps': 4000,
        'ir_steps': 2000,
        'sae_batch_size': 32,
        'ir_batch_size': 8,
        'sae_warmup_steps': 100,
        'ir_warmup_steps': 40,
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
        raise ValueError(f'M1903 locked config mismatch: {mismatches}')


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
    validation = base.load_rows(
        args.validation_data,
        args.selection_rows + args.confirmation_rows,
    )
    selection_rows, confirmation_rows = depth.split_validation(
        validation,
        selection_rows=args.selection_rows,
        confirmation_rows=args.confirmation_rows,
    )
    training_documents = base.document_pool(training_rows)
    selection_documents = base.document_pool(selection_rows[:16])
    sae_schedule = base.paired_schedule(
        rows=len(training_documents),
        steps=args.sae_steps,
        batch_size=args.sae_batch_size,
        seed=args.seed + 1,
    )
    torch.manual_seed(args.seed)
    model = base.build_sae_model(args.model_path, device, args)
    sae_stage = train_sae_medium(
        model,
        tokenizer,
        training_documents,
        selection_documents,
        selection_rows,
        sae_schedule,
        args=args,
        device=device,
        task=task,
    )
    base.save_checkpoint(
        args.output_dir / f"sae_stage_selected_step{sae_stage['selected_step']}.pt",
        model,
        stage=f"sae_selected_step{sae_stage['selected_step']}",
    )

    ir_args = argparse.Namespace(**vars(args))
    ir_args.batch_size = args.ir_batch_size
    ir_args.warmup_steps = args.ir_warmup_steps
    ir_schedule = base.paired_schedule(
        rows=len(training_rows),
        steps=args.ir_steps,
        batch_size=args.ir_batch_size,
        seed=args.seed,
    )
    ir_branch = depth.train_depth_branch(
        'sae_splade',
        model,
        tokenizer,
        training_rows,
        selection_rows,
        confirmation_rows,
        ir_schedule,
        args=ir_args,
        device=device,
        task=task,
        milestones=IR_MILESTONES,
    )
    del model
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
    reference = load_reference(args.m1902_summary)
    payload: dict[str, Any] = {
        'schema': SCHEMA,
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'sae_milestones': list(SAE_MILESTONES),
            'ir_milestones': list(IR_MILESTONES),
        },
        'sae_stage': sae_stage,
        'ir_branch': ir_branch,
        'control': control,
        'reference': reference,
    }
    payload['gate'] = final_gate(
        sae_stage=sae_stage,
        ir_branch=ir_branch,
        control=control,
        reference=reference,
    )
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1903_summary', payload)
        task.close()
    log(
        'decision='
        f"official_data={payload['gate']['authorize_official_data_scale']} "
        f"native_fiqa={payload['gate']['authorize_native_fiqa']}"
    )


if __name__ == '__main__':
    main()
