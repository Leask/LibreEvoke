#!/usr/bin/env python3
"""Run the locked M1904 full-FLOPS-ramp SAE-SPLADE diagnostic."""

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
import train_m1903_sae_splade_medium_depth as medium


SCHEMA = 'm1904_sae_splade_full_ramp_v1'
IR_MILESTONES = (100, 500, 1000, 2000, 4000, 6000, 8000, 10_000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--control-model-path', type=Path, required=True)
    parser.add_argument('--m1903-summary', type=Path, required=True)
    parser.add_argument('--sae-checkpoint', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=10_000)
    parser.add_argument('--selection-rows', type=int, default=128)
    parser.add_argument('--confirmation-rows', type=int, default=512)
    parser.add_argument('--sae-width', type=int, default=65_536)
    parser.add_argument('--sae-topk', type=int, default=8)
    parser.add_argument('--sae-aux-topk', type=int, default=16)
    parser.add_argument(
        '--sae-dead-token-threshold',
        type=int,
        default=10_000_000,
    )
    parser.add_argument('--ir-steps', type=int, default=10_000)
    parser.add_argument('--ir-batch-size', type=int, default=8)
    parser.add_argument('--ir-learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--ir-warmup-steps', type=int, default=40)
    parser.add_argument('--flops-ramp-steps', type=int, default=6000)
    parser.add_argument('--lambda-query', type=float, default=0.06)
    parser.add_argument('--lambda-document', type=float, default=0.04)
    parser.add_argument('--margin-weight', type=float, default=0.05)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--query-max-length', type=int, default=32)
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--eval-batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1903)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1900')
    parser.add_argument(
        '--clearml-task',
        default='m1904-sae-splade-full-ramp',
    )
    parser.add_argument('--smoke', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1904] {message}', flush=True)


def clone_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def load_model_checkpoint(model: torch.nn.Module, path: Path) -> str:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    state_dict = payload.get('state_dict')
    stage = str(payload.get('stage') or '')
    if payload.get('schema') != base.SCHEMA or not isinstance(
        state_dict,
        Mapping,
    ):
        raise ValueError(f'invalid M1903 SAE checkpoint: {path}')
    if not stage.startswith('sae_selected_step'):
        raise ValueError(f'M1904 requires a pre-IR SAE checkpoint: {stage}')
    model.load_state_dict(state_dict, strict=True)
    return stage


def load_reference(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != medium.SCHEMA:
        raise ValueError(f'not an M1903 summary: {path}')
    branch = payload['ir_branch']
    selected_step = branch['selected_step']
    selected = next(
        evaluation['metrics']
        for evaluation in branch['selection_evaluations']
        if int(evaluation['step']) == int(selected_step)
    )
    if branch['confirmation'] is None:
        raise ValueError('M1903 reference lacks disjoint confirmation')
    return {
        'selection': selected,
        'confirmation': branch['confirmation'],
        'control': payload['control'],
    }


def selection_floor(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    checks = {
        'pairwise_floor': (
            candidate['pairwise_agreement']
            >= reference['pairwise_agreement'] - 0.01
        ),
        'positive_top1_floor': (
            candidate['positive_top1'] >= reference['positive_top1'] - 0.02
        ),
        'document_not_collapsed': (
            candidate['document_cost']['mean_nonzero'] >= 16.0
        ),
        'finite': bool(candidate['finite']),
    }
    return {'checks': checks, 'pass': all(checks.values())}


def frontier_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    document = metrics['document_cost']
    return (
        -float(document['max_df']),
        -float(document['flops']),
        float(metrics['pairwise_agreement']),
        float(metrics['positive_top1']),
        -float(metrics['kl']),
        -float(metrics['margin_mse']),
    )


def train_full_ramp(
    model: base.SAESplade,
    tokenizer: Any,
    training_rows: Sequence[Mapping[str, Any]],
    selection_rows: Sequence[Mapping[str, Any]],
    confirmation_rows: Sequence[Mapping[str, Any]],
    reference: Mapping[str, Any],
    schedule: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    task: Any | None,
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
            warmup=args.ir_warmup_steps,
        ),
    )
    evaluations: list[dict[str, Any]] = []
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
            query_weight = base.flops_weight(
                step,
                target=args.lambda_query,
                ramp_steps=args.flops_ramp_steps,
            )
            document_weight = base.flops_weight(
                step,
                target=args.lambda_document,
                ramp_steps=args.flops_ramp_steps,
            )
            loss = (
                kl
                + args.margin_weight * margin
                + query_weight * base.flops_loss(queries)
                + document_weight
                * base.flops_loss(
                    documents.reshape(-1, documents.shape[-1])
                )
            )
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite M1904 loss at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if task is not None:
            logger = task.get_logger()
            logger.report_scalar('sae_splade', 'loss', float(loss.detach()), step)
            logger.report_scalar('sae_splade', 'kl', float(kl.detach()), step)
            logger.report_scalar('sae_splade', 'flops_d_weight', document_weight, step)
        if step not in IR_MILESTONES:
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
        branch_gate = base.branch_gate(selection_baseline, metrics)
        floor = selection_floor(reference['selection'], metrics)
        eligible = bool(branch_gate['pass'] and floor['pass'])
        evaluation = {
            'step': step,
            'metrics': metrics,
            'branch_gate': branch_gate,
            'selection_floor': floor,
            'eligible': eligible,
            'query_flops_weight': query_weight,
            'document_flops_weight': document_weight,
        }
        evaluations.append(evaluation)
        key = frontier_key(metrics)
        if eligible and (best_key is None or key > best_key):
            best_key = key
            best_state = clone_state(model)
            best_step = step
        log(
            f'step={step} eligible={eligible} '
            f"pair={metrics['pairwise_agreement']:.6f} "
            f"top1={metrics['positive_top1']:.6f} "
            f"kl={metrics['kl']:.6f} "
            f"d_flops={metrics['document_cost']['flops']:.6f} "
            f"d_maxdf={metrics['document_cost']['max_df']:.6f} "
            f'd_weight={document_weight:.6f}'
        )
        model.train()
    if best_state is None or best_step is None:
        return {
            'selection_baseline': selection_baseline,
            'selection_evaluations': evaluations,
            'selected_step': None,
            'confirmation_baseline': confirmation_baseline,
            'confirmation': None,
            'confirmation_gate': None,
        }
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
        args.output_dir / f'sae_splade_selected_step{best_step}.pt',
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
        f'document_cost_{metric}': (
            float(candidate['document_cost'][metric])
            / max(float(control['document_cost'][metric]), 1.0e-12)
        )
        for metric in ('mean_nonzero', 'flops', 'max_df')
    }


def final_gate(
    branch: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    flops_ramp_steps: int,
) -> dict[str, Any]:
    confirmation = branch['confirmation']
    selected_step = branch['selected_step']
    if confirmation is None or selected_step is None:
        return {
            'checks': {'checkpoint_selected': False},
            'authorize_official_data_scale': False,
            'authorize_native_fiqa': False,
        }
    previous = reference['confirmation']
    control = reference['control']
    previous_ratios = ratio_metrics(confirmation, previous)
    control_ratios = ratio_metrics(confirmation, control)
    checks = {
        'checkpoint_selected': True,
        'selected_after_full_ramp': selected_step >= flops_ramp_steps,
        'confirmation_gate_pass': branch['confirmation_gate']['pass'],
        'pairwise_retained': (
            confirmation['pairwise_agreement']
            >= previous['pairwise_agreement'] - 0.005
        ),
        'positive_top1_retained': (
            confirmation['positive_top1'] >= previous['positive_top1'] - 0.02
        ),
        'document_maxdf_safe': (
            confirmation['document_cost']['max_df'] <= 0.95
        ),
        'document_flops_not_worse': (
            previous_ratios['document_cost_flops'] <= 1.0
        ),
        'document_nnz_safe': (
            previous_ratios['document_cost_mean_nonzero'] <= 1.15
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
        'checks': checks,
        'product_checks': product_checks,
        'm1903_cost_ratios': previous_ratios,
        'control_cost_ratios': control_ratios,
        'authorize_official_data_scale': all(checks.values()),
        'authorize_native_fiqa': (
            all(checks.values()) and all(product_checks.values())
        ),
    }


def render(payload: Mapping[str, Any]) -> str:
    gate = payload['gate']
    lines = [
        '# M1904 SAE-SPLADE Full Ramp',
        '',
        (
            'Official-data scale: '
            f"**{'PASS' if gate['authorize_official_data_scale'] else 'STOP'}**"
        ),
        '',
        f"Native FiQA: **{'PASS' if gate['authorize_native_fiqa'] else 'STOP'}**",
        '',
        '| Step | Eligible | Pairwise | Pos top1 | KL | D FLOPS | D maxDF | D weight |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for evaluation in payload['branch']['selection_evaluations']:
        metrics = evaluation['metrics']
        lines.append(
            f"| {evaluation['step']} | {evaluation['eligible']} | "
            f"{metrics['pairwise_agreement']:.6f} | "
            f"{metrics['positive_top1']:.6f} | {metrics['kl']:.6f} | "
            f"{metrics['document_cost']['flops']:.6f} | "
            f"{metrics['document_cost']['max_df']:.6f} | "
            f"{evaluation['document_flops_weight']:.6f} |"
        )
    lines.extend([
        '',
        f"Selected step: `{payload['branch']['selected_step']}`",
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
        'ir_steps': 10_000,
        'ir_batch_size': 8,
        'ir_warmup_steps': 40,
        'flops_ramp_steps': 6000,
        'query_max_length': 32,
        'document_max_length': 256,
        'seed': 1903,
    }
    mismatches = {
        name: (getattr(args, name), value)
        for name, value in expected.items()
        if getattr(args, name) != value
    }
    if mismatches:
        raise ValueError(f'M1904 locked config mismatch: {mismatches}')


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
    reference = load_reference(args.m1903_summary)
    model = base.build_sae_model(args.model_path, device, args)
    checkpoint_stage = load_model_checkpoint(model, args.sae_checkpoint)
    schedule = base.paired_schedule(
        rows=len(training_rows),
        steps=args.ir_steps,
        batch_size=args.ir_batch_size,
        seed=args.seed,
    )
    branch = train_full_ramp(
        model,
        tokenizer,
        training_rows,
        selection_rows,
        confirmation_rows,
        reference,
        schedule,
        args=args,
        device=device,
        task=task,
    )
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    payload: dict[str, Any] = {
        'schema': SCHEMA,
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'ir_milestones': list(IR_MILESTONES),
            'checkpoint_stage': checkpoint_stage,
        },
        'reference': reference,
        'branch': branch,
    }
    payload['gate'] = final_gate(
        branch,
        reference,
        flops_ramp_steps=args.flops_ramp_steps,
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
        task.upload_artifact('m1904_summary', payload)
        task.close()
    log(
        'decision='
        f"official_data={payload['gate']['authorize_official_data_scale']} "
        f"native_fiqa={payload['gate']['authorize_native_fiqa']}"
    )


if __name__ == '__main__':
    main()
