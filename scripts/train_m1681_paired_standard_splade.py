#!/usr/bin/env python3
"""Run paired standard SPLADE canaries for M1681."""

from __future__ import annotations

import argparse
import inspect
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F


SCHEMA = 'm1681_paired_standard_splade_v1'
BRANCHES = ('rescaled_k8', 'vt_quantile_apc')
EVAL_STEPS = (0, 100, 250, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-model', type=Path, required=True)
    parser.add_argument('--vt-model', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=4096)
    parser.add_argument('--validation-rows', type=int, default=128)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--gradient-accumulation', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--warmup-steps', type=int, default=20)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--flops-ramp-steps', type=int, default=167)
    parser.add_argument('--lambda-query', type=float, default=0.1)
    parser.add_argument('--lambda-document', type=float, default=0.08)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--eval-batch-size', type=int, default=4)
    parser.add_argument('--rescale-factor', type=float, default=8.0)
    parser.add_argument(
        '--schedule-mode',
        choices=('scaled_canary', 'official_absolute'),
        default='scaled_canary',
    )
    parser.add_argument('--seed', type=int, default=1681)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1681')
    parser.add_argument(
        '--clearml-task',
        default='m1681-paired-standard-splade-canary',
    )
    parser.add_argument('--smoke', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1681] {message}', flush=True)


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect({
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        })
        return task
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def load_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            if not row.get('query') or not row.get('pos'):
                continue
            if len(row.get('negs', [])) < 8:
                continue
            if len(row.get('neg_scores', [])) < 8:
                continue
            rows.append(row)
            if len(rows) >= limit:
                return rows
    raise RuntimeError(f'only found {len(rows)} complete rows in {path}')


def paired_schedule(
    *,
    rows: int,
    steps: int,
    batch_size: int,
    accumulation: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    shape = (steps, accumulation, batch_size)
    return (
        generator.integers(0, rows, size=shape, dtype=np.int64),
        generator.integers(0, 8, size=shape, dtype=np.int64),
    )


def model_inputs(model: Any, encoded: dict[str, torch.Tensor]) -> dict[str, Any]:
    accepted = set(inspect.signature(model.forward).parameters)
    return {key: value for key, value in encoded.items() if key in accepted}


def tokenize(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt',
    )
    return {key: value.to(device) for key, value in encoded.items()}


def pooled_impacts(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
) -> torch.Tensor:
    encoded = tokenize(
        tokenizer,
        texts,
        device=device,
        max_length=max_length,
    )
    context = (
        torch.autocast(device_type='cuda', dtype=torch.bfloat16)
        if device.type == 'cuda'
        else torch.autocast(device_type='cpu', enabled=False)
    )
    with context:
        logits = model(**model_inputs(model, encoded)).logits
        impacts = torch.log1p(torch.relu(logits))
        impacts = impacts.masked_fill(
            ~encoded['attention_mask'].bool().unsqueeze(-1),
            0.0,
        ).amax(dim=1)
    impacts = impacts.float()
    allowed = torch.ones(
        impacts.shape[1],
        dtype=impacts.dtype,
        device=device,
    )
    allowed[tokenizer.all_special_ids] = 0.0
    return impacts * allowed


def flops_loss(representations: torch.Tensor) -> torch.Tensor:
    return torch.square(representations.abs().mean(dim=0)).sum()


def branch_model(
    name: str,
    *,
    source_model: Path,
    vt_model: Path,
    device: torch.device,
    rescale_factor: float,
) -> tuple[Any, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    path = source_model if name == 'rescaled_k8' else vt_model
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float32,
    ).to(device)
    if name == 'rescaled_k8':
        with torch.no_grad():
            model.get_output_embeddings().weight.div_(rescale_factor)
    return tokenizer, model


def row_spearman(student: np.ndarray, teacher: np.ndarray) -> float:
    correlations = []
    for left, right in zip(student, teacher, strict=True):
        result = stats.spearmanr(left, right)
        correlations.append(
            0.0 if not np.isfinite(result.statistic) else result.statistic
        )
    return float(np.mean(correlations))


def finalize_cost(
    total: torch.Tensor,
    document_frequency: torch.Tensor,
    *,
    rows: int,
    nonzeros: int,
) -> dict[str, float]:
    mean = total / rows
    return {
        'mean_nonzero': nonzeros / rows,
        'flops': float(torch.square(mean).sum().item()),
        'max_df': float(document_frequency.max().item() / rows),
    }


@torch.no_grad()
def evaluate(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    query_max_length: int,
    document_max_length: int,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    scores = []
    teacher_scores = []
    query_sum = torch.zeros(len(tokenizer), dtype=torch.float64)
    document_sum = torch.zeros(len(tokenizer), dtype=torch.float64)
    query_df = torch.zeros(len(tokenizer), dtype=torch.int64)
    document_df = torch.zeros(len(tokenizer), dtype=torch.int64)
    query_nonzeros = 0
    document_nonzeros = 0
    query_rows = 0
    document_rows = 0

    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        queries = pooled_impacts(
            model,
            tokenizer,
            [row['query'] for row in batch],
            device=device,
            max_length=query_max_length,
        )
        documents = pooled_impacts(
            model,
            tokenizer,
            [
                text
                for row in batch
                for text in [row['pos'], *row['negs'][:8]]
            ],
            device=device,
            max_length=document_max_length,
        ).reshape(len(batch), 9, -1)
        student = torch.einsum('bv,bcv->bc', queries, documents)
        scores.append(student.cpu())
        teacher_scores.append(torch.tensor([
            [row['pos_score'], *row['neg_scores'][:8]]
            for row in batch
        ]))

        query_cpu = queries.double().cpu()
        document_cpu = documents.reshape(-1, documents.shape[-1]).double().cpu()
        query_sum += query_cpu.sum(dim=0)
        document_sum += document_cpu.sum(dim=0)
        query_df += (query_cpu > 0.0).sum(dim=0)
        document_df += (document_cpu > 0.0).sum(dim=0)
        query_nonzeros += int((query_cpu > 0.0).sum().item())
        document_nonzeros += int((document_cpu > 0.0).sum().item())
        query_rows += len(query_cpu)
        document_rows += len(document_cpu)

    student = torch.cat(scores).float()
    teacher = torch.cat(teacher_scores).float()
    student_margin = student[:, :1] - student[:, 1:]
    teacher_margin = teacher[:, :1] - teacher[:, 1:]
    sign_accuracy = (
        torch.sign(student_margin) == torch.sign(teacher_margin)
    ).float().mean()
    return {
        'margin_mse': float(F.mse_loss(student_margin, teacher_margin).item()),
        'margin_sign_accuracy': float(sign_accuracy.item()),
        'teacher_top1_agreement': float(
            (student.argmax(dim=1) == teacher.argmax(dim=1)).float().mean().item()
        ),
        'row_spearman': row_spearman(
            student.numpy(),
            teacher.numpy(),
        ),
        'query_cost': finalize_cost(
            query_sum,
            query_df,
            rows=query_rows,
            nonzeros=query_nonzeros,
        ),
        'document_cost': finalize_cost(
            document_sum,
            document_df,
            rows=document_rows,
            nonzeros=document_nonzeros,
        ),
        'finite': bool(
            torch.isfinite(student).all() and torch.isfinite(teacher).all()
        ),
    }


def branch_gate(
    baseline: Mapping[str, Any],
    final: Mapping[str, Any],
    *,
    schedule_mode: str = 'scaled_canary',
) -> dict[str, Any]:
    ratios = {}
    for side in ('query_cost', 'document_cost'):
        for metric in ('mean_nonzero', 'flops', 'max_df'):
            ratios[f'{side}_{metric}'] = (
                final[side][metric] / max(baseline[side][metric], 1.0e-12)
            )
    checks: dict[str, bool] = {
        'margin_mse_improves': (
            final['margin_mse'] <= baseline['margin_mse'] * 0.95
        ),
        'margin_sign_safe': (
            final['margin_sign_accuracy']
            >= baseline['margin_sign_accuracy'] - 0.005
        ),
        'teacher_top1_safe': (
            final['teacher_top1_agreement']
            >= baseline['teacher_top1_agreement'] - 0.005
        ),
        'finite': final['finite'],
    }
    if schedule_mode == 'scaled_canary':
        checks['cost_safe'] = all(value <= 1.10 for value in ratios.values())
    elif schedule_mode == 'official_absolute':
        checks['query_not_collapsed'] = (
            final['query_cost']['mean_nonzero']
            >= baseline['query_cost']['mean_nonzero'] * 0.10
        )
        checks['document_not_collapsed'] = (
            final['document_cost']['mean_nonzero']
            >= baseline['document_cost']['mean_nonzero'] * 0.10
        )
    else:
        raise ValueError(f'unknown schedule mode: {schedule_mode}')
    return {
        'checks': checks,
        'cost_ratios': ratios,
        'pass': all(checks.values()),
    }


def paired_gate(
    branches: Mapping[str, Any],
    schedule_mode: str = 'scaled_canary',
) -> dict[str, Any]:
    vt = branches['vt_quantile_apc']
    control = branches['rescaled_k8']
    vt_final = vt['evaluations'][-1]['metrics']
    control_final = control['evaluations'][-1]['metrics']
    checks = {
        'vt_branch_pass': vt['gate']['pass'],
        'vt_margin_advantage': (
            vt_final['margin_mse'] <= control_final['margin_mse'] * 0.95
        ),
        'vt_sign_safe_vs_control': (
            vt_final['margin_sign_accuracy']
            >= control_final['margin_sign_accuracy'] - 0.005
        ),
        'vt_top1_safe_vs_control': (
            vt_final['teacher_top1_agreement']
            >= control_final['teacher_top1_agreement'] - 0.005
        ),
    }
    passed = all(checks.values())
    return {
        'checks': checks,
        'authorize_fiqa_retrieval': (
            passed if schedule_mode == 'scaled_canary' else False
        ),
        'authorize_long_training': (
            passed if schedule_mode == 'official_absolute' else False
        ),
    }


def gate_authorized(gate: Mapping[str, Any]) -> bool:
    return bool(
        gate.get('authorize_fiqa_retrieval')
        or gate.get('authorize_long_training')
    )


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1681 Paired Standard SPLADE Canary',
        '',
        f"Decision: **{'PASS' if gate_authorized(payload['gate']) else 'STOP'}**",
        '',
    ]
    for name, branch in payload['branches'].items():
        lines.extend([
            f'## {name}',
            '',
            '| Step | Margin MSE | Sign | Top1 | Spearman | Q nnz | D nnz |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for evaluation in branch['evaluations']:
            metrics = evaluation['metrics']
            lines.append(
                f"| {evaluation['step']} | {metrics['margin_mse']:.6f} | "
                f"{metrics['margin_sign_accuracy']:.6f} | "
                f"{metrics['teacher_top1_agreement']:.6f} | "
                f"{metrics['row_spearman']:.6f} | "
                f"{metrics['query_cost']['mean_nonzero']:.1f} | "
                f"{metrics['document_cost']['mean_nonzero']:.1f} |"
            )
        lines.extend(['', f"Branch pass: `{branch['gate']['pass']}`", ''])
    lines.extend(['## Paired Gate', ''])
    for name, passed in payload['gate']['checks'].items():
        lines.append(f"- `{name}`: `{'pass' if passed else 'fail'}`")
    lines.append('')
    return '\n'.join(lines)


def train_branch(
    name: str,
    *,
    args: argparse.Namespace,
    training_rows: Sequence[dict[str, Any]],
    validation_rows: Sequence[dict[str, Any]],
    row_schedule: np.ndarray,
    negative_schedule: np.ndarray,
    device: torch.device,
    task: Any | None,
) -> dict[str, Any]:
    tokenizer, model = branch_model(
        name,
        source_model=args.source_model,
        vt_model=args.vt_model,
        device=device,
        rescale_factor=args.rescale_factor,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    def lr_factor(step: int) -> float:
        if step < args.warmup_steps:
            return max(step, 1) / max(args.warmup_steps, 1)
        return max(
            0.0,
            (args.steps - step) / max(args.steps - args.warmup_steps, 1),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    baseline = evaluate(
        model,
        tokenizer,
        validation_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    evaluations = [{'step': 0, 'metrics': baseline}]
    optimizer.zero_grad(set_to_none=True)
    model.train()
    for step in range(1, args.steps + 1):
        step_margin = 0.0
        step_loss = 0.0
        for accumulation in range(args.gradient_accumulation):
            row_ids = row_schedule[step - 1, accumulation]
            negative_ids = negative_schedule[step - 1, accumulation]
            batch = [training_rows[int(index)] for index in row_ids]
            queries = pooled_impacts(
                model,
                tokenizer,
                [row['query'] for row in batch],
                device=device,
                max_length=args.query_max_length,
            )
            documents = pooled_impacts(
                model,
                tokenizer,
                [
                    text
                    for row, negative in zip(batch, negative_ids, strict=True)
                    for text in (row['pos'], row['negs'][int(negative)])
                ],
                device=device,
                max_length=args.document_max_length,
            ).reshape(len(batch), 2, -1)
            student = torch.einsum('bv,bcv->bc', queries, documents)
            student_margin = student[:, 0] - student[:, 1]
            teacher_margin = torch.tensor(
                [
                    row['pos_score'] - row['neg_scores'][int(negative)]
                    for row, negative in zip(batch, negative_ids, strict=True)
                ],
                dtype=torch.float32,
                device=device,
            )
            margin = F.mse_loss(student_margin, teacher_margin)
            progress = min(step / args.flops_ramp_steps, 1.0)
            query_lambda = args.lambda_query * progress * progress
            document_lambda = args.lambda_document * progress * progress
            loss = (
                margin
                + query_lambda * flops_loss(queries)
                + document_lambda * flops_loss(documents.reshape(-1, documents.shape[-1]))
            ) / args.gradient_accumulation
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite {name} loss at step {step}')
            loss.backward()
            step_margin += float(margin.detach().item())
            step_loss += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if task is not None:
            logger = task.get_logger()
            logger.report_scalar(name, 'train_loss', step_loss, step)
            logger.report_scalar(name, 'margin_mse', step_margin, step)
        if step not in EVAL_STEPS and step != args.steps:
            continue
        metrics = evaluate(
            model,
            tokenizer,
            validation_rows,
            device=device,
            query_max_length=args.query_max_length,
            document_max_length=args.document_max_length,
            batch_size=args.eval_batch_size,
        )
        evaluations.append({'step': step, 'metrics': metrics})
        log(
            f"branch={name} step={step} mse={metrics['margin_mse']:.6f} "
            f"sign={metrics['margin_sign_accuracy']:.6f} "
            f"top1={metrics['teacher_top1_agreement']:.6f}"
        )
        model.train()

    result_gate = branch_gate(
        baseline,
        evaluations[-1]['metrics'],
        schedule_mode=args.schedule_mode,
    )
    artifact = None
    if result_gate['pass']:
        artifact_path = args.output_dir / name / 'model'
        model.save_pretrained(artifact_path, safe_serialization=True)
        tokenizer.save_pretrained(artifact_path)
        artifact = str(artifact_path)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return {
        'evaluations': evaluations,
        'gate': result_gate,
        'artifact': artifact,
    }


def main() -> None:
    args = parse_args()
    expected_ramp = (
        167 if args.schedule_mode == 'scaled_canary' else 50000
    )
    if not args.smoke and (
        args.steps != 500 or args.flops_ramp_steps != expected_ramp
    ):
        raise ValueError('M1681/M1682 steps and FLOPS ramp are locked')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    task = init_clearml(args)
    training_rows = load_rows(args.train_data, args.train_rows)
    validation_rows = load_rows(args.validation_data, args.validation_rows)
    row_schedule, negative_schedule = paired_schedule(
        rows=len(training_rows),
        steps=args.steps,
        batch_size=args.batch_size,
        accumulation=args.gradient_accumulation,
        seed=args.seed,
    )
    branches = {}
    for name in BRANCHES:
        branches[name] = train_branch(
            name,
            args=args,
            training_rows=training_rows,
            validation_rows=validation_rows,
            row_schedule=row_schedule,
            negative_schedule=negative_schedule,
            device=device,
            task=task,
        )
    payload = {
        'schema': SCHEMA,
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'effective_batch_size': (
                args.batch_size * args.gradient_accumulation
            ),
            'validation_surface': 'all_eight_negatives',
            'official_splade_commit': (
                '8dcd33a054d790e74aceda25b128c1b188c5d9c1'
            ),
        },
        'branches': branches,
    }
    payload['gate'] = paired_gate(branches, args.schedule_mode)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1681_summary', payload)
        task.close()
    log(
        'decision='
        f"{'authorize_next' if gate_authorized(payload['gate']) else 'stop'}"
    )


if __name__ == '__main__':
    main()
