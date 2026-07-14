#!/usr/bin/env python3
"""Run the locked M1901 standard-SPLADE versus SAE-SPLADE canary."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import nn
from torch.nn import functional as functional


SCHEMA = 'm1901_paired_sae_splade_canary_v2'
BRANCHES = ('standard_splade', 'sae_splade')
OFFICIAL_COMMIT = '2056602254ef8ab2162e1f7424a570596b448f71'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=4096)
    parser.add_argument('--validation-rows', type=int, default=128)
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
    parser.add_argument('--seed', type=int, default=1901)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1900')
    parser.add_argument(
        '--clearml-task',
        default='m1901-paired-sae-splade-canary',
    )
    parser.add_argument('--smoke', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1901] {message}', flush=True)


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


def document_pool(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        text
        for row in rows
        for text in (row['pos'], *row['negs'][:8])
    ]


def paired_schedule(
    *,
    rows: int,
    steps: int,
    batch_size: int,
    seed: int,
) -> np.ndarray:
    generator = np.random.default_rng(seed)
    return generator.integers(
        0,
        rows,
        size=(steps, batch_size),
        dtype=np.int64,
    )


def model_inputs(model: Any, encoded: Mapping[str, torch.Tensor]) -> dict[str, Any]:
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


def autocast_context(device: torch.device) -> Any:
    if device.type != 'cuda':
        return nullcontext()
    return torch.autocast(device_type='cuda', dtype=torch.bfloat16)


class TopKSAE(nn.Module):
    """Independent implementation of the paper's TopK SAE shape."""

    def __init__(
        self,
        hidden_size: int,
        width: int,
        topk: int,
        aux_topk: int,
        dead_token_threshold: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.width = width
        self.topk = topk
        self.aux_topk = aux_topk
        self.dead_token_threshold = dead_token_threshold
        encoder = torch.empty(hidden_size, width)
        nn.init.kaiming_uniform_(encoder, a=math.sqrt(5), mode='fan_out')
        self.encoder_weight = nn.Parameter(encoder.T.contiguous().T)
        decoder = functional.normalize(encoder.T, dim=-1).contiguous()
        self.decoder_weight = nn.Parameter(decoder)
        self.encoder_bias = nn.Parameter(torch.zeros(width))
        self.decoder_bias = nn.Parameter(torch.zeros(hidden_size))
        self.register_buffer(
            'node_age',
            torch.zeros(width, dtype=torch.long),
        )

    def encode_tokens(
        self,
        hidden: torch.Tensor,
        *,
        update_activity: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if update_activity is None:
            update_activity = self.training
        preactivation = (
            (hidden - self.decoder_bias) @ self.encoder_weight
            + self.encoder_bias
        )
        values, indices = torch.topk(preactivation, self.topk, dim=-1)
        values = functional.relu(values)
        dead = self.node_age > self.dead_token_threshold
        if dead.any():
            auxiliary = preactivation.masked_fill(~dead, float('-inf'))
            aux_values, aux_indices = torch.topk(
                auxiliary,
                min(self.aux_topk, self.width),
                dim=-1,
            )
            aux_values = functional.relu(aux_values)
        else:
            aux_indices = indices[:, :min(self.aux_topk, self.topk)]
            aux_values = torch.zeros_like(values[:, :aux_indices.shape[1]])
        if update_activity:
            with torch.no_grad():
                self.node_age.add_(hidden.shape[0])
                active = indices[values > 0.0].unique()
                self.node_age[active] = 0
        return indices, values, aux_indices, aux_values

    def decode_tokens(
        self,
        indices: torch.Tensor,
        values: torch.Tensor,
        *,
        include_bias: bool,
    ) -> torch.Tensor:
        rows = self.decoder_weight[indices]
        decoded = torch.einsum('tk,tkh->th', values, rows)
        if include_bias:
            decoded = decoded + self.decoder_bias
        return decoded

    def reconstruction_losses(
        self,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        indices, values, aux_indices, aux_values = self.encode_tokens(hidden)
        reconstructed = self.decode_tokens(
            indices,
            values,
            include_bias=True,
        )
        reconstruction = torch.square(
            hidden.detach() - reconstructed
        ).sum(dim=-1).mean()
        auxiliary = self.decode_tokens(
            aux_indices,
            aux_values,
            include_bias=False,
        ) + reconstructed.detach()
        auxiliary_loss = torch.square(
            hidden.detach() - auxiliary
        ).sum(dim=-1).mean()
        metrics = {
            'reconstruction_mse': float(reconstruction.detach().item()),
            'auxiliary_mse': float(auxiliary_loss.detach().item()),
            'active_per_token': float((values > 0.0).sum(dim=-1).float().mean()),
            'dead_ratio': float(
                (self.node_age > self.dead_token_threshold).float().mean()
            ),
        }
        return reconstruction, auxiliary_loss, metrics

    def adjust_decoder_gradient(self) -> None:
        gradient = self.decoder_weight.grad
        if gradient is None:
            return
        normalized = functional.normalize(self.decoder_weight.data, dim=-1)
        parallel = (gradient * normalized).sum(dim=-1, keepdim=True)
        gradient.sub_(parallel * normalized)

    def normalize_decoder(self) -> None:
        with torch.no_grad():
            self.decoder_weight.copy_(
                functional.normalize(self.decoder_weight, dim=-1)
            )


def pool_latents(
    indices: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    width: int,
) -> torch.Tensor:
    batch = values.shape[0]
    values = values * mask.unsqueeze(-1)
    offsets = (
        torch.arange(batch, device=values.device).reshape(-1, 1, 1) * width
    )
    flat_indices = (indices + offsets).reshape(-1)
    output = values.new_zeros(batch * width)
    output.scatter_reduce_(
        0,
        flat_indices,
        values.reshape(-1),
        reduce='amax',
        include_self=True,
    )
    return torch.log1p(output.reshape(batch, width))


class StandardSplade(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.dimension = int(model.config.vocab_size)

    def encode(self, encoded: Mapping[str, torch.Tensor]) -> torch.Tensor:
        logits = self.model(**model_inputs(self.model, encoded)).logits
        values = functional.relu(logits)
        values = values * encoded['attention_mask'].unsqueeze(-1)
        return torch.log1p(values.amax(dim=1)) * self.scale


class SAESplade(nn.Module):
    def __init__(self, backbone: nn.Module, sae: TopKSAE) -> None:
        super().__init__()
        self.backbone = backbone
        self.sae = sae
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.dimension = sae.width

    def encode(self, encoded: Mapping[str, torch.Tensor]) -> torch.Tensor:
        hidden = self.backbone(
            **model_inputs(self.backbone, encoded)
        ).last_hidden_state
        batch, length, hidden_size = hidden.shape
        flat = hidden.reshape(batch * length, hidden_size)
        indices, values, _, _ = self.sae.encode_tokens(flat)
        indices = indices.reshape(batch, length, -1)
        values = values.reshape(batch, length, -1)
        return pool_latents(
            indices,
            values,
            encoded['attention_mask'],
            width=self.dimension,
        ) * self.scale


def encode_texts(
    model: StandardSplade | SAESplade,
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
    return model.encode(encoded)


def flops_loss(representations: torch.Tensor) -> torch.Tensor:
    mean = representations.float().abs().mean(dim=0)
    return torch.square(mean).sum()


def distillation_losses(
    student: torch.Tensor,
    teacher: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    student_log = functional.log_softmax(student.float(), dim=-1)
    teacher_log = functional.log_softmax(teacher.float(), dim=-1)
    kl = functional.kl_div(
        student_log,
        teacher_log,
        reduction='batchmean',
        log_target=True,
    )
    student_margin = student[:, :1] - student[:, 1:]
    teacher_margin = teacher[:, :1] - teacher[:, 1:]
    margin = functional.mse_loss(student_margin.float(), teacher_margin.float())
    return kl, margin


def learning_rate_scale(step: int, *, steps: int, warmup: int) -> float:
    if step <= warmup:
        return step / max(warmup, 1)
    return max((steps - step) / max(steps - warmup, 1), 0.0)


def flops_weight(step: int, *, target: float, ramp_steps: int) -> float:
    progress = min(step / max(ramp_steps, 1), 1.0)
    return target * progress * progress


def row_spearman(student: np.ndarray, teacher: np.ndarray) -> float:
    correlations = []
    for left, right in zip(student, teacher, strict=True):
        correlation = stats.spearmanr(left, right).statistic
        correlations.append(0.0 if not np.isfinite(correlation) else correlation)
    return float(np.mean(correlations))


def cost_metrics(
    representations: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    values = representations.double().cpu()
    return (
        values.sum(dim=0),
        (values > 0.0).sum(dim=0),
        int((values > 0.0).sum().item()),
    )


def finalize_cost(
    total: torch.Tensor,
    frequency: torch.Tensor,
    *,
    rows: int,
    nonzeros: int,
) -> dict[str, float]:
    mean = total / rows
    return {
        'mean_nonzero': nonzeros / rows,
        'flops': float(torch.square(mean).sum().item()),
        'max_df': float(frequency.max().item() / rows),
    }


@torch.no_grad()
def evaluate_reconstruction(
    model: SAESplade,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    weighted: dict[str, float] = {}
    tokens = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenize(
            tokenizer,
            batch,
            device=device,
            max_length=max_length,
        )
        with autocast_context(device):
            hidden = model.backbone(
                **model_inputs(model.backbone, encoded)
            ).last_hidden_state
            active = hidden[encoded['attention_mask'].bool()]
            _, _, metrics = model.sae.reconstruction_losses(active)
        count = len(active)
        tokens += count
        for name, value in metrics.items():
            weighted[name] = weighted.get(name, 0.0) + value * count
    return {name: value / tokens for name, value in weighted.items()}


@torch.no_grad()
def evaluate_ir(
    model: StandardSplade | SAESplade,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    query_max_length: int,
    document_max_length: int,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    all_student = []
    all_teacher = []
    query_total = torch.zeros(model.dimension, dtype=torch.float64)
    query_frequency = torch.zeros(model.dimension, dtype=torch.int64)
    document_total = torch.zeros(model.dimension, dtype=torch.float64)
    document_frequency = torch.zeros(model.dimension, dtype=torch.int64)
    query_nonzeros = 0
    document_nonzeros = 0
    query_rows = 0
    document_rows = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        with autocast_context(device):
            queries = encode_texts(
                model,
                tokenizer,
                [row['query'] for row in batch],
                device=device,
                max_length=query_max_length,
            )
            documents = encode_texts(
                model,
                tokenizer,
                [
                    text
                    for row in batch
                    for text in (row['pos'], *row['negs'][:8])
                ],
                device=device,
                max_length=document_max_length,
            ).reshape(len(batch), 9, -1)
            student = torch.einsum('bv,bcv->bc', queries, documents)
        teacher = torch.tensor([
            [row['pos_score'], *row['neg_scores'][:8]]
            for row in batch
        ])
        all_student.append(student.float().cpu())
        all_teacher.append(teacher.float())
        q_total, q_frequency, q_nonzeros = cost_metrics(queries)
        docs = documents.reshape(-1, documents.shape[-1])
        d_total, d_frequency, d_nonzeros = cost_metrics(docs)
        query_total += q_total
        query_frequency += q_frequency
        document_total += d_total
        document_frequency += d_frequency
        query_nonzeros += q_nonzeros
        document_nonzeros += d_nonzeros
        query_rows += len(queries)
        document_rows += len(docs)
    student = torch.cat(all_student)
    teacher = torch.cat(all_teacher)
    kl, margin = distillation_losses(student, teacher)
    student_pairs = student[:, :1] > student[:, 1:]
    teacher_pairs = teacher[:, :1] > teacher[:, 1:]
    return {
        'kl': float(kl.item()),
        'margin_mse': float(margin.item()),
        'positive_top1': float((student.argmax(dim=1) == 0).float().mean()),
        'teacher_top1_agreement': float(
            (student.argmax(dim=1) == teacher.argmax(dim=1)).float().mean()
        ),
        'pairwise_agreement': float(
            (student_pairs == teacher_pairs).float().mean()
        ),
        'row_spearman': row_spearman(student.numpy(), teacher.numpy()),
        'query_cost': finalize_cost(
            query_total,
            query_frequency,
            rows=query_rows,
            nonzeros=query_nonzeros,
        ),
        'document_cost': finalize_cost(
            document_total,
            document_frequency,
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
) -> dict[str, Any]:
    checks = {
        'teacher_fit_improves': (
            final['kl'] <= baseline['kl'] * 0.95
            or final['margin_mse'] <= baseline['margin_mse'] * 0.95
        ),
        'positive_top1_safe': (
            final['positive_top1'] >= baseline['positive_top1'] - 0.005
        ),
        'pairwise_safe': (
            final['pairwise_agreement']
            >= baseline['pairwise_agreement'] - 0.005
        ),
        'query_not_collapsed': final['query_cost']['mean_nonzero'] >= 4.0,
        'document_not_collapsed': (
            final['document_cost']['mean_nonzero'] >= 16.0
        ),
        'finite': bool(final['finite']),
    }
    return {'checks': checks, 'pass': all(checks.values())}


def paired_gate(branches: Mapping[str, Any]) -> dict[str, Any]:
    standard = branches['standard_splade']['evaluations'][-1]['metrics']
    sae = branches['sae_splade']['evaluations'][-1]['metrics']
    ratios = {
        f'{side}_{metric}': (
            sae[side][metric] / max(standard[side][metric], 1.0e-12)
        )
        for side in ('query_cost', 'document_cost')
        for metric in ('mean_nonzero', 'flops', 'max_df')
    }
    checks = {
        'standard_branch_pass': branches['standard_splade']['gate']['pass'],
        'sae_branch_pass': branches['sae_splade']['gate']['pass'],
        'sae_teacher_fit_advantage': (
            sae['kl'] <= standard['kl']
            or sae['margin_mse'] <= standard['margin_mse']
        ),
        'sae_positive_top1_safe': (
            sae['positive_top1'] >= standard['positive_top1'] - 0.005
        ),
        'sae_pairwise_safe': (
            sae['pairwise_agreement']
            >= standard['pairwise_agreement'] - 0.005
        ),
        'sae_document_cost_safe': all(
            ratios[f'document_cost_{metric}'] <= 1.15
            for metric in ('mean_nonzero', 'flops', 'max_df')
        ),
        'finite': bool(sae['finite'] and standard['finite']),
    }
    return {
        'checks': checks,
        'cost_ratios': ratios,
        'authorize_native_fiqa': all(checks.values()),
    }


def train_sae_stage(
    model: SAESplade,
    tokenizer: Any,
    texts: Sequence[str],
    validation_texts: Sequence[str],
    schedule: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    task: Any | None,
) -> dict[str, Any]:
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(False)
    baseline = evaluate_reconstruction(
        model,
        tokenizer,
        validation_texts,
        device=device,
        max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    optimizer = torch.optim.AdamW(
        model.sae.parameters(),
        lr=args.sae_learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_scale(
            max(step, 1),
            steps=args.sae_steps,
            warmup=args.warmup_steps,
        ),
    )
    model.train()
    for step in range(1, args.sae_steps + 1):
        batch = [texts[int(index)] for index in schedule[step - 1]]
        encoded = tokenize(
            tokenizer,
            batch,
            device=device,
            max_length=args.document_max_length,
        )
        with torch.no_grad(), autocast_context(device):
            hidden = model.backbone(
                **model_inputs(model.backbone, encoded)
            ).last_hidden_state
            hidden = hidden[encoded['attention_mask'].bool()]
        with autocast_context(device):
            reconstruction, auxiliary, metrics = (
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
            logger.report_scalar('sae_stage', 'loss', float(loss.detach()), step)
            logger.report_scalar(
                'sae_stage',
                'reconstruction_mse',
                metrics['reconstruction_mse'],
                step,
            )
        if step == 1 or step % 20 == 0 or step == args.sae_steps:
            log(
                f"sae_step={step} reconstruction="
                f"{metrics['reconstruction_mse']:.6f} "
                f"active={metrics['active_per_token']:.3f}"
            )
    final = evaluate_reconstruction(
        model,
        tokenizer,
        validation_texts,
        device=device,
        max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(True)
    return {
        'baseline': baseline,
        'final': final,
        'reconstruction_improves': (
            final['reconstruction_mse'] < baseline['reconstruction_mse']
        ),
    }


def train_ir_branch(
    name: str,
    model: StandardSplade | SAESplade,
    tokenizer: Any,
    training_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
    schedule: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    task: Any | None,
) -> dict[str, Any]:
    baseline = evaluate_ir(
        model,
        tokenizer,
        validation_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    evaluations = [{'step': 0, 'metrics': baseline}]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.ir_learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_scale(
            max(step, 1),
            steps=args.ir_steps,
            warmup=args.warmup_steps,
        ),
    )
    model.train()
    for step in range(1, args.ir_steps + 1):
        batch = [training_rows[int(index)] for index in schedule[step - 1]]
        with autocast_context(device):
            queries = encode_texts(
                model,
                tokenizer,
                [row['query'] for row in batch],
                device=device,
                max_length=args.query_max_length,
            )
            documents = encode_texts(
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
            kl, margin = distillation_losses(student, teacher)
            query_weight = flops_weight(
                step,
                target=args.lambda_query,
                ramp_steps=args.flops_ramp_steps,
            )
            document_weight = flops_weight(
                step,
                target=args.lambda_document,
                ramp_steps=args.flops_ramp_steps,
            )
            loss = (
                kl
                + args.margin_weight * margin
                + query_weight * flops_loss(queries)
                + document_weight * flops_loss(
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
            logger.report_scalar(name, 'margin_mse', float(margin.detach()), step)
        if step == 1 or step % 20 == 0 or step == args.ir_steps:
            log(
                f'branch={name} step={step} loss={float(loss.detach()):.6f} '
                f'kl={float(kl.detach()):.6f} '
                f'margin={float(margin.detach()):.6f}'
            )
    final = evaluate_ir(
        model,
        tokenizer,
        validation_rows,
        device=device,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.eval_batch_size,
    )
    evaluations.append({'step': args.ir_steps, 'metrics': final})
    return {
        'evaluations': evaluations,
        'gate': branch_gate(baseline, final),
    }


def build_standard_model(
    model_path: Path,
    device: torch.device,
) -> StandardSplade:
    from transformers import AutoModelForMaskedLM

    model = AutoModelForMaskedLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    return StandardSplade(model).to(device)


def build_sae_model(
    model_path: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> SAESplade:
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    hidden_size = int(backbone.config.hidden_size)
    sae = TopKSAE(
        hidden_size=hidden_size,
        width=args.sae_width,
        topk=args.sae_topk,
        aux_topk=args.sae_aux_topk,
        dead_token_threshold=args.sae_dead_token_threshold,
    )
    return SAESplade(backbone, sae).to(device)


def save_checkpoint(
    path: Path,
    model: StandardSplade | SAESplade,
    *,
    stage: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'schema': SCHEMA,
            'stage': stage,
            'state_dict': {
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            },
        },
        path,
    )


def render(payload: Mapping[str, Any]) -> str:
    decision = (
        'PASS' if payload['gate']['authorize_native_fiqa'] else 'STOP'
    )
    lines = [
        '# M1901 Paired SAE-SPLADE Canary',
        '',
        f'Decision: **{decision}**',
        '',
    ]
    stage = payload['branches']['sae_splade']['sae_stage']
    lines.extend([
        '## SAE Reconstruction',
        '',
        '| Surface | Reconstruction MSE | Active/token | Dead ratio |',
        '| --- | ---: | ---: | ---: |',
        (
            f"| initial | {stage['baseline']['reconstruction_mse']:.6f} | "
            f"{stage['baseline']['active_per_token']:.3f} | "
            f"{stage['baseline']['dead_ratio']:.6f} |"
        ),
        (
            f"| trained | {stage['final']['reconstruction_mse']:.6f} | "
            f"{stage['final']['active_per_token']:.3f} | "
            f"{stage['final']['dead_ratio']:.6f} |"
        ),
        '',
        '## Paired Heldout IR',
        '',
        '| Branch | Step | KL | Margin MSE | Pos top1 | Pairwise | D nnz | D maxDF |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name in BRANCHES:
        branch = payload['branches'][name]
        for evaluation in branch['evaluations']:
            metrics = evaluation['metrics']
            lines.append(
                f"| {name} | {evaluation['step']} | {metrics['kl']:.6f} | "
                f"{metrics['margin_mse']:.6f} | "
                f"{metrics['positive_top1']:.6f} | "
                f"{metrics['pairwise_agreement']:.6f} | "
                f"{metrics['document_cost']['mean_nonzero']:.1f} | "
                f"{metrics['document_cost']['max_df']:.6f} |"
            )
    lines.extend(['', '## Gate', ''])
    for name, passed in payload['gate']['checks'].items():
        lines.append(f"- `{name}`: `{'pass' if passed else 'fail'}`")
    lines.append('')
    return '\n'.join(lines)


def validate_locked_config(args: argparse.Namespace) -> None:
    if args.smoke:
        return
    expected = {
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
        name: (getattr(args, name), value)
        for name, value in expected.items()
        if getattr(args, name) != value
    }
    if mismatches:
        raise ValueError(f'M1901 locked config mismatch: {mismatches}')


def main() -> None:
    args = parse_args()
    validate_locked_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    task = init_clearml(args)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    training_rows = load_rows(args.train_data, args.train_rows)
    validation_rows = load_rows(args.validation_data, args.validation_rows)
    training_documents = document_pool(training_rows)
    validation_documents = document_pool(validation_rows[:16])
    ir_schedule = paired_schedule(
        rows=len(training_rows),
        steps=args.ir_steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    sae_schedule = paired_schedule(
        rows=len(training_documents),
        steps=args.sae_steps,
        batch_size=args.batch_size,
        seed=args.seed + 1,
    )
    branches: dict[str, Any] = {}

    torch.manual_seed(args.seed)
    standard = build_standard_model(args.model_path, device)
    branches['standard_splade'] = train_ir_branch(
        'standard_splade',
        standard,
        tokenizer,
        training_rows,
        validation_rows,
        ir_schedule,
        args=args,
        device=device,
        task=task,
    )
    save_checkpoint(
        args.output_dir / 'standard_splade_final.pt',
        standard,
        stage='ir_final',
    )
    del standard
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    torch.manual_seed(args.seed)
    sae_model = build_sae_model(args.model_path, device, args)
    sae_stage = train_sae_stage(
        sae_model,
        tokenizer,
        training_documents,
        validation_documents,
        sae_schedule,
        args=args,
        device=device,
        task=task,
    )
    save_checkpoint(
        args.output_dir / 'sae_stage1.pt',
        sae_model,
        stage='sae_reconstruction',
    )
    branches['sae_splade'] = train_ir_branch(
        'sae_splade',
        sae_model,
        tokenizer,
        training_rows,
        validation_rows,
        ir_schedule,
        args=args,
        device=device,
        task=task,
    )
    branches['sae_splade']['sae_stage'] = sae_stage
    save_checkpoint(
        args.output_dir / 'sae_splade_final.pt',
        sae_model,
        stage='ir_final',
    )

    payload: dict[str, Any] = {
        'schema': SCHEMA,
        'config': {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            'teacher_candidates': 9,
            'paper_mechanism_revision': OFFICIAL_COMMIT,
            'claim_level': 'mechanism_canary',
            'schedule_semantics': 'paper_absolute_flops_ramp',
        },
        'branches': branches,
    }
    payload['gate'] = paired_gate(branches)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1901_summary', payload)
        task.close()
    log(
        'decision='
        f"{'authorize_native_fiqa' if payload['gate']['authorize_native_fiqa'] else 'stop'}"
    )


if __name__ == '__main__':
    main()
