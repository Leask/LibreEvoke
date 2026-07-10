#!/usr/bin/env python3
"""Train the M1530B shared low-rank URSI basis adapter."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader

import train_m1530_retrieval_ursi_head as base


SCHEMA = 'm1530b_shared_basis_adapter_v1'
HARD_SOFT_SCHEMA = 'm1530c_hard_soft_adapter_v1'
IDENTITY_TOLERANCE = 1.0e-6


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    max_steps: int
    train_limit: int
    validation_limit: int
    batch_size: int
    grad_accum: int
    learning_rate: float
    weight_decay: float
    max_length: int
    n_negs: int
    token_k: int
    query_k: int
    document_k: int
    eval_every: int
    logging_every: int
    initial_score_scale: float
    gradient_clip: float
    adapter_rank: int
    hard_top1_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--codebook', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--reference-summary', type=Path, required=True)
    parser.add_argument('--identity-reference-summary', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1530)
    parser.add_argument('--max-steps', type=int, default=800)
    parser.add_argument('--train-limit', type=int, default=256)
    parser.add_argument('--validation-limit', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-length', type=int, default=192)
    parser.add_argument('--n-negs', type=int, default=8)
    parser.add_argument('--token-k', type=int, default=8)
    parser.add_argument('--query-k', type=int, default=24)
    parser.add_argument('--document-k', type=int, default=96)
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--logging-every', type=int, default=10)
    parser.add_argument('--initial-score-scale', type=float, default=10.0)
    parser.add_argument('--gradient-clip', type=float, default=1.0)
    parser.add_argument('--adapter-rank', type=int, default=8)
    parser.add_argument('--hard-top1-weight', type=float, default=0.0)
    parser.add_argument('--clearml-project', default='II42/M1530')
    parser.add_argument('--clearml-task', default='m1530b-rank8')
    parser.add_argument(
        '--clearml-api-host',
        default='http://100.116.110.26:8008',
    )
    parser.add_argument(
        '--clearml-web-host',
        default='http://100.116.110.26:8080',
    )
    parser.add_argument(
        '--clearml-files-host',
        default='http://100.116.110.26:8081',
    )
    return parser.parse_args()


class SharedBasisConceptModel(nn.Module):
    """Frozen centroids with one shared low-rank hidden-space adapter."""

    def __init__(
        self,
        backbone: nn.Module,
        codebook: dict[str, Any],
        *,
        token_k: int,
        query_k: int,
        document_k: int,
        initial_score_scale: float,
        adapter_rank: int,
    ) -> None:
        super().__init__()
        centroids = codebook['fine_centroids'].float()
        if centroids.ndim != 2:
            raise ValueError('codebook fine centroids must be a matrix')
        hidden_size = int(centroids.shape[1])
        if adapter_rank <= 0 or adapter_rank > hidden_size:
            raise ValueError('adapter rank must be in [1, hidden_size]')
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
        self.token_k = token_k
        self.query_k = query_k
        self.document_k = document_k
        self.vocabulary_size = int(centroids.shape[0])
        self.adapter_rank = adapter_rank
        self.adapter_down = nn.Linear(
            hidden_size,
            adapter_rank,
            bias=False,
        )
        self.adapter_up = nn.Linear(
            adapter_rank,
            hidden_size,
            bias=False,
        )
        self.projection = nn.Linear(
            hidden_size,
            self.vocabulary_size,
            bias=True,
        )
        nn.init.normal_(
            self.adapter_down.weight,
            mean=0.0,
            std=1.0 / math.sqrt(hidden_size),
        )
        nn.init.zeros_(self.adapter_up.weight)
        with torch.no_grad():
            self.projection.weight.copy_(centroids)
            self.projection.bias.zero_()
        for parameter in self.projection.parameters():
            parameter.requires_grad_(False)
        self.score_log_scale = nn.Parameter(
            torch.tensor(math.log(initial_score_scale))
        )
        self.register_buffer('background_mean', codebook['mean'].float())
        self.register_buffer(
            'background_components',
            codebook['background_components'].float(),
        )
        self.register_buffer(
            'common_token_ids',
            torch.tensor(codebook['common_token_ids'], dtype=torch.long),
        )
        self.background_energy_threshold = float(
            codebook['background_energy_threshold']
        )

    def train(self, mode: bool = True) -> SharedBasisConceptModel:
        super().train(mode)
        self.backbone.eval()
        return self

    def encode(
        self,
        tokens: dict[str, torch.Tensor],
        *,
        kind: str,
    ) -> torch.Tensor:
        if kind not in {'query', 'document'}:
            raise ValueError(f'unsupported representation kind: {kind}')
        special = tokens['special_tokens_mask'].bool()
        model_tokens = {
            key: value
            for key, value in tokens.items()
            if key != 'special_tokens_mask'
        }
        with torch.no_grad():
            hidden = self.backbone(**model_tokens).last_hidden_state
        normalized, energy = base.residualize(
            hidden,
            self.background_mean,
            self.background_components,
        )
        valid = model_tokens['attention_mask'].bool() & ~special
        valid &= energy > self.background_energy_threshold
        if self.common_token_ids.numel():
            valid &= ~torch.isin(
                model_tokens['input_ids'],
                self.common_token_ids,
            )
        residual = self.adapter_up(self.adapter_down(normalized))
        adapted = normalized + residual
        source_norm = torch.linalg.vector_norm(
            normalized,
            dim=-1,
            keepdim=True,
        ).detach()
        adapted_norm = torch.linalg.vector_norm(
            adapted,
            dim=-1,
            keepdim=True,
        ).clamp_min(1.0e-8)
        adapted = adapted * (source_norm / adapted_norm)
        raw = self.projection(adapted)
        raw = raw.masked_fill(~valid.unsqueeze(-1), -1.0e4)
        activation = torch.log1p(functional.relu(raw))
        activation = activation * energy.unsqueeze(-1)
        token_k = min(self.token_k, self.vocabulary_size)
        values, concept_ids = torch.topk(activation, token_k, dim=-1)
        pooled = base.aggregate_token_concepts(
            values,
            concept_ids,
            self.vocabulary_size,
        )
        active_k = self.query_k if kind == 'query' else self.document_k
        return base.top_k_representation(pooled, active_k)

    def score(
        self,
        query: torch.Tensor,
        documents: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.score_log_scale.clamp(-4.0, 6.0).exp()
        return torch.einsum('bv,bnv->bn', query, documents) * scale


def identity_check(
    current: dict[str, float | int],
    reference: dict[str, float | int],
) -> dict[str, Any]:
    ignored = {'rows', 'unique_documents'}
    differences: dict[str, float] = {}
    missing = []
    for key, expected in reference.items():
        if key in ignored:
            continue
        if key not in current:
            missing.append(key)
            continue
        observed = current[key]
        if isinstance(expected, bool):
            difference = 0.0 if bool(observed) is expected else 1.0
        else:
            difference = abs(float(observed) - float(expected))
        differences[key] = difference
    maximum = max(differences.values(), default=0.0)
    return {
        'passed': not missing and maximum <= IDENTITY_TOLERANCE,
        'tolerance': IDENTITY_TOLERANCE,
        'maximum_difference': maximum,
        'missing_metrics': missing,
        'differences': differences,
    }


def reference_frontier(
    reference_summary: dict[str, Any],
) -> list[dict[str, float | int]]:
    by_step = {
        int(row['optimizer_step']): row
        for row in reference_summary['evaluation_history']
    }
    missing = sorted({250, 300} - set(by_step))
    if missing:
        raise ValueError(f'reference summary missing steps: {missing}')
    return [by_step[250], by_step[300]]


def dominates_frontier(
    metrics: dict[str, float | int],
    frontier: list[dict[str, float | int]],
) -> bool:
    for point in frontier:
        weak = (
            float(metrics['kl']) <= float(point['kl'])
            and float(metrics['teacher_top1_agreement'])
            >= float(point['teacher_top1_agreement'])
            and float(metrics['teacher_pair_order_agreement'])
            >= float(point['teacher_pair_order_agreement'])
        )
        strict = (
            float(metrics['kl']) < float(point['kl'])
            or float(metrics['teacher_top1_agreement'])
            > float(point['teacher_top1_agreement'])
            or float(metrics['teacher_pair_order_agreement'])
            > float(point['teacher_pair_order_agreement'])
        )
        if weak and strict:
            return True
    return False


def distillation_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    hard_top1_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    soft_kl = base.teacher_kl(student, teacher)
    hard_top1 = functional.cross_entropy(
        student,
        teacher.argmax(dim=-1),
    )
    total = soft_kl + hard_top1_weight * hard_top1
    return total, {
        'soft_kl': float(soft_kl.detach().item()),
        'hard_top1_ce': float(hard_top1.detach().item()),
    }


def schema_for(config: ExperimentConfig) -> str:
    if config.hard_top1_weight > 0.0:
        return HARD_SOFT_SCHEMA
    return SCHEMA


def save_checkpoint(
    model: SharedBasisConceptModel,
    path: Path,
    *,
    step: int,
    metrics: dict[str, float | int],
    config: ExperimentConfig,
) -> None:
    state = {
        'schema': schema_for(config),
        'optimizer_step': step,
        'config': asdict(config),
        'metrics': metrics,
        'adapter_down': model.adapter_down.weight.detach().half().cpu(),
        'adapter_up': model.adapter_up.weight.detach().half().cpu(),
        'score_log_scale': model.score_log_scale.detach().cpu(),
    }
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def valid_metrics(metrics: dict[str, float | int]) -> bool:
    return bool(
        metrics['impacts_finite']
        and metrics['impacts_non_negative']
        and metrics['scores_finite']
    )


def write_invalid_summary(
    output_dir: Path,
    *,
    config: ExperimentConfig,
    initial: dict[str, float | int],
    identity: dict[str, Any],
    clearml_task: Any,
) -> None:
    summary = {
        'schema': schema_for(config),
        'decision': 'invalid_identity',
        'config': asdict(config),
        'initial_metrics': initial,
        'identity_check': identity,
        'clearml_task_id': clearml_task.id,
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        seed=args.seed,
        max_steps=args.max_steps,
        train_limit=args.train_limit,
        validation_limit=args.validation_limit,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        n_negs=args.n_negs,
        token_k=args.token_k,
        query_k=args.query_k,
        document_k=args.document_k,
        eval_every=args.eval_every,
        logging_every=args.logging_every,
        initial_score_scale=args.initial_score_scale,
        gradient_clip=args.gradient_clip,
        adapter_rank=args.adapter_rank,
        hard_top1_weight=args.hard_top1_weight,
    )
    base.validate_config(config)
    if config.adapter_rank <= 0:
        raise ValueError('adapter rank must be positive')
    if config.hard_top1_weight < 0.0:
        raise ValueError('hard top1 weight must be non-negative')
    base.seed_everything(config.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('M1530B requires CUDA')
    device = torch.device(args.device)
    clearml_task = base.initialize_clearml(args, config)
    if clearml_task is None:
        raise RuntimeError('M1530B requires ClearML')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'config.json').write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path),
        local_files_only=True,
    )
    backbone = AutoModel.from_pretrained(
        str(args.model_path),
        local_files_only=True,
        dtype=torch.bfloat16 if device.type == 'cuda' else torch.float32,
    ).to(device)
    codebook = torch.load(
        args.codebook,
        map_location='cpu',
        weights_only=False,
    )
    model = SharedBasisConceptModel(
        backbone,
        codebook,
        token_k=config.token_k,
        query_k=config.query_k,
        document_k=config.document_k,
        initial_score_scale=config.initial_score_scale,
        adapter_rank=config.adapter_rank,
    ).to(device)
    training = base.TeacherDataset(
        args.train_data,
        config.n_negs,
        config.train_limit,
    )
    validation = base.TeacherDataset(
        args.validation_data,
        config.n_negs,
        config.validation_limit,
    )
    reference_summary = json.loads(args.reference_summary.read_text())
    identity_reference_path = (
        args.identity_reference_summary or args.reference_summary
    )
    identity_reference = json.loads(identity_reference_path.read_text())
    reference_initial = identity_reference['initial_metrics']
    frontier = reference_frontier(reference_summary)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        training,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=lambda rows: rows,
        generator=generator,
        num_workers=0,
    )
    logger = base.MetricsLogger(
        args.output_dir / 'metrics.jsonl',
        clearml_task,
    )
    initial = base.evaluate(
        model,
        tokenizer,
        validation.rows,
        config=config,
        device=device,
    )
    identity = identity_check(initial, reference_initial)
    logger.write({'kind': 'evaluation', 'optimizer_step': 0, **initial})
    if not identity['passed']:
        write_invalid_summary(
            args.output_dir,
            config=config,
            initial=initial,
            identity=identity,
            clearml_task=clearml_task,
        )
        clearml_task.close()
        raise RuntimeError('M1530B step-0 identity check failed')
    save_checkpoint(
        model,
        args.output_dir / 'checkpoint-initial.pt',
        step=0,
        metrics=initial,
        config=config,
    )

    optimizer.zero_grad(set_to_none=True)
    optimizer_step = 0
    micro_step = 0
    epoch = 0
    started = time.monotonic()
    diagnostic_step = 0
    diagnostic_metrics = initial
    diagnostic_kl = float(initial['kl'])
    selected_step: int | None = None
    selected_metrics: dict[str, float | int] | None = None
    selected_kl = float('inf')
    frontier_step: int | None = None
    frontier_metrics: dict[str, float | int] | None = None
    frontier_kl = float('inf')
    history = [{'optimizer_step': 0, **initial}]
    while optimizer_step < config.max_steps:
        model.train()
        for batch in loader:
            student, teacher, _query, _document = base.forward_batch(
                model,
                tokenizer,
                batch,
                max_length=config.max_length,
                device=device,
            )
            loss, loss_metrics = distillation_loss(
                student,
                teacher,
                config.hard_top1_weight,
            )
            (loss / config.grad_accum).backward()
            micro_step += 1
            if micro_step % config.grad_accum:
                continue
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainable,
                config.gradient_clip,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            if (
                optimizer_step % config.logging_every == 0
                or optimizer_step == 1
            ):
                logger.write(
                    {
                        'kind': 'training',
                        'optimizer_step': optimizer_step,
                        'epoch': epoch,
                        'loss': float(loss.detach().item()),
                        'gradient_norm': float(gradient_norm),
                        'elapsed_seconds': time.monotonic() - started,
                        **loss_metrics,
                    }
                )
            if (
                optimizer_step % config.eval_every == 0
                or optimizer_step == config.max_steps
            ):
                metrics = base.evaluate(
                    model,
                    tokenizer,
                    validation.rows,
                    config=config,
                    device=device,
                )
                history.append({'optimizer_step': optimizer_step, **metrics})
                logger.write(
                    {
                        'kind': 'evaluation',
                        'optimizer_step': optimizer_step,
                        **metrics,
                    }
                )
                healthy = (
                    base.integrity_passes(metrics, initial)
                    and valid_metrics(metrics)
                )
                if healthy and float(metrics['kl']) < diagnostic_kl:
                    diagnostic_kl = float(metrics['kl'])
                    diagnostic_step = optimizer_step
                    diagnostic_metrics = metrics
                    save_checkpoint(
                        model,
                        args.output_dir / 'checkpoint-diagnostic.pt',
                        step=optimizer_step,
                        metrics=metrics,
                        config=config,
                    )
                checks = base.promotion_gate(metrics, initial)
                if all(checks.values()) and float(metrics['kl']) < selected_kl:
                    selected_kl = float(metrics['kl'])
                    selected_step = optimizer_step
                    selected_metrics = metrics
                    save_checkpoint(
                        model,
                        args.output_dir / 'checkpoint-selected.pt',
                        step=optimizer_step,
                        metrics=metrics,
                        config=config,
                    )
                if (
                    healthy
                    and dominates_frontier(metrics, frontier)
                    and float(metrics['kl']) < frontier_kl
                ):
                    frontier_kl = float(metrics['kl'])
                    frontier_step = optimizer_step
                    frontier_metrics = metrics
                    save_checkpoint(
                        model,
                        args.output_dir / 'checkpoint-frontier.pt',
                        step=optimizer_step,
                        metrics=metrics,
                        config=config,
                    )
                model.train()
            if optimizer_step >= config.max_steps:
                break
        epoch += 1

    if selected_metrics is not None:
        decision = 'pass'
    elif (
        config.hard_top1_weight == 0.0
        and frontier_metrics is not None
    ):
        decision = 'frontier_dominance'
    else:
        decision = 'fail'
    decision_metrics = selected_metrics or diagnostic_metrics
    summary = {
        'schema': schema_for(config),
        'decision': decision,
        'config': asdict(config),
        'train_rows': len(training),
        'validation_rows': len(validation),
        'trainable_parameters': sum(
            parameter.numel() for parameter in trainable
        ),
        'elapsed_seconds': time.monotonic() - started,
        'identity_check': identity,
        'initial_metrics': initial,
        'reference_frontier': frontier,
        'diagnostic_best_step': diagnostic_step,
        'diagnostic_best_metrics': diagnostic_metrics,
        'frontier_step': frontier_step,
        'frontier_metrics': frontier_metrics,
        'selected_step': selected_step,
        'selected_metrics': selected_metrics,
        'promotion_checks': base.promotion_gate(
            decision_metrics,
            initial,
        ),
        'evaluation_history': history,
        'artifacts': {
            'trainer_source': base.file_signature(Path(__file__)),
            'base_trainer_source': base.file_signature(Path(base.__file__)),
            'model_config': base.file_signature(
                args.model_path / 'config.json'
            ),
            'codebook': base.file_signature(args.codebook),
            'train_data': base.file_signature(args.train_data),
            'validation_data': base.file_signature(args.validation_data),
            'reference_summary': base.file_signature(args.reference_summary),
            'identity_reference_summary': base.file_signature(
                identity_reference_path
            ),
        },
        'clearml_task_id': clearml_task.id,
        'runtime': {
            'container_image': os.environ.get('M1530_CONTAINER_IMAGE'),
            'python': sys.version,
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'transformers': importlib.metadata.version('transformers'),
            'clearml': importlib.metadata.version('clearml'),
        },
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    clearml_task.close()


if __name__ == '__main__':
    main()
