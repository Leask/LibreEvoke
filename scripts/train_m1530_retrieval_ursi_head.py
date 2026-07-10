#!/usr/bin/env python3
"""Train the bounded M1530A retrieval-supervised URSI concept head."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.utils.data import DataLoader, Dataset


SCHEMA = 'm1530a_retrieval_ursi_head_v1'


@dataclass(frozen=True)
class TrainingConfig:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--codebook', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1530)
    parser.add_argument('--max-steps', type=int, default=200)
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
    parser.add_argument('--clearml-project', default='ii42/M1530')
    parser.add_argument('--clearml-task', default='m1530a-head-capacity')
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


class TeacherDataset(Dataset):
    """Pinned listwise rows with frozen teacher scores."""

    def __init__(self, path: Path, n_negs: int, limit: int) -> None:
        self.rows: list[dict[str, Any]] = []
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if limit > 0 and len(self.rows) >= limit:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                negatives = list(row.get('negs') or [])
                negative_scores = list(row.get('neg_scores') or [])
                if len(negatives) < n_negs or len(negative_scores) < n_negs:
                    continue
                query = str(row.get('query') or '').strip()
                positive = str(row.get('pos') or '').strip()
                if not query or not positive:
                    continue
                self.rows.append(
                    {
                        'query': query,
                        'documents': [positive, *negatives[:n_negs]],
                        'teacher_scores': [
                            float(row['pos_score']),
                            *(
                                float(value)
                                for value in negative_scores[:n_negs]
                            ),
                        ],
                    }
                )
        if not self.rows:
            raise ValueError(f'{path}: no complete teacher rows')

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def residualize(
    hidden: torch.Tensor,
    mean: torch.Tensor,
    components: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    centered = hidden.float() - mean
    original_norm = torch.linalg.vector_norm(centered, dim=-1)
    if components.numel():
        centered = centered - (centered @ components) @ components.T
    residual_norm = torch.linalg.vector_norm(centered, dim=-1)
    energy = residual_norm / original_norm.clamp_min(1.0e-8)
    return functional.normalize(centered, dim=-1), energy


def aggregate_token_concepts(
    activations: torch.Tensor,
    concept_ids: torch.Tensor,
    vocabulary_size: int,
) -> torch.Tensor:
    batch_size = activations.shape[0]
    output = torch.zeros(
        (batch_size, vocabulary_size),
        dtype=activations.dtype,
        device=activations.device,
    )
    return output.scatter_reduce(
        1,
        concept_ids.flatten(1),
        activations.flatten(1),
        reduce='amax',
        include_self=True,
    )


def top_k_representation(
    representation: torch.Tensor,
    active_k: int,
) -> torch.Tensor:
    if active_k <= 0:
        raise ValueError('active_k must be positive')
    if active_k >= representation.shape[-1]:
        return representation
    values, indices = torch.topk(representation, active_k, dim=-1)
    output = torch.zeros_like(representation)
    return output.scatter(1, indices, values)


class RetrievalConceptModel(nn.Module):
    """Frozen retrieval backbone with a trainable shared posting head."""

    def __init__(
        self,
        backbone: nn.Module,
        codebook: dict[str, Any],
        *,
        token_k: int,
        query_k: int,
        document_k: int,
        initial_score_scale: float,
    ) -> None:
        super().__init__()
        centroids = codebook['fine_centroids'].float()
        if centroids.ndim != 2:
            raise ValueError('codebook fine centroids must be a matrix')
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
        self.token_k = token_k
        self.query_k = query_k
        self.document_k = document_k
        self.vocabulary_size = int(centroids.shape[0])
        self.projection = nn.Linear(
            int(centroids.shape[1]),
            self.vocabulary_size,
            bias=True,
        )
        with torch.no_grad():
            self.projection.weight.copy_(centroids)
            self.projection.bias.zero_()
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

    def train(self, mode: bool = True) -> RetrievalConceptModel:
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
        normalized, energy = residualize(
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
        raw = self.projection(normalized)
        raw = raw.masked_fill(~valid.unsqueeze(-1), -1.0e4)
        activation = torch.log1p(functional.relu(raw))
        activation = activation * energy.unsqueeze(-1)
        token_k = min(self.token_k, self.vocabulary_size)
        values, concept_ids = torch.topk(activation, token_k, dim=-1)
        pooled = aggregate_token_concepts(
            values,
            concept_ids,
            self.vocabulary_size,
        )
        if kind == 'query':
            return top_k_representation(pooled, self.query_k)
        return top_k_representation(pooled, self.document_k)

    def score(
        self,
        query: torch.Tensor,
        documents: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.score_log_scale.clamp(-4.0, 6.0).exp()
        return torch.einsum('bv,bnv->bn', query, documents) * scale


def tokenize(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_special_tokens_mask=True,
        return_tensors='pt',
    )
    return {key: value.to(device) for key, value in encoded.items()}


def forward_batch(
    model: RetrievalConceptModel,
    tokenizer: Any,
    batch: Sequence[dict[str, Any]],
    *,
    max_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    query_tokens = tokenize(
        tokenizer,
        [row['query'] for row in batch],
        max_length=max_length,
        device=device,
    )
    flat_documents = [
        document
        for row in batch
        for document in row['documents']
    ]
    document_tokens = tokenize(
        tokenizer,
        flat_documents,
        max_length=max_length,
        device=device,
    )
    query = model.encode(query_tokens, kind='query')
    document = model.encode(document_tokens, kind='document')
    document = document.view(len(batch), len(batch[0]['documents']), -1)
    scores = model.score(query, document)
    teacher = torch.tensor(
        [row['teacher_scores'] for row in batch],
        dtype=scores.dtype,
        device=device,
    )
    return scores, teacher, query, document


def teacher_kl(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    teacher_probability = functional.softmax(teacher, dim=-1)
    teacher_log_probability = functional.log_softmax(teacher, dim=-1)
    student_log_probability = functional.log_softmax(student, dim=-1)
    return (
        teacher_probability
        * (teacher_log_probability - student_log_probability)
    ).sum(dim=-1).mean()


def pair_order_agreement(
    student: torch.Tensor,
    teacher: torch.Tensor,
) -> float:
    student_margin = student[:, :1] - student[:, 1:]
    teacher_margin = teacher[:, :1] - teacher[:, 1:]
    comparable = teacher_margin != 0.0
    if not comparable.any():
        return 1.0
    agreement = torch.sign(student_margin) == torch.sign(teacher_margin)
    return float(agreement[comparable].float().mean().item())


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values), quantile * 100.0))


def exact_touch(
    query_dimensions: Sequence[Sequence[int]],
    document_dimensions: Sequence[Sequence[int]],
) -> tuple[float, float]:
    postings: dict[int, set[int]] = {}
    for document_id, dimensions in enumerate(document_dimensions):
        for concept_id in dimensions:
            postings.setdefault(int(concept_id), set()).add(document_id)
    ratios = []
    denominator = max(len(document_dimensions), 1)
    for dimensions in query_dimensions:
        touched: set[int] = set()
        for concept_id in dimensions:
            touched.update(postings.get(int(concept_id), ()))
        ratios.append(len(touched) / denominator)
    return float(np.mean(ratios)), percentile(ratios, 0.95)


def active_dimensions(representation: torch.Tensor) -> list[list[int]]:
    return [
        torch.nonzero(row > 0.0, as_tuple=False).squeeze(1).tolist()
        for row in representation
    ]


@torch.no_grad()
def evaluate(
    model: RetrievalConceptModel,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    config: TrainingConfig,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    students = []
    teachers = []
    query_dimensions: list[list[int]] = []
    document_by_text: dict[str, list[int]] = {}
    query_active = []
    document_active = []
    impacts_finite = True
    impacts_non_negative = True
    scores_finite = True
    for batch in batched(rows, config.batch_size):
        student, teacher, queries, documents = forward_batch(
            model,
            tokenizer,
            batch,
            max_length=config.max_length,
            device=device,
        )
        students.append(student.cpu())
        teachers.append(teacher.cpu())
        impacts_finite &= bool(
            torch.isfinite(queries).all()
            and torch.isfinite(documents).all()
        )
        impacts_non_negative &= bool(
            (queries >= 0.0).all() and (documents >= 0.0).all()
        )
        scores_finite &= bool(torch.isfinite(student).all())
        query_rows = active_dimensions(queries)
        document_rows = active_dimensions(documents.flatten(0, 1))
        query_dimensions.extend(query_rows)
        query_active.extend(len(value) for value in query_rows)
        document_active.extend(len(value) for value in document_rows)
        offset = 0
        for row in batch:
            for text in row['documents']:
                document_by_text.setdefault(text, document_rows[offset])
                offset += 1
    student = torch.cat(students)
    teacher = torch.cat(teachers)
    document_dimensions = list(document_by_text.values())
    document_frequency: Counter[int] = Counter()
    for dimensions in document_dimensions:
        document_frequency.update(set(dimensions))
    total_postings = sum(document_frequency.values())
    active_counts = sorted(document_frequency.values(), reverse=True)
    head_count = max(1, math.ceil(len(active_counts) * 0.01))
    touch_mean, touch_p95 = exact_touch(
        query_dimensions,
        document_dimensions,
    )
    return {
        'rows': len(rows),
        'unique_documents': len(document_dimensions),
        'kl': float(teacher_kl(student, teacher).item()),
        'teacher_top1_agreement': float(
            (student.argmax(-1) == teacher.argmax(-1)).float().mean().item()
        ),
        'teacher_pair_order_agreement': pair_order_agreement(
            student,
            teacher,
        ),
        'positive_top1_rate': float(
            (student.argmax(-1) == 0).float().mean().item()
        ),
        'teacher_positive_top1_rate': float(
            (teacher.argmax(-1) == 0).float().mean().item()
        ),
        'query_active_mean': float(np.mean(query_active)),
        'document_active_mean': float(np.mean(document_active)),
        'active_concepts': len(active_counts),
        'max_df_ratio': (
            active_counts[0] / max(len(document_dimensions), 1)
            if active_counts
            else 0.0
        ),
        'head_1pct_posting_share': (
            sum(active_counts[:head_count]) / max(total_postings, 1)
        ),
        'touch_mean': touch_mean,
        'touch_p95': touch_p95,
        'impacts_finite': impacts_finite,
        'impacts_non_negative': impacts_non_negative,
        'scores_finite': scores_finite,
        'score_scale': float(
            model.score_log_scale.detach().clamp(-4.0, 6.0).exp().item()
        ),
        'query_scale': 1.0,
        'document_scale': 1.0,
    }


def batched(
    rows: Sequence[dict[str, Any]],
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    for offset in range(0, len(rows), batch_size):
        yield list(rows[offset : offset + batch_size])


class MetricsLogger:
    def __init__(self, path: Path, clearml_task: Any | None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clearml_task = clearml_task

    def write(self, row: dict[str, Any]) -> None:
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        print(json.dumps(row, sort_keys=True), flush=True)
        if self.clearml_task is None:
            return
        logger = self.clearml_task.get_logger()
        iteration = int(row.get('optimizer_step', 0))
        title = str(row.get('kind', 'metrics'))
        for name, value in row.items():
            if isinstance(value, int | float) and name != 'optimizer_step':
                logger.report_scalar(
                    title=title,
                    series=name,
                    value=float(value),
                    iteration=iteration,
                )


def initialize_clearml(
    args: argparse.Namespace,
    config: TrainingConfig,
) -> Any | None:
    if not args.clearml_project:
        return None
    from clearml import Task

    os.environ['CLEARML_API_HOST'] = args.clearml_api_host
    os.environ['CLEARML_WEB_HOST'] = args.clearml_web_host
    os.environ['CLEARML_FILES_HOST'] = args.clearml_files_host
    Task.set_credentials(
        api_host=args.clearml_api_host,
        web_host=args.clearml_web_host,
        files_host=args.clearml_files_host,
        store_conf_file=False,
    )
    task = Task.init(
        project_name=args.clearml_project,
        task_name=args.clearml_task,
        reuse_last_task_id=False,
        auto_connect_frameworks=False,
    )
    task.connect(asdict(config), name='training')
    return task


def seed_everything(seed: int) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
        'sha256': digest.hexdigest(),
    }


def integrity_passes(
    metrics: dict[str, float | int],
    initial: dict[str, float | int],
) -> bool:
    touch_limit = max(0.30, 1.2 * float(initial['touch_mean']))
    df_limit = max(0.50, 1.2 * float(initial['max_df_ratio']))
    active_floor = 0.50 * int(initial['active_concepts'])
    return (
        float(metrics['touch_mean']) <= touch_limit
        and float(metrics['max_df_ratio']) <= df_limit
        and int(metrics['active_concepts']) >= active_floor
    )


def promotion_gate(
    selected: dict[str, float | int],
    initial: dict[str, float | int],
) -> dict[str, bool]:
    initial_kl = float(initial['kl'])
    top1_gain = float(selected['teacher_top1_agreement']) - float(
        initial['teacher_top1_agreement']
    )
    pair_gain = float(selected['teacher_pair_order_agreement']) - float(
        initial['teacher_pair_order_agreement']
    )
    return {
        'kl_reduction_10pct': (
            float(selected['kl']) <= 0.90 * initial_kl
        ),
        'ordering_improvement': (
            top1_gain >= 0.05
            or (
                pair_gain >= 0.03
                and float(selected['teacher_top1_agreement'])
                >= float(initial['teacher_top1_agreement'])
            )
        ),
        'integrity': integrity_passes(selected, initial),
        'non_negative_finite': bool(
            selected['impacts_finite']
            and selected['impacts_non_negative']
            and selected['scores_finite']
        ),
    }


def save_checkpoint(
    model: RetrievalConceptModel,
    path: Path,
    *,
    step: int,
    metrics: dict[str, float | int],
    config: TrainingConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        'schema': SCHEMA,
        'optimizer_step': step,
        'config': asdict(config),
        'metrics': metrics,
        'projection_weight': model.projection.weight.detach().half().cpu(),
        'projection_bias': model.projection.bias.detach().half().cpu(),
        'query_scale': torch.ones(()),
        'document_scale': torch.ones(()),
        'score_log_scale': model.score_log_scale.detach().cpu(),
    }
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def validate_config(config: TrainingConfig) -> None:
    positive = (
        config.max_steps,
        config.train_limit,
        config.validation_limit,
        config.batch_size,
        config.grad_accum,
        config.learning_rate,
        config.max_length,
        config.n_negs,
        config.token_k,
        config.query_k,
        config.document_k,
        config.eval_every,
        config.logging_every,
        config.initial_score_scale,
        config.gradient_clip,
    )
    if any(value <= 0 for value in positive):
        raise ValueError('all training settings must be positive')


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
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
    )
    validate_config(config)
    seed_everything(config.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('M1530A requires CUDA')
    device = torch.device(args.device)
    clearml_task = initialize_clearml(args, config)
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
    model = RetrievalConceptModel(
        backbone,
        codebook,
        token_k=config.token_k,
        query_k=config.query_k,
        document_k=config.document_k,
        initial_score_scale=config.initial_score_scale,
    ).to(device)
    training = TeacherDataset(
        args.train_data,
        config.n_negs,
        config.train_limit,
    )
    validation = TeacherDataset(
        args.validation_data,
        config.n_negs,
        config.validation_limit,
    )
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
    logger = MetricsLogger(args.output_dir / 'metrics.jsonl', clearml_task)
    initial = evaluate(
        model,
        tokenizer,
        validation.rows,
        config=config,
        device=device,
    )
    logger.write({'kind': 'evaluation', 'optimizer_step': 0, **initial})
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
    evaluation_history = [{'optimizer_step': 0, **initial}]
    while optimizer_step < config.max_steps:
        model.train()
        for batch in loader:
            student, teacher, _query, _document = forward_batch(
                model,
                tokenizer,
                batch,
                max_length=config.max_length,
                device=device,
            )
            loss = teacher_kl(student, teacher)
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
                    }
                )
            if (
                optimizer_step % config.eval_every == 0
                or optimizer_step == config.max_steps
            ):
                metrics = evaluate(
                    model,
                    tokenizer,
                    validation.rows,
                    config=config,
                    device=device,
                )
                evaluation_history.append(
                    {'optimizer_step': optimizer_step, **metrics}
                )
                logger.write(
                    {
                        'kind': 'evaluation',
                        'optimizer_step': optimizer_step,
                        **metrics,
                    }
                )
                numerically_valid = bool(
                    metrics['impacts_finite']
                    and metrics['impacts_non_negative']
                    and metrics['scores_finite']
                )
                if (
                    integrity_passes(metrics, initial)
                    and numerically_valid
                    and float(metrics['kl']) < diagnostic_kl
                ):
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
                checks = promotion_gate(metrics, initial)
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
                model.train()
            if optimizer_step >= config.max_steps:
                break
        epoch += 1

    decision_metrics = selected_metrics or diagnostic_metrics
    checks = promotion_gate(decision_metrics, initial)
    summary = {
        'schema': SCHEMA,
        'decision': 'pass' if selected_metrics is not None else 'fail',
        'config': asdict(config),
        'train_rows': len(training),
        'validation_rows': len(validation),
        'trainable_parameters': sum(
            parameter.numel() for parameter in trainable
        ),
        'elapsed_seconds': time.monotonic() - started,
        'initial_metrics': initial,
        'diagnostic_best_step': diagnostic_step,
        'diagnostic_best_metrics': diagnostic_metrics,
        'selected_step': selected_step,
        'selected_metrics': selected_metrics,
        'promotion_checks': checks,
        'evaluation_history': evaluation_history,
        'artifacts': {
            'trainer_source': file_signature(Path(__file__)),
            'model_config': file_signature(args.model_path / 'config.json'),
            'codebook': file_signature(args.codebook),
            'train_data': file_signature(args.train_data),
            'validation_data': file_signature(args.validation_data),
        },
        'clearml_task_id': (
            clearml_task.id if clearml_task is not None else None
        ),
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
    if clearml_task is not None:
        clearml_task.close()


if __name__ == '__main__':
    main()
