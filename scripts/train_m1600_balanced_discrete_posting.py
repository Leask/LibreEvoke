#!/usr/bin/env python3
"""Train and audit the M1600 balanced multi-code posting source."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from audit_m1520_ursi_posting_surface import (
    load_qrels,
    mean_fields,
    quality_metrics,
)
from build_m1520_ursi_codebook import batched, iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    non_special_states,
    resolve_device,
)


SCHEMA = 'm1600_balanced_discrete_posting_v1'
M1565_ROUTE2048 = {
    'dense_overlap_at_100': 0.906235,
    'dense_overlap_at_256': 0.842683,
    'posting_read_ratio': 0.045015,
}
DEFAULT_POLICIES = ((4, 1), (6, 1), (8, 1), (8, 2))


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    groups: int
    keys_per_group: int
    adapter_rank: int
    max_steps: int
    batch_size: int
    candidates: int
    teacher_top: int
    positive_top: int
    balance_batch: int
    learning_rate: float
    weight_decay: float
    teacher_temperature: float
    student_temperature: float
    assignment_temperature_start: float
    assignment_temperature_end: float
    lambda_collision: float
    lambda_rank: float
    lambda_balance: float
    lambda_df: float
    lambda_decorrelation: float
    lambda_adapter: float
    max_df_target: float
    eval_every: int
    checkpoint_query_groups: int
    checkpoint_query_probes: int


@dataclass(frozen=True)
class DensePool:
    queries: np.ndarray
    documents: np.ndarray
    candidates: np.ndarray
    dense_top256: np.ndarray
    query_ids: tuple[str, ...]
    document_ids: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--eval-data-root', type=Path)
    parser.add_argument('--eval-reference-root', type=Path)
    parser.add_argument('--eval-datasets', default='fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1600)
    parser.add_argument('--train-limit', type=int, default=10000)
    parser.add_argument('--validation-limit', type=int, default=1000)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--encode-batch-size', type=int, default=64)
    parser.add_argument('--candidate-chunk', type=int, default=8192)
    parser.add_argument('--groups', type=int, default=8)
    parser.add_argument('--keys-per-group', type=int, default=128)
    parser.add_argument('--adapter-rank', type=int, default=32)
    parser.add_argument('--kmeans-samples', type=int, default=20000)
    parser.add_argument('--kmeans-steps', type=int, default=8)
    parser.add_argument('--max-steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--candidates', type=int, default=128)
    parser.add_argument('--teacher-top', type=int, default=96)
    parser.add_argument('--positive-top', type=int, default=16)
    parser.add_argument('--balance-batch', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--student-temperature', type=float, default=0.50)
    parser.add_argument(
        '--assignment-temperature-start',
        type=float,
        default=1.00,
    )
    parser.add_argument(
        '--assignment-temperature-end',
        type=float,
        default=0.25,
    )
    parser.add_argument('--lambda-collision', type=float, default=0.50)
    parser.add_argument('--lambda-rank', type=float, default=0.25)
    parser.add_argument('--lambda-balance', type=float, default=1.00)
    parser.add_argument('--lambda-df', type=float, default=5.00)
    parser.add_argument('--lambda-decorrelation', type=float, default=0.01)
    parser.add_argument('--lambda-adapter', type=float, default=0.01)
    parser.add_argument('--max-df-target', type=float, default=0.02)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--checkpoint-query-groups', type=int, default=6)
    parser.add_argument('--checkpoint-query-probes', type=int, default=1)
    parser.add_argument('--query-policies', default='4x1,6x1,8x1,8x2')
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--clearml-project', default='II42/M1600')
    parser.add_argument('--clearml-task', default='m1600a-balanced-source')
    parser.add_argument('--prepare-only', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1600] {message}', flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def source_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def parse_policies(raw: str) -> tuple[tuple[int, int], ...]:
    policies = []
    for value in raw.split(','):
        groups, probes = value.strip().lower().split('x', maxsplit=1)
        policy = (int(groups), int(probes))
        if policy[0] <= 0 or policy[1] <= 0:
            raise ValueError('query policies must be positive')
        policies.append(policy)
    if not policies:
        raise ValueError('query policy list must not be empty')
    return tuple(dict.fromkeys(policies))


def load_text_pool(
    path: Path,
    *,
    limit: int,
    documents_per_row: int,
) -> tuple[list[str], list[str]]:
    queries = []
    documents: dict[str, str] = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if limit > 0 and len(queries) >= limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            query = str(row.get('query') or '').strip()
            positive = str(row.get('pos') or '').strip()
            negatives = [
                str(value).strip()
                for value in list(row.get('negs') or [])
                if str(value).strip()
            ]
            row_documents = [positive, *negatives]
            row_documents = [value for value in row_documents if value]
            if not query or len(row_documents) < documents_per_row:
                continue
            queries.append(query)
            for text in row_documents[:documents_per_row]:
                key = hashlib.sha1(text.encode('utf-8')).hexdigest()
                documents.setdefault(key, text)
    if not queries or not documents:
        raise ValueError(f'{path}: no usable text rows')
    return queries, list(documents.values())


@torch.no_grad()
def encode_texts(
    texts: Sequence[str],
    *,
    kind: str,
    tokenizer: Any,
    encoder: Any,
    device: torch.device,
    batch_size: int,
    max_length: int,
    query_prefix: str,
) -> np.ndarray:
    vectors = []
    for batch in batched(texts, batch_size):
        values = list(batch)
        if kind == 'query':
            values = [f'{query_prefix}{value}' for value in values]
        _hidden, _valid, dense = non_special_states(
            values,
            tokenizer=tokenizer,
            model=encoder,
            device=device,
            max_length=max_length,
        )
        vectors.append(dense.float().cpu())
    if not vectors:
        raise ValueError(f'cannot encode empty {kind} text list')
    matrix = torch.cat(vectors).numpy().astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1.0e-12)


def dense_topk(
    queries: np.ndarray,
    documents: np.ndarray,
    *,
    k: int,
    chunk_size: int,
) -> np.ndarray:
    if k <= 0:
        raise ValueError('dense top-k must be positive')
    k = min(k, len(documents))
    output = np.empty((len(queries), k), dtype=np.int32)
    for start in range(0, len(queries), 64):
        query_batch = queries[start:start + 64]
        best_scores = np.full((len(query_batch), k), -np.inf, np.float32)
        best_indices = np.full((len(query_batch), k), -1, np.int32)
        for doc_start in range(0, len(documents), chunk_size):
            doc_end = min(doc_start + chunk_size, len(documents))
            scores = query_batch @ documents[doc_start:doc_end].T
            indices = np.arange(doc_start, doc_end, dtype=np.int32)
            indices = np.broadcast_to(indices, scores.shape)
            combined_scores = np.concatenate((best_scores, scores), axis=1)
            combined_indices = np.concatenate((best_indices, indices), axis=1)
            selected = np.argpartition(combined_scores, -k, axis=1)[:, -k:]
            best_scores = np.take_along_axis(
                combined_scores,
                selected,
                axis=1,
            )
            best_indices = np.take_along_axis(
                combined_indices,
                selected,
                axis=1,
            )
        order = np.argsort(-best_scores, axis=1, kind='stable')
        output[start:start + len(query_batch)] = np.take_along_axis(
            best_indices,
            order,
            axis=1,
        )
    return output


def build_candidate_matrix(
    dense_top: np.ndarray,
    *,
    document_count: int,
    candidates: int,
    teacher_top: int,
    seed: int,
) -> np.ndarray:
    if candidates <= teacher_top:
        raise ValueError('candidates must exceed teacher_top')
    if teacher_top > dense_top.shape[1]:
        raise ValueError('teacher_top exceeds available dense rankings')
    rng = np.random.default_rng(seed)
    output = np.empty((len(dense_top), candidates), dtype=np.int32)
    all_documents = np.arange(document_count, dtype=np.int32)
    for row_index, row in enumerate(dense_top):
        if teacher_top <= 16:
            teacher_positions = np.arange(teacher_top, dtype=np.int32)
        else:
            tail_positions = np.linspace(
                16,
                len(row) - 1,
                teacher_top - 16,
                dtype=np.int32,
            )
            teacher_positions = np.concatenate(
                (np.arange(16, dtype=np.int32), tail_positions)
            )
        selected = list(
            dict.fromkeys(int(row[position]) for position in teacher_positions)
        )
        forbidden = set(int(value) for value in row)
        while len(selected) < candidates:
            needed = candidates - len(selected)
            draw = rng.choice(
                all_documents,
                size=min(document_count, needed * 3 + 16),
                replace=False,
            )
            for value in draw.tolist():
                if value in forbidden or value in selected:
                    continue
                selected.append(int(value))
                if len(selected) == candidates:
                    break
        output[row_index] = np.asarray(selected, dtype=np.int32)
    return output


def cache_manifest(
    *,
    source: Path,
    model_path: Path,
    limit: int,
    documents_per_row: int,
    query_prefix: str,
    candidates: int,
    teacher_top: int,
    seed: int,
) -> dict[str, Any]:
    config_path = model_path / 'config.json'
    return {
        'schema': f'{SCHEMA}_dense_pool_v1',
        'source': source_signature(source),
        'model_config': source_signature(config_path),
        'limit': limit,
        'documents_per_row': documents_per_row,
        'query_prefix': query_prefix,
        'candidates': candidates,
        'teacher_top': teacher_top,
        'seed': seed,
    }


def load_cached_pool(
    cache_path: Path,
    expected_manifest: Mapping[str, Any],
) -> DensePool | None:
    manifest_path = cache_path.with_suffix('.manifest.json')
    if not cache_path.is_file() or not manifest_path.is_file():
        return None
    actual = json.loads(manifest_path.read_text(encoding='utf-8'))
    if actual != dict(expected_manifest):
        return None
    payload = np.load(cache_path, allow_pickle=False)
    return DensePool(
        queries=payload['queries'],
        documents=payload['documents'],
        candidates=payload['candidates'],
        dense_top256=payload['dense_top256'],
        query_ids=tuple(str(value) for value in payload['query_ids']),
        document_ids=tuple(str(value) for value in payload['document_ids']),
    )


def prepare_dense_pool(
    *,
    cache_path: Path,
    source: Path,
    model_path: Path,
    tokenizer: Any,
    encoder: Any,
    device: torch.device,
    limit: int,
    documents_per_row: int,
    query_prefix: str,
    query_max_length: int,
    max_length: int,
    encode_batch_size: int,
    candidate_chunk: int,
    candidates: int,
    teacher_top: int,
    seed: int,
) -> DensePool:
    manifest = cache_manifest(
        source=source,
        model_path=model_path,
        limit=limit,
        documents_per_row=documents_per_row,
        query_prefix=query_prefix,
        candidates=candidates,
        teacher_top=teacher_top,
        seed=seed,
    )
    cached = load_cached_pool(cache_path, manifest)
    if cached is not None:
        log(f'validated dense cache {cache_path}')
        return cached
    queries, documents = load_text_pool(
        source,
        limit=limit,
        documents_per_row=documents_per_row,
    )
    log(f'encoding {len(queries)} queries and {len(documents)} documents')
    query_matrix = encode_texts(
        queries,
        kind='query',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=encode_batch_size,
        max_length=query_max_length,
        query_prefix=query_prefix,
    )
    document_matrix = encode_texts(
        documents,
        kind='document',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=encode_batch_size,
        max_length=max_length,
        query_prefix=query_prefix,
    )
    dense_top = dense_topk(
        query_matrix,
        document_matrix,
        k=max(256, teacher_top),
        chunk_size=candidate_chunk,
    )
    candidate_matrix = build_candidate_matrix(
        dense_top,
        document_count=len(document_matrix),
        candidates=candidates,
        teacher_top=teacher_top,
        seed=seed,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez(
        temporary,
        queries=query_matrix,
        documents=document_matrix,
        candidates=candidate_matrix,
        dense_top256=dense_top[:, :256],
        query_ids=np.asarray(
            [f'q{index}' for index in range(len(query_matrix))],
            dtype='U32',
        ),
        document_ids=np.asarray(
            [f'd{index}' for index in range(len(document_matrix))],
            dtype='U32',
        ),
    )
    temporary.replace(cache_path)
    cache_path.with_suffix('.manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return DensePool(
        queries=query_matrix,
        documents=document_matrix,
        candidates=candidate_matrix,
        dense_top256=dense_top[:, :256],
        query_ids=tuple(f'q{index}' for index in range(len(query_matrix))),
        document_ids=tuple(f'd{index}' for index in range(len(document_matrix))),
    )


def make_orthogonal_rotation(dimension: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device='cpu').manual_seed(seed)
    matrix = torch.randn(dimension, dimension, generator=generator)
    q, r = torch.linalg.qr(matrix)
    signs = torch.sign(torch.diagonal(r)).clamp(min=-1.0, max=1.0)
    signs[signs == 0] = 1.0
    return q * signs.unsqueeze(0)


class BalancedMultiCodePosting(nn.Module):
    """Shared dense-root transform and grouped posting codebooks."""

    def __init__(
        self,
        dimension: int,
        *,
        groups: int,
        keys_per_group: int,
        adapter_rank: int,
        seed: int,
    ) -> None:
        super().__init__()
        if dimension % groups:
            raise ValueError('embedding dimension must be divisible by groups')
        self.dimension = dimension
        self.groups = groups
        self.keys_per_group = keys_per_group
        self.group_dimension = dimension // groups
        self.adapter_down = nn.Linear(dimension, adapter_rank, bias=False)
        self.adapter_up = nn.Linear(adapter_rank, dimension, bias=False)
        nn.init.normal_(self.adapter_down.weight, std=0.01)
        nn.init.zeros_(self.adapter_up.weight)
        self.adapter_log_scale = nn.Parameter(torch.tensor(-3.0))
        self.codebooks = nn.Parameter(
            torch.randn(groups, keys_per_group, self.group_dimension)
        )
        self.logit_log_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.register_buffer(
            'rotation',
            make_orthogonal_rotation(dimension, seed),
        )

    def transform(self, vectors: torch.Tensor) -> torch.Tensor:
        residual = self.adapter_up(functional.gelu(self.adapter_down(vectors)))
        scale = self.adapter_log_scale.exp()
        return functional.normalize(vectors + scale * residual, dim=-1)

    def grouped_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        transformed = self.transform(vectors)
        rotated = transformed @ self.rotation
        shape = (*rotated.shape[:-1], self.groups, self.group_dimension)
        return functional.normalize(rotated.reshape(shape), dim=-1)

    def logits(self, vectors: torch.Tensor) -> torch.Tensor:
        grouped = self.grouped_vectors(vectors)
        codebooks = functional.normalize(self.codebooks, dim=-1)
        logits = torch.einsum('...gd,gkd->...gk', grouped, codebooks)
        return logits * self.logit_log_scale.exp()

    def soft_assignments(
        self,
        vectors: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        return functional.softmax(self.logits(vectors) / temperature, dim=-1)

    def straight_through_assignments(
        self,
        vectors: torch.Tensor,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        soft = self.soft_assignments(vectors, temperature)
        indices = soft.argmax(dim=-1, keepdim=True)
        hard = torch.zeros_like(soft).scatter_(-1, indices, 1.0)
        return hard + soft - soft.detach(), indices.squeeze(-1)

    @torch.no_grad()
    def initialize_codebooks(
        self,
        documents: torch.Tensor,
        *,
        samples: int,
        steps: int,
        seed: int,
    ) -> None:
        generator = torch.Generator(device=documents.device).manual_seed(seed)
        if len(documents) > samples:
            indices = torch.randperm(
                len(documents),
                generator=generator,
                device=documents.device,
            )[:samples]
            documents = documents[indices]
        grouped = self.grouped_vectors(documents)
        for group in range(self.groups):
            values = grouped[:, group]
            initial = torch.randperm(
                len(values),
                generator=generator,
                device=values.device,
            )[:self.keys_per_group]
            centroids = values[initial].clone()
            for _step in range(steps):
                assignment = (values @ centroids.T).argmax(dim=1)
                totals = torch.zeros_like(centroids)
                counts = torch.zeros(
                    self.keys_per_group,
                    dtype=values.dtype,
                    device=values.device,
                )
                totals.index_add_(0, assignment, values)
                counts.index_add_(
                    0,
                    assignment,
                    torch.ones_like(assignment, dtype=values.dtype),
                )
                nonempty = counts > 0
                centroids[nonempty] = totals[nonempty] / counts[nonempty, None]
                centroids = functional.normalize(centroids, dim=-1)
            self.codebooks[group].copy_(centroids)


def listwise_dense_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    *,
    teacher_temperature: float,
    student_temperature: float,
) -> torch.Tensor:
    teacher_probability = functional.softmax(
        teacher / teacher_temperature,
        dim=-1,
    )
    student_log_probability = functional.log_softmax(
        student / student_temperature,
        dim=-1,
    )
    return functional.kl_div(
        student_log_probability,
        teacher_probability,
        reduction='batchmean',
    )


def collision_loss(
    student: torch.Tensor,
    *,
    positive_top: int,
    teacher_top: int,
) -> torch.Tensor:
    head = functional.softplus(0.5 - student[:, :positive_top]).mean()
    tail = functional.softplus(
        0.5 - student[:, positive_top:teacher_top]
    ).mean()
    negative = functional.softplus(student[:, teacher_top:] - 0.5).mean()
    return head + 0.25 * tail + 0.25 * negative


def teacher_margin_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    positive_top: int,
) -> torch.Tensor:
    positive_student = student[:, :positive_top].unsqueeze(-1)
    negative_student = student[:, positive_top:].unsqueeze(-2)
    positive_teacher = teacher[:, :positive_top].unsqueeze(-1)
    negative_teacher = teacher[:, positive_top:].unsqueeze(-2)
    margin = (positive_teacher - negative_teacher).clamp_min(0.0)
    weight = margin / margin.mean().clamp_min(1.0e-6)
    return (
        functional.softplus(-(positive_student - negative_student)) * weight
    ).mean()


def balance_and_df_loss(
    probabilities: torch.Tensor,
    *,
    max_df_target: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    marginal = probabilities.mean(dim=0)
    uniform = 1.0 / probabilities.shape[-1]
    balance = ((marginal - uniform) ** 2).sum(dim=-1).mean()
    balance = balance * probabilities.shape[-1]
    excess = functional.relu(marginal - max_df_target)
    df_loss = (excess ** 2).sum(dim=-1).mean()
    return balance, df_loss * probabilities.shape[-1]


def codebook_decorrelation_loss(codebooks: torch.Tensor) -> torch.Tensor:
    normalized = functional.normalize(codebooks, dim=-1)
    gram = normalized @ normalized.transpose(-1, -2)
    identity = torch.eye(
        gram.shape[-1],
        dtype=gram.dtype,
        device=gram.device,
    )
    return ((gram - identity) ** 2).mean()


def assignment_temperature(
    step: int,
    max_steps: int,
    start: float,
    end: float,
) -> float:
    progress = min(max(step / max(max_steps, 1), 0.0), 1.0)
    return start * ((end / start) ** progress)


def training_loss(
    model: BalancedMultiCodePosting,
    queries: torch.Tensor,
    documents: torch.Tensor,
    balance_documents: torch.Tensor,
    *,
    config: TrainingConfig,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    query_assignment, _query_indices = model.straight_through_assignments(
        queries,
        temperature,
    )
    document_assignment, _document_indices = (
        model.straight_through_assignments(documents, temperature)
    )
    student = torch.einsum(
        'bgk,bcgk->bc',
        query_assignment,
        document_assignment,
    )
    teacher = torch.einsum('bd,bcd->bc', queries, documents)
    listwise = listwise_dense_loss(
        student,
        teacher,
        teacher_temperature=config.teacher_temperature,
        student_temperature=config.student_temperature,
    )
    collision = collision_loss(
        student,
        positive_top=config.positive_top,
        teacher_top=config.teacher_top,
    )
    rank = teacher_margin_loss(student, teacher, config.positive_top)
    balance_probability = model.soft_assignments(
        balance_documents,
        temperature,
    )
    balance, df_loss = balance_and_df_loss(
        balance_probability,
        max_df_target=config.max_df_target,
    )
    decorrelation = codebook_decorrelation_loss(model.codebooks)
    transformed = model.transform(balance_documents)
    adapter = (transformed - balance_documents).pow(2).sum(dim=-1).mean()
    total = (
        listwise
        + config.lambda_collision * collision
        + config.lambda_rank * rank
        + config.lambda_balance * balance
        + config.lambda_df * df_loss
        + config.lambda_decorrelation * decorrelation
        + config.lambda_adapter * adapter
    )
    diagnostics = {
        'loss': float(total.detach()),
        'listwise': float(listwise.detach()),
        'collision': float(collision.detach()),
        'rank': float(rank.detach()),
        'balance': float(balance.detach()),
        'df': float(df_loss.detach()),
        'decorrelation': float(decorrelation.detach()),
        'adapter': float(adapter.detach()),
        'hard_match_mean': float(student.detach().mean()),
        'teacher_pair_accuracy': float(
            (
                student.detach()[:, :1]
                > student.detach()[:, config.positive_top:]
            ).float().mean()
        ),
    }
    return total, diagnostics


@torch.no_grad()
def hard_keys(
    model: BalancedMultiCodePosting,
    matrix: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 1024,
    top_keys: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    if top_keys <= 0 or top_keys > model.keys_per_group:
        raise ValueError('invalid hard-key count')
    all_indices = []
    all_confidence = []
    for start in range(0, len(matrix), batch_size):
        values = torch.from_numpy(matrix[start:start + batch_size]).to(device)
        logits = model.logits(values)
        confidence_values = torch.topk(logits, 2, dim=-1).values
        _top_values, top_indices = torch.topk(
            logits,
            top_keys,
            dim=-1,
        )
        all_indices.append(top_indices.cpu().numpy().astype(np.int32))
        all_confidence.append(
            (
                confidence_values[..., 0] - confidence_values[..., 1]
            ).cpu().numpy()
        )
    return np.concatenate(all_indices), np.concatenate(all_confidence)


def build_group_postings(
    document_keys: np.ndarray,
    *,
    document_probes: int = 1,
) -> tuple[dict[tuple[int, int], np.ndarray], np.ndarray]:
    if document_keys.ndim == 2:
        document_keys = document_keys[..., None]
    if document_keys.ndim != 3:
        raise ValueError('document keys must have rank two or three')
    if document_probes <= 0 or document_probes > document_keys.shape[-1]:
        raise ValueError('invalid document posting count')
    postings: dict[tuple[int, int], list[int]] = defaultdict(list)
    groups = document_keys.shape[1]
    key_count = int(document_keys.max()) + 1
    df = np.zeros((groups, key_count), dtype=np.int64)
    for document_index, keys in enumerate(document_keys):
        for group in range(groups):
            for key in keys[group, :document_probes].tolist():
                postings[(group, int(key))].append(document_index)
                df[group, int(key)] += 1
    frozen = {
        key: np.asarray(values, dtype=np.int32)
        for key, values in postings.items()
    }
    return frozen, df


def overlap_indices(left: Sequence[int], right: Sequence[int], k: int) -> float:
    denominator = min(k, len(left), len(right))
    if denominator <= 0:
        return 0.0
    return len(set(left[:denominator]) & set(right[:denominator])) / denominator


def evaluate_source_from_keys(
    *,
    query_keys: np.ndarray,
    query_confidence: np.ndarray,
    document_keys: np.ndarray,
    queries: np.ndarray,
    documents: np.ndarray,
    dense_top256: np.ndarray,
    query_groups: int,
    query_probes: int,
    document_probes: int = 1,
) -> dict[str, float]:
    postings, df = build_group_postings(
        document_keys,
        document_probes=document_probes,
    )
    overlaps: dict[int, list[float]] = {10: [], 100: [], 256: []}
    reads = []
    unions = []
    candidate_counts = []
    for query_index in range(len(queries)):
        confidence = query_confidence[query_index]
        group_order = np.argsort(-confidence, kind='stable')[:query_groups]
        candidates_set: set[int] = set()
        posting_reads = 0
        for group in group_order.tolist():
            for key in query_keys[query_index, group, :query_probes].tolist():
                posting = postings.get((int(group), int(key)))
                if posting is None:
                    continue
                posting_reads += len(posting)
                candidates_set.update(int(value) for value in posting)
        candidate_indices = np.asarray(sorted(candidates_set), dtype=np.int32)
        if len(candidate_indices):
            scores = documents[candidate_indices] @ queries[query_index]
            order = np.argsort(-scores, kind='stable')
            ranking = candidate_indices[order[:256]].tolist()
        else:
            ranking = []
        dense = dense_top256[query_index].tolist()
        for depth in overlaps:
            overlaps[depth].append(overlap_indices(ranking, dense, depth))
        reads.append(posting_reads / len(documents))
        unions.append(len(candidate_indices) / len(documents))
        candidate_counts.append(len(candidate_indices))
    df_ratio = df / max(len(documents), 1)
    return {
        'dense_overlap_at_10': statistics.fmean(overlaps[10]),
        'dense_overlap_at_100': statistics.fmean(overlaps[100]),
        'dense_overlap_at_256': statistics.fmean(overlaps[256]),
        'posting_read_ratio': statistics.fmean(reads),
        'candidate_union_ratio': statistics.fmean(unions),
        'candidate_count_mean': statistics.fmean(candidate_counts),
        'max_df_ratio': float(df_ratio.max(initial=0.0)),
        'p99_df_ratio': float(np.percentile(df_ratio, 99)),
        'active_keys': float(np.count_nonzero(df)),
    }


@torch.no_grad()
def evaluate_source(
    model: BalancedMultiCodePosting,
    pool: DensePool,
    *,
    device: torch.device,
    policies: Sequence[tuple[int, int]],
    document_probes: int = 1,
) -> dict[str, dict[str, float]]:
    max_query_probes = max(probes for _groups, probes in policies)
    document_keys, _document_confidence = hard_keys(
        model,
        pool.documents,
        device=device,
        top_keys=document_probes,
    )
    query_keys, query_confidence = hard_keys(
        model,
        pool.queries,
        device=device,
        top_keys=max(2, max_query_probes),
    )
    output = {}
    for groups, probes in policies:
        if groups > model.groups or probes > query_keys.shape[-1]:
            continue
        name = f'g{groups}_p{probes}'
        output[name] = evaluate_source_from_keys(
            query_keys=query_keys,
            query_confidence=query_confidence,
            document_keys=document_keys,
            queries=pool.queries,
            documents=pool.documents,
            dense_top256=pool.dense_top256,
            query_groups=groups,
            query_probes=probes,
            document_probes=document_probes,
        )
    return output


def select_validation_policy(
    metrics: Mapping[str, Mapping[str, float]],
    *,
    o100_target: float = 0.95,
    o256_target: float = 0.90,
    max_reads: float = 0.30,
) -> str:
    eligible = [
        name
        for name, row in metrics.items()
        if row['posting_read_ratio'] <= max_reads
    ]
    if not eligible:
        raise ValueError('no validation policy satisfies the read budget')
    passing = [
        name
        for name in eligible
        if metrics[name]['dense_overlap_at_100'] >= o100_target
        and metrics[name]['dense_overlap_at_256'] >= o256_target
    ]
    if passing:
        return min(passing, key=lambda name: metrics[name]['posting_read_ratio'])

    def frontier_key(name: str) -> tuple[float, float]:
        row = metrics[name]
        normalized = min(
            row['dense_overlap_at_100'] / o100_target,
            row['dense_overlap_at_256'] / o256_target,
        )
        return normalized, -row['posting_read_ratio']

    return max(eligible, key=frontier_key)


def checkpoint_improves(
    current: Mapping[str, float],
    baseline: Mapping[str, float],
) -> bool:
    return (
        current['dense_overlap_at_100'] > baseline['dense_overlap_at_100']
        and current['dense_overlap_at_256'] > baseline['dense_overlap_at_256']
        and current['posting_read_ratio'] <= 0.30
        and current['max_df_ratio'] <= 0.05
    )


def checkpoint_score(metrics: Mapping[str, float]) -> float:
    return min(
        metrics['dense_overlap_at_100'] / 0.95,
        metrics['dense_overlap_at_256'] / 0.90,
    ) - 0.05 * metrics['posting_read_ratio']


def save_checkpoint(
    path: Path,
    model: BalancedMultiCodePosting,
    *,
    step: int,
    config: TrainingConfig,
    validation: Mapping[str, Any],
) -> None:
    torch.save(
        {
            'schema': SCHEMA,
            'step': step,
            'config': asdict(config),
            'model': model.state_dict(),
            'validation': dict(validation),
        },
        path,
    )


def write_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(row), sort_keys=True) + '\n')


def load_official_pool(
    *,
    dataset: str,
    data_root: Path,
    cache_dir: Path,
    model_path: Path,
    tokenizer: Any,
    encoder: Any,
    device: torch.device,
    query_prefix: str,
    query_max_length: int,
    max_length: int,
    encode_batch_size: int,
    candidate_chunk: int,
) -> DensePool:
    dataset_root = data_root / dataset
    document_rows = list(
        iter_text_rows(dataset_root / 'documents.jsonl', allow_empty=True)
    )
    query_rows = list(iter_text_rows(dataset_root / 'queries.jsonl'))
    config_path = model_path / 'config.json'
    manifest = {
        'schema': f'{SCHEMA}_official_pool_v1',
        'dataset': dataset,
        'documents': source_signature(dataset_root / 'documents.jsonl'),
        'queries': source_signature(dataset_root / 'queries.jsonl'),
        'model_config': source_signature(config_path),
        'query_prefix': query_prefix,
    }
    cache_path = cache_dir / f'official-{dataset}.npz'
    cached = load_cached_pool(cache_path, manifest)
    if cached is not None:
        return cached
    documents = encode_texts(
        [row.text for row in document_rows],
        kind='document',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=encode_batch_size,
        max_length=max_length,
        query_prefix=query_prefix,
    )
    queries = encode_texts(
        [row.text for row in query_rows],
        kind='query',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=encode_batch_size,
        max_length=query_max_length,
        query_prefix=query_prefix,
    )
    dense = dense_topk(
        queries,
        documents,
        k=256,
        chunk_size=candidate_chunk,
    )
    empty_candidates = np.empty((len(queries), 0), dtype=np.int32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez(
        temporary,
        queries=queries,
        documents=documents,
        candidates=empty_candidates,
        dense_top256=dense,
        query_ids=np.asarray([row.row_id for row in query_rows], dtype='U128'),
        document_ids=np.asarray(
            [row.row_id for row in document_rows],
            dtype='U128',
        ),
    )
    temporary.replace(cache_path)
    cache_path.with_suffix('.manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return DensePool(
        queries=queries,
        documents=documents,
        candidates=empty_candidates,
        dense_top256=dense,
        query_ids=tuple(row.row_id for row in query_rows),
        document_ids=tuple(row.row_id for row in document_rows),
    )


def official_quality(
    pool: DensePool,
    model: BalancedMultiCodePosting,
    *,
    device: torch.device,
    policy: tuple[int, int],
    qrels: Mapping[str, Mapping[str, float]],
    document_probes: int = 1,
) -> dict[str, Any]:
    document_keys, _ = hard_keys(
        model,
        pool.documents,
        device=device,
        top_keys=document_probes,
    )
    groups, probes = policy
    query_keys, query_confidence = hard_keys(
        model,
        pool.queries,
        device=device,
        top_keys=max(2, probes),
    )
    postings, _df = build_group_postings(
        document_keys,
        document_probes=document_probes,
    )
    source_rows = []
    dense_rows = []
    for query_index, query_id in enumerate(pool.query_ids):
        group_order = np.argsort(
            -query_confidence[query_index],
            kind='stable',
        )[:groups]
        candidates: set[int] = set()
        reads = 0
        for group in group_order.tolist():
            for key in query_keys[query_index, group, :probes].tolist():
                posting = postings.get((int(group), int(key)))
                if posting is None:
                    continue
                reads += len(posting)
                candidates.update(int(value) for value in posting)
        indices = np.asarray(sorted(candidates), dtype=np.int32)
        if len(indices):
            scores = pool.documents[indices] @ pool.queries[query_index]
            order = np.argsort(-scores, kind='stable')[:100]
            ranking_indices = indices[order]
        else:
            ranking_indices = np.empty((0,), dtype=np.int32)
        ranking = [pool.document_ids[int(value)] for value in ranking_indices]
        dense_indices = pool.dense_top256[query_index, :100]
        dense_ranking = [pool.document_ids[int(value)] for value in dense_indices]
        query_qrels = dict(qrels.get(query_id, {}))
        touched = {pool.document_ids[int(value)] for value in indices}
        source = quality_metrics(ranking, touched, query_qrels)
        source['dense_overlap_at_100'] = overlap_indices(
            ranking_indices.tolist(),
            dense_indices.tolist(),
            100,
        )
        source['posting_read_ratio'] = reads / len(pool.documents)
        source['candidate_union_ratio'] = len(indices) / len(pool.documents)
        source_rows.append(source)
        dense_touched = {
            pool.document_ids[int(value)]
            for value in pool.dense_top256[query_index]
        }
        dense_rows.append(
            quality_metrics(
                dense_ranking,
                dense_touched,
                query_qrels,
            )
        )
    return {
        'source': mean_fields(source_rows),
        'exact_dense': mean_fields(dense_rows),
    }


def render_report(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1600A Balanced Discrete Posting Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '## Qrels-Free Validation',
        '',
        '| Checkpoint | Policy | O@100 | O@256 | Reads | Max DF |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    checkpoint_policy = summary['checkpoint_policy']
    for checkpoint in ('initial', 'selected'):
        values = summary[f'{checkpoint}_validation'][checkpoint_policy]
        lines.append(
            f"| {checkpoint} | {checkpoint_policy} | "
            f"{values['dense_overlap_at_100']:.6f} | "
            f"{values['dense_overlap_at_256']:.6f} | "
            f"{values['posting_read_ratio']:.6f}x | "
            f"{values['max_df_ratio']:.6f} |"
        )
    lines.extend(
        [
            '',
            f"Selected trained checkpoint: `{summary['selected_trained_checkpoint']}`.",
            f"Selected validation policy: `{summary['selected_policy']}`.",
            '',
            '## Official Evaluation',
            '',
        ]
    )
    if not summary['official']:
        lines.append('No official row was authorized or requested.')
    for dataset, row in summary['official'].items():
        source = row['source']
        dense = row['exact_dense']
        lines.extend(
            [
                f'### {dataset}',
                '',
                '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Reads |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
                (
                    '| exact dense | '
                    f"{dense['ndcg_at_10']:.6f} | "
                    f"{dense['map_at_100']:.6f} | "
                    f"{dense['recall_at_100']:.6f} | "
                    f"{dense['mrr_at_20']:.6f} | "
                    f"{dense['touched_upper_bound']:.6f} | 1.000000 | - |"
                ),
                (
                    '| M1600A exact-dense upper | '
                    f"{source['ndcg_at_10']:.6f} | "
                    f"{source['map_at_100']:.6f} | "
                    f"{source['recall_at_100']:.6f} | "
                    f"{source['mrr_at_20']:.6f} | "
                    f"{source['touched_upper_bound']:.6f} | "
                    f"{source['dense_overlap_at_100']:.6f} | "
                    f"{source['posting_read_ratio']:.6f}x |"
                ),
                '',
            ]
        )
    lines.extend(
        [
            '## Gate',
            '',
            '```json',
            json.dumps(summary['gate'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def validate_args(args: argparse.Namespace) -> None:
    if args.groups <= 0 or args.keys_per_group <= 1:
        raise ValueError('invalid grouped codebook shape')
    if args.teacher_top >= args.candidates:
        raise ValueError('teacher_top must be less than candidates')
    if args.positive_top > args.teacher_top:
        raise ValueError('positive_top must not exceed teacher_top')
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if bool(args.eval_data_root) != bool(args.eval_reference_root):
        raise ValueError('both eval roots must be supplied together')


def main() -> int:
    args = parse_args()
    validate_args(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True)
    metrics_path = args.output_dir / 'metrics.jsonl'
    config = TrainingConfig(
        seed=args.seed,
        groups=args.groups,
        keys_per_group=args.keys_per_group,
        adapter_rank=args.adapter_rank,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        candidates=args.candidates,
        teacher_top=args.teacher_top,
        positive_top=args.positive_top,
        balance_batch=args.balance_batch,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        teacher_temperature=args.teacher_temperature,
        student_temperature=args.student_temperature,
        assignment_temperature_start=args.assignment_temperature_start,
        assignment_temperature_end=args.assignment_temperature_end,
        lambda_collision=args.lambda_collision,
        lambda_rank=args.lambda_rank,
        lambda_balance=args.lambda_balance,
        lambda_df=args.lambda_df,
        lambda_decorrelation=args.lambda_decorrelation,
        lambda_adapter=args.lambda_adapter,
        max_df_target=args.max_df_target,
        eval_every=args.eval_every,
        checkpoint_query_groups=args.checkpoint_query_groups,
        checkpoint_query_probes=args.checkpoint_query_probes,
    )
    (args.output_dir / 'config.json').write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    device = resolve_device(args.device)
    tokenizer, encoder = load_encoder(args.model_path, device)
    train_pool = prepare_dense_pool(
        cache_path=args.cache_dir / 'train.npz',
        source=args.train_data,
        model_path=args.model_path,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        limit=args.train_limit,
        documents_per_row=args.documents_per_row,
        query_prefix=args.query_prefix,
        query_max_length=args.query_max_length,
        max_length=args.max_length,
        encode_batch_size=args.encode_batch_size,
        candidate_chunk=args.candidate_chunk,
        candidates=args.candidates,
        teacher_top=args.teacher_top,
        seed=args.seed,
    )
    validation_pool = prepare_dense_pool(
        cache_path=args.cache_dir / 'validation.npz',
        source=args.validation_data,
        model_path=args.model_path,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        limit=args.validation_limit,
        documents_per_row=args.documents_per_row,
        query_prefix=args.query_prefix,
        query_max_length=args.query_max_length,
        max_length=args.max_length,
        encode_batch_size=args.encode_batch_size,
        candidate_chunk=args.candidate_chunk,
        candidates=args.candidates,
        teacher_top=args.teacher_top,
        seed=args.seed + 1,
    )
    if args.prepare_only:
        summary = {
            'schema': f'{SCHEMA}_prepare_only_v1',
            'decision': 'dense_pools_prepared',
            'train_queries': len(train_pool.queries),
            'train_documents': len(train_pool.documents),
            'validation_queries': len(validation_pool.queries),
            'validation_documents': len(validation_pool.documents),
            'dimension': int(train_pool.documents.shape[1]),
        }
        (args.output_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        (args.output_dir / 'summary.md').write_text(
            '# M1600 Dense Pool Preparation\n\n'
            f"Decision: **{summary['decision']}**.\n\n"
            f"- train: {summary['train_queries']} queries / "
            f"{summary['train_documents']} documents\n"
            f"- validation: {summary['validation_queries']} queries / "
            f"{summary['validation_documents']} documents\n"
            f"- dimension: {summary['dimension']}\n",
            encoding='utf-8',
        )
        log('completed prepare-only dense pools')
        return 0
    dimension = train_pool.documents.shape[1]
    model = BalancedMultiCodePosting(
        dimension,
        groups=args.groups,
        keys_per_group=args.keys_per_group,
        adapter_rank=args.adapter_rank,
        seed=args.seed,
    ).to(device)
    model.initialize_codebooks(
        torch.from_numpy(train_pool.documents).to(device),
        samples=args.kmeans_samples,
        steps=args.kmeans_steps,
        seed=args.seed,
    )
    policies = parse_policies(args.query_policies)
    checkpoint_policy = (
        f'g{args.checkpoint_query_groups}_p{args.checkpoint_query_probes}'
    )
    initial_validation = evaluate_source(
        model,
        validation_pool,
        device=device,
        policies=policies,
    )
    if checkpoint_policy not in initial_validation:
        raise ValueError(f'missing checkpoint policy {checkpoint_policy}')
    save_checkpoint(
        args.output_dir / 'checkpoint-initial.pt',
        model,
        step=0,
        config=config,
        validation=initial_validation,
    )
    clearml_task = init_clearml(args)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    rng = np.random.default_rng(args.seed)
    best_step = 0
    best_score = checkpoint_score(initial_validation[checkpoint_policy])
    best_validation = initial_validation
    selected_trained = False
    start_time = time.monotonic()
    model.train()
    for step in range(1, args.max_steps + 1):
        query_indices = rng.integers(
            0,
            len(train_pool.queries),
            size=args.batch_size,
        )
        candidate_indices = train_pool.candidates[query_indices]
        balance_indices = rng.integers(
            0,
            len(train_pool.documents),
            size=args.balance_batch,
        )
        queries = torch.from_numpy(train_pool.queries[query_indices]).to(device)
        documents = torch.from_numpy(
            train_pool.documents[candidate_indices]
        ).to(device)
        balance_documents = torch.from_numpy(
            train_pool.documents[balance_indices]
        ).to(device)
        temperature = assignment_temperature(
            step,
            args.max_steps,
            args.assignment_temperature_start,
            args.assignment_temperature_end,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == 'cuda',
        ):
            loss, diagnostics = training_loss(
                model,
                queries,
                documents,
                balance_documents,
                config=config,
                temperature=temperature,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row = {
            'step': step,
            'temperature': temperature,
            'elapsed_seconds': time.monotonic() - start_time,
            **diagnostics,
        }
        if step == 1 or step % 10 == 0:
            write_jsonl(metrics_path, row)
            log(
                f"step={step} loss={diagnostics['loss']:.6f} "
                f"listwise={diagnostics['listwise']:.6f} "
                f"matches={diagnostics['hard_match_mean']:.4f}"
            )
        if clearml_task is not None:
            logger = clearml_task.get_logger()
            for name, value in diagnostics.items():
                logger.report_scalar('train', name, value, iteration=step)
        if step % args.eval_every != 0 and step != args.max_steps:
            continue
        model.eval()
        validation = evaluate_source(
            model,
            validation_pool,
            device=device,
            policies=policies,
        )
        current = validation[checkpoint_policy]
        write_jsonl(
            metrics_path,
            {'step': step, 'validation': validation},
        )
        score = checkpoint_score(current)
        improves = checkpoint_improves(
            current,
            initial_validation[checkpoint_policy],
        )
        log(
            f"validation step={step} o100="
            f"{current['dense_overlap_at_100']:.6f} o256="
            f"{current['dense_overlap_at_256']:.6f} reads="
            f"{current['posting_read_ratio']:.6f} max_df="
            f"{current['max_df_ratio']:.6f} improves={improves}"
        )
        if improves and (not selected_trained or score > best_score):
            best_step = step
            best_score = score
            best_validation = validation
            selected_trained = True
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                model,
                step=step,
                config=config,
                validation=validation,
            )
        model.train()
    if selected_trained:
        payload = torch.load(
            args.output_dir / 'checkpoint-selected.pt',
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(payload['model'])
    else:
        payload = torch.load(
            args.output_dir / 'checkpoint-initial.pt',
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(payload['model'])
        best_validation = initial_validation
    model.eval()
    selected_policy_name = select_validation_policy(best_validation)
    selected_groups, selected_probes = (
        int(value)
        for value in selected_policy_name.removeprefix('g').split('_p')
    )
    official: dict[str, Any] = {}
    if selected_trained and args.eval_data_root is not None:
        for dataset in (
            value.strip()
            for value in args.eval_datasets.split(',')
            if value.strip()
        ):
            pool = load_official_pool(
                dataset=dataset,
                data_root=args.eval_data_root,
                cache_dir=args.cache_dir,
                model_path=args.model_path,
                tokenizer=tokenizer,
                encoder=encoder,
                device=device,
                query_prefix=args.query_prefix,
                query_max_length=args.query_max_length,
                max_length=args.max_length,
                encode_batch_size=args.encode_batch_size,
                candidate_chunk=args.candidate_chunk,
            )
            qrels = load_qrels(
                args.eval_reference_root / dataset / 'quality_qrels.json',
                dataset,
            )
            official[dataset] = official_quality(
                pool,
                model,
                device=device,
                policy=(selected_groups, selected_probes),
                qrels=qrels,
            )
    official_fiqa = official.get('fiqa', {}).get('source', {})
    gate = {
        'selected_trained_checkpoint': selected_trained,
        'validation_improves_both': selected_trained,
        'fiqa_present': bool(official_fiqa),
        'fiqa_beats_m1565_o100': bool(
            official_fiqa
            and official_fiqa['dense_overlap_at_100']
            > M1565_ROUTE2048['dense_overlap_at_100']
        ),
        'fiqa_reads_at_most_0075': bool(
            official_fiqa
            and official_fiqa['posting_read_ratio'] <= 0.075
        ),
    }
    if official_fiqa:
        source_pool = load_official_pool(
            dataset='fiqa',
            data_root=args.eval_data_root,
            cache_dir=args.cache_dir,
            model_path=args.model_path,
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            query_prefix=args.query_prefix,
            query_max_length=args.query_max_length,
            max_length=args.max_length,
            encode_batch_size=args.encode_batch_size,
            candidate_chunk=args.candidate_chunk,
        )
        source_metrics = evaluate_source(
            model,
            source_pool,
            device=device,
            policies=((selected_groups, selected_probes),),
        )[selected_policy_name]
        official['fiqa']['source_capacity'] = source_metrics
        gate['fiqa_beats_m1565_o256'] = (
            source_metrics['dense_overlap_at_256']
            > M1565_ROUTE2048['dense_overlap_at_256']
        )
        gate['desired_dense_equivalence'] = (
            source_metrics['dense_overlap_at_100'] >= 0.95
            and source_metrics['dense_overlap_at_256'] >= 0.90
            and source_metrics['posting_read_ratio'] <= 0.30
        )
    else:
        gate['fiqa_beats_m1565_o256'] = False
        gate['desired_dense_equivalence'] = False
    continuation = all(
        gate[name]
        for name in (
            'selected_trained_checkpoint',
            'fiqa_beats_m1565_o100',
            'fiqa_beats_m1565_o256',
            'fiqa_reads_at_most_0075',
        )
    )
    decision = (
        'authorize_m1600b_cross_corpus'
        if continuation
        else 'stop_or_repair_m1600a'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': asdict(config),
        'checkpoint_policy': checkpoint_policy,
        'initial_validation': initial_validation,
        'selected_validation': best_validation,
        'selected_step': best_step,
        'selected_trained_checkpoint': selected_trained,
        'selected_policy': selected_policy_name,
        'official': official,
        'gate': gate,
        'artifacts': {
            'initial_checkpoint_sha256': sha256(
                args.output_dir / 'checkpoint-initial.pt'
            ),
            'selected_checkpoint_sha256': (
                sha256(args.output_dir / 'checkpoint-selected.pt')
                if selected_trained
                else None
            ),
        },
        'elapsed_seconds': time.monotonic() - start_time,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render_report(summary),
        encoding='utf-8',
    )
    if clearml_task is not None:
        clearml_task.upload_artifact(
            'summary',
            artifact_object=str(args.output_dir / 'summary.json'),
        )
        clearml_task.close()
    log(f'completed decision={decision}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
