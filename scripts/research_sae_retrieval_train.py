#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    TopKSAE,
    compute_idf,
    dense_rankings,
    ensure_dir,
    evaluate_rankings,
    latent_density_report,
    l2_normalize,
    load_embedding_records,
    qrels_from_queries,
    records_to_matrix,
    sparse_rankings,
    write_json,
    write_latent_records,
)


@dataclass(frozen=True)
class RetrievalTrainConfig:
    input_dim: int
    latent_dims: int
    active_dims: int
    query_active_dims: int
    separate_query_encoder: bool
    init_model_dir: str
    freeze_document_model: bool
    freeze_selection_state: bool
    skip_pseudo_pairs: bool
    normalize: str
    epochs: int
    batch_size: int
    reconstruction_batch_size: int
    learning_rate: float
    contrastive_weight: float
    listwise_weight: float
    listwise_temperature: float
    listwise_query_only: bool
    query_teacher_weight: float
    query_teacher_top_k: int
    query_teacher_sample_k: int
    query_teacher_temperature: float
    query_teacher_query_only: bool
    query_teacher_include_pseudo: bool
    query_teacher_pseudo_fraction: float
    query_selection_cost_weight: float
    query_selection_cost_power: float
    query_selection_warmup_epochs: int
    query_fanout_weight: float
    query_fanout_warmup_epochs: int
    reconstruction_weight: float
    activation_l1_weight: float
    load_balance_weight: float
    df_selection_weight: float
    df_selection_momentum: float
    df_selection_warmup_epochs: int
    df_selection_power: float
    df_selection_mask_ratio: float
    fanout_loss_weight: float
    fanout_loss_momentum: float
    fanout_loss_warmup_epochs: int
    fanout_loss_power: float
    temperature: float
    seed: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a retrieval-aware top-k SAE over dense embeddings.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument(
        '--pseudo-queries',
        type=Path,
        help=(
            'Optional query-prefixed document embeddings. Each pseudo query '
            'should use relevant_ids to point at its source document.'
        ),
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument(
        '--query-active-dims',
        type=int,
        default=0,
        help='Use fewer active dimensions for query-side sparse encoding.',
    )
    parser.add_argument(
        '--separate-query-encoder',
        action='store_true',
        help='Train a separate query-side encoder head over the same latents.',
    )
    parser.add_argument(
        '--init-model-dir',
        type=Path,
        help='Initialize the document SAE from an existing model directory.',
    )
    parser.add_argument(
        '--freeze-document-model',
        action='store_true',
        help='Freeze the document SAE and train only query-side parameters.',
    )
    parser.add_argument(
        '--freeze-selection-state',
        action='store_true',
        help='Keep loaded DF selection cost/mask fixed during training.',
    )
    parser.add_argument(
        '--skip-pseudo-pairs',
        action='store_true',
        help=(
            'Load pseudo queries for dense-neighborhood teaching, but do not '
            'add pseudo-query self-pairs to the contrastive pair loader.'
        ),
    )
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--reconstruction-batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--contrastive-weight', type=float, default=1.0)
    parser.add_argument(
        '--listwise-weight',
        type=float,
        default=0.0,
        help=(
            'Distill dense in-batch teacher score distributions into sparse '
            'query/document scores. Zero disables listwise distillation.'
        ),
    )
    parser.add_argument(
        '--listwise-temperature',
        type=float,
        default=0.05,
        help='Temperature for in-batch dense-teacher listwise distillation.',
    )
    parser.add_argument(
        '--listwise-query-only',
        action='store_true',
        help='Detach document scores for listwise loss in asymmetric mode.',
    )
    parser.add_argument(
        '--query-teacher-weight',
        type=float,
        default=0.0,
        help=(
            'Use dense top-k document lists to train query sparse scores. '
            'Zero disables query-teacher distillation.'
        ),
    )
    parser.add_argument(
        '--query-teacher-top-k',
        type=int,
        default=100,
        help='Dense top-k documents precomputed for each train query.',
    )
    parser.add_argument(
        '--query-teacher-sample-k',
        type=int,
        default=32,
        help='Candidate documents sampled from each dense teacher list.',
    )
    parser.add_argument(
        '--query-teacher-temperature',
        type=float,
        default=0.05,
        help='Temperature for dense top-k query-teacher distillation.',
    )
    parser.add_argument(
        '--query-teacher-query-only',
        action='store_true',
        help='Detach document sparse scores for query-teacher loss.',
    )
    parser.add_argument(
        '--query-teacher-include-pseudo',
        action='store_true',
        help='Use pseudo-query anchors in dense top-k query-teacher lists.',
    )
    parser.add_argument(
        '--query-teacher-pseudo-fraction',
        type=float,
        default=-1.0,
        help=(
            'Fixed fraction of query-teacher batches sampled from pseudo '
            'queries. Negative uses natural pooled sampling.'
        ),
    )
    parser.add_argument(
        '--query-selection-cost-weight',
        type=float,
        default=0.0,
        help=(
            'Subtract a query-only DF/candidate cost before selecting query '
            'top-k latents. Zero disables selection-time query budgeting.'
        ),
    )
    parser.add_argument(
        '--query-selection-cost-power',
        type=float,
        default=1.0,
        help='Exponent applied to normalized log-DF for query budget cost.',
    )
    parser.add_argument(
        '--query-selection-warmup-epochs',
        type=int,
        default=0,
        help='Train this many epochs before applying query selection cost.',
    )
    parser.add_argument(
        '--query-fanout-weight',
        type=float,
        default=0.0,
        help=(
            'Penalize query-side selected latents by document-frequency cost. '
            'This approximates a query candidate-budget penalty.'
        ),
    )
    parser.add_argument(
        '--query-fanout-warmup-epochs',
        type=int,
        default=1,
        help='Train this many epochs before applying query fanout loss.',
    )
    parser.add_argument('--reconstruction-weight', type=float, default=0.25)
    parser.add_argument('--activation-l1-weight', type=float, default=1.0e-4)
    parser.add_argument('--load-balance-weight', type=float, default=0.02)
    parser.add_argument(
        '--df-selection-weight',
        type=float,
        default=0.0,
        help=(
            'Subtract a document-frequency cost before selecting top-k '
            'latents. Zero disables the experimental selectivity penalty.'
        ),
    )
    parser.add_argument(
        '--df-selection-momentum',
        type=float,
        default=0.9,
        help='EMA momentum for the document-frequency selection cost.',
    )
    parser.add_argument(
        '--df-selection-warmup-epochs',
        type=int,
        default=1,
        help='Train this many epochs before applying DF selection cost.',
    )
    parser.add_argument(
        '--df-selection-power',
        type=float,
        default=1.0,
        help='Exponent applied to normalized log-DF before scaling cost.',
    )
    parser.add_argument(
        '--df-selection-mask-ratio',
        type=float,
        default=0.0,
        help=(
            'Hard-mask latents whose document-frequency ratio is at least '
            'this value after warmup. Zero disables the mask.'
        ),
    )
    parser.add_argument(
        '--fanout-loss-weight',
        type=float,
        default=0.0,
        help=(
            'Penalize selected activation mass by EMA document-frequency '
            'cost. Zero disables expected-postings regularization.'
        ),
    )
    parser.add_argument(
        '--fanout-loss-momentum',
        type=float,
        default=0.9,
        help='EMA momentum for expected-postings fanout cost.',
    )
    parser.add_argument(
        '--fanout-loss-warmup-epochs',
        type=int,
        default=1,
        help='Train this many epochs before applying fanout loss.',
    )
    parser.add_argument(
        '--fanout-loss-power',
        type=float,
        default=1.0,
        help='Exponent applied to normalized log-DF for fanout loss.',
    )
    parser.add_argument('--temperature', type=float, default=0.05)
    parser.add_argument(
        '--teacher-doc-neighbors',
        type=int,
        default=0,
        help='Add dense-teacher doc-doc nearest-neighbor pairs per document.',
    )
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--train-fraction', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--device', default='mps')
    return parser.parse_args()


def save_model(
    *,
    model: TopKSAE,
    config: RetrievalTrainConfig,
    output_dir: Path,
    selection_cost: np.ndarray | None = None,
    selection_blocked: np.ndarray | None = None,
    query_selection_cost: np.ndarray | None = None,
    query_encoder: nn.Linear | None = None,
) -> None:
    ensure_dir(output_dir)
    payload = {
        'config': asdict(config),
        'state_dict': model.state_dict(),
        'trainer': 'retrieval_aware_topk_sae',
    }
    if selection_cost is not None:
        payload['selection_cost'] = selection_cost.astype(np.float32)
    if selection_blocked is not None:
        payload['selection_blocked'] = selection_blocked.astype(bool)
    if query_selection_cost is not None:
        payload['query_selection_cost'] = query_selection_cost.astype(
            np.float32,
        )
    if query_encoder is not None:
        payload['query_encoder_state_dict'] = query_encoder.state_dict()
    torch.save(payload, output_dir / 'sae.pt')
    write_json(output_dir / 'config.json', asdict(config))


def positive_pairs(
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    train_query_indices: set[int],
    query_anchor_indices: dict[int, int],
) -> list[tuple[int, int]]:
    doc_index = {
        record.record_id: index
        for index, record in enumerate(documents)
    }
    pairs: list[tuple[int, int]] = []
    for query_index, query in enumerate(queries):
        if query_index not in train_query_indices:
            continue
        anchor_index = query_anchor_indices[query_index]
        for doc_id in query.relevant_ids or []:
            index = doc_index.get(doc_id)
            if index is not None:
                pairs.append((anchor_index, index))
    return pairs


def pseudo_query_pairs(
    documents: Sequence[EmbeddingRecord],
    pseudo_queries: Sequence[EmbeddingRecord],
    *,
    anchor_offset: int,
) -> list[tuple[int, int]]:
    doc_index = {
        document.record_id: index
        for index, document in enumerate(documents)
    }
    pairs = []
    for pseudo_index, query in enumerate(pseudo_queries):
        for doc_id in query.relevant_ids or []:
            if doc_id in doc_index:
                pairs.append((anchor_offset + pseudo_index, doc_index[doc_id]))
    return pairs


def dense_teacher_pairs(
    doc_matrix: np.ndarray,
    *,
    anchor_offset: int,
    neighbors: int,
) -> list[tuple[int, int]]:
    if neighbors <= 0:
        return []
    if neighbors >= doc_matrix.shape[0]:
        raise ValueError('--teacher-doc-neighbors is too large.')
    scores = doc_matrix @ doc_matrix.T
    np.fill_diagonal(scores, -np.inf)
    pairs: list[tuple[int, int]] = []
    for doc_index, row in enumerate(scores):
        top_indices = np.argpartition(row, -neighbors)[-neighbors:]
        top_indices = sorted(
            (int(index) for index in top_indices),
            key=lambda index: (-float(row[index]), index),
        )
        for positive_index in top_indices:
            pairs.append((anchor_offset + doc_index, positive_index))
    return pairs


def split_queries(
    queries: Sequence[EmbeddingRecord],
    *,
    train_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError('--train-fraction must be between 0 and 1.')
    indices = [
        index
        for index, query in enumerate(queries)
        if query.relevant_ids
    ]
    rng = random.Random(seed)
    rng.shuffle(indices)
    train_count = max(1, int(len(indices) * train_fraction))
    train_indices = sorted(indices[:train_count])
    test_indices = sorted(indices[train_count:])
    if not test_indices:
        raise ValueError('Query split produced no test queries.')
    return train_indices, test_indices


def sparse_unit(sparse: torch.Tensor) -> torch.Tensor:
    return F.normalize(sparse, p=2.0, dim=1, eps=1.0e-8)


def effective_query_active_dims(config: RetrievalTrainConfig) -> int:
    if config.query_active_dims <= 0:
        return config.active_dims
    return min(config.query_active_dims, config.active_dims)


def inbatch_listwise_loss(
    *,
    query_batch: torch.Tensor,
    positive_batch: torch.Tensor,
    query_unit: torch.Tensor,
    positive_unit: torch.Tensor,
    temperature: float,
    query_only: bool,
) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError('--listwise-temperature must be positive.')
    teacher_logits = (query_batch @ positive_batch.T) / temperature
    teacher_probs = F.softmax(teacher_logits.detach(), dim=1)
    if query_only:
        positive_unit = positive_unit.detach()
    student_logits = (query_unit @ positive_unit.T) / temperature
    student_log_probs = F.log_softmax(student_logits, dim=1)
    return F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction='batchmean',
    )


def dense_query_teacher_lists(
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    *,
    train_query_indices: Sequence[int],
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    query_vectors = query_matrix[list(train_query_indices)]
    return dense_teacher_lists_for_matrix(
        doc_matrix,
        query_vectors,
        top_k=top_k,
    )


def dense_teacher_lists_for_matrix(
    doc_matrix: np.ndarray,
    teacher_matrix: np.ndarray,
    *,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if top_k <= 0:
        raise ValueError('--query-teacher-top-k must be positive.')
    if top_k > doc_matrix.shape[0]:
        raise ValueError('--query-teacher-top-k exceeds document count.')
    scores = teacher_matrix @ doc_matrix.T
    selected = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
    selected_scores = np.take_along_axis(scores, selected, axis=1)
    order = np.argsort(-selected_scores, axis=1)
    selected = np.take_along_axis(selected, order, axis=1)
    selected_scores = np.take_along_axis(selected_scores, order, axis=1)
    return selected.astype(np.int64), selected_scores.astype(np.float32)


def sample_query_teacher_indices(
    *,
    batch_size: int,
    total_count: int,
    real_count: int,
    pseudo_fraction: float,
) -> torch.Tensor:
    if total_count <= 0:
        raise ValueError('query teacher matrix is empty.')
    pseudo_count = total_count - real_count
    if pseudo_fraction < 0.0 or real_count <= 0 or pseudo_count <= 0:
        return torch.randint(low=0, high=total_count, size=(batch_size,))

    pseudo_rows = int(round(batch_size * pseudo_fraction))
    pseudo_rows = max(0, min(batch_size, pseudo_rows))
    real_rows = batch_size - pseudo_rows
    parts = []
    if real_rows > 0:
        parts.append(torch.randint(low=0, high=real_count, size=(real_rows,)))
    if pseudo_rows > 0:
        pseudo_indices = torch.randint(
            low=0,
            high=pseudo_count,
            size=(pseudo_rows,),
        )
        parts.append(pseudo_indices + real_count)
    indices = torch.cat(parts) if len(parts) > 1 else parts[0]
    order = torch.randperm(indices.shape[0])
    return indices[order]


def query_teacher_loss(
    *,
    model: TopKSAE,
    query_encoder: nn.Module | None,
    query_batch: torch.Tensor,
    candidate_docs: torch.Tensor,
    teacher_scores: torch.Tensor,
    query_selection_cost: torch.Tensor | None,
    document_selection_cost: torch.Tensor | None,
    selection_blocked: torch.Tensor | None,
    query_active_dims: int,
    document_active_dims: int,
    temperature: float,
    query_only: bool,
) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError('--query-teacher-temperature must be positive.')
    batch_size, candidate_count, input_dim = candidate_docs.shape
    query_sparse = encode_topk_with_selection_cost(
        model,
        query_batch,
        query_selection_cost,
        selection_blocked,
        query_active_dims,
        query_encoder,
    )
    doc_sparse = encode_topk_with_selection_cost(
        model,
        candidate_docs.reshape(batch_size * candidate_count, input_dim),
        document_selection_cost,
        selection_blocked,
        document_active_dims,
    )
    query_unit = sparse_unit(query_sparse)
    doc_unit = sparse_unit(doc_sparse).reshape(
        batch_size,
        candidate_count,
        -1,
    )
    if query_only:
        doc_unit = doc_unit.detach()
    student_logits = torch.sum(
        query_unit.unsqueeze(1) * doc_unit,
        dim=2,
    ) / temperature
    teacher_probs = F.softmax(teacher_scores.detach() / temperature, dim=1)
    return F.kl_div(
        F.log_softmax(student_logits, dim=1),
        teacher_probs,
        reduction='batchmean',
    )


def load_model_payload(model_dir: str, *, device: str) -> dict[str, Any] | None:
    if not model_dir:
        return None
    return torch.load(
        Path(model_dir) / 'sae.pt',
        map_location=torch.device(device),
        weights_only=False,
    )


def load_optional_state_vector(
    payload: dict[str, Any] | None,
    key: str,
    *,
    size: int,
    dtype: torch.dtype,
    device: str,
) -> torch.Tensor | None:
    if payload is None or key not in payload:
        return None
    array = np.asarray(payload[key])
    if array.shape != (size,):
        raise ValueError(f'Loaded {key} has unexpected shape: {array.shape}')
    return torch.as_tensor(array, dtype=dtype, device=device)


def load_balance_loss(sparse: torch.Tensor) -> torch.Tensor:
    row_mass = torch.sum(torch.relu(sparse), dim=1, keepdim=True)
    row_mass = torch.clamp(row_mass, min=1.0e-8)
    active = torch.relu(sparse) / row_mass
    load = torch.mean(active, dim=0)
    # Penalize overused dimensions. This is a light proxy for a future
    # document-frequency regularizer. Use activation mass instead of a hard
    # `(sparse > 0)` mask so the penalty has a useful gradient.
    return torch.mean(load * load) * sparse.shape[1]


def fanout_loss(
    sparse: torch.Tensor,
    fanout_cost: torch.Tensor | None,
) -> torch.Tensor:
    if fanout_cost is None:
        return sparse.new_zeros(())
    mass = torch.relu(sparse)
    row_mass = torch.sum(mass, dim=1).clamp_min(1.0e-8)
    weighted = mass * fanout_cost.to(sparse.device).view(1, -1)
    # This is a differentiable proxy for expected postings fanout. It does not
    # directly change top-k membership, but it pushes selected high-DF
    # activations down so later epochs can replace them with cheaper latents.
    return torch.mean(torch.sum(weighted, dim=1) / row_mass)


def encode_topk_with_selection_cost(
    model: TopKSAE,
    x: torch.Tensor,
    selection_cost: torch.Tensor | None,
    selection_blocked: torch.Tensor | None = None,
    active_dims: int | None = None,
    encoder: nn.Module | None = None,
) -> torch.Tensor:
    active_encoder = encoder if encoder is not None else model.encoder
    activations = torch.relu(active_encoder(x))
    if selection_cost is None:
        selection_scores = activations
    else:
        # The cost changes which latents are selected, not their final
        # activation weight. That keeps retrieval scores comparable while
        # discouraging high-fanout dimensions from occupying the top-k slots.
        selection_scores = activations - selection_cost.to(x.device)
    if selection_blocked is not None:
        blocked = selection_blocked.to(x.device).view(1, -1)
        selection_scores = selection_scores.masked_fill(blocked, -torch.inf)
    requested_dims = active_dims if active_dims is not None else model.active_dims
    k = min(requested_dims, activations.shape[-1])
    _, indices = torch.topk(selection_scores, k=k, dim=-1)
    values = torch.gather(activations, dim=-1, index=indices)
    sparse = torch.zeros_like(activations)
    return sparse.scatter(dim=-1, index=indices, src=values)


def encode_anchor_batch_with_selection_cost(
    model: TopKSAE,
    x: torch.Tensor,
    anchor_indices: torch.Tensor,
    *,
    doc_anchor_offset: int,
    query_selection_cost: torch.Tensor | None,
    document_selection_cost: torch.Tensor | None,
    selection_blocked: torch.Tensor | None,
    query_active_dims: int,
    document_active_dims: int,
    query_encoder: nn.Module | None,
) -> torch.Tensor:
    if query_encoder is None:
        return encode_topk_with_selection_cost(
            model,
            x,
            document_selection_cost,
            selection_blocked,
            document_active_dims,
        )

    anchor_indices = anchor_indices.to(x.device)
    query_rows = anchor_indices < doc_anchor_offset
    document_rows = torch.logical_not(query_rows)
    sparse = x.new_zeros((x.shape[0], model.latent_dims))

    # In asymmetric Snowflake-style training, real/pseudo queries and
    # document-teacher anchors live in different dense embedding distributions.
    # Route each anchor through the matching sparse encoder instead of forcing
    # document anchors through the query head.
    if bool(torch.any(query_rows).detach().cpu()):
        positions = torch.nonzero(query_rows, as_tuple=True)[0]
        sparse[positions] = encode_topk_with_selection_cost(
            model,
            x[positions],
            query_selection_cost,
            selection_blocked,
            query_active_dims,
            query_encoder,
        )
    if bool(torch.any(document_rows).detach().cpu()):
        positions = torch.nonzero(document_rows, as_tuple=True)[0]
        sparse[positions] = encode_topk_with_selection_cost(
            model,
            x[positions],
            document_selection_cost,
            selection_blocked,
            document_active_dims,
        )
    return sparse


def reconstruction_with_selection_cost(
    model: TopKSAE,
    x: torch.Tensor,
    selection_cost: torch.Tensor | None,
    selection_blocked: torch.Tensor | None = None,
    active_dims: int | None = None,
    encoder: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    sparse = encode_topk_with_selection_cost(
        model,
        x,
        selection_cost,
        selection_blocked,
        active_dims,
        encoder,
    )
    return model.decoder(sparse), sparse


def selection_cost_summary(cost: np.ndarray) -> dict[str, Any]:
    if cost.size == 0:
        return {
            'dimensions': 0,
            'non_zero': 0,
            'mean': 0.0,
            'max': 0.0,
            'p95': 0.0,
        }
    return {
        'dimensions': int(cost.size),
        'non_zero': int(np.count_nonzero(cost)),
        'mean': float(np.mean(cost)),
        'max': float(np.max(cost)),
        'p95': float(np.quantile(cost, 0.95)),
    }


def selection_blocked_summary(blocked: np.ndarray) -> dict[str, Any]:
    if blocked.size == 0:
        return {'dimensions': 0, 'blocked': 0, 'blocked_ratio': 0.0}
    count = int(np.count_nonzero(blocked))
    return {
        'dimensions': int(blocked.size),
        'blocked': count,
        'blocked_ratio': count / float(blocked.size),
    }


def estimate_selection_df(
    *,
    model: TopKSAE,
    matrix: np.ndarray,
    selection_cost: torch.Tensor | None,
    selection_blocked: torch.Tensor | None,
    active_dims: int | None,
    encoder: nn.Module | None = None,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    counts = np.zeros(model.latent_dims, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, matrix.shape[0], batch_size):
            end = min(start + batch_size, matrix.shape[0])
            batch = torch.from_numpy(matrix[start:end]).to(device)
            sparse = encode_topk_with_selection_cost(
                model,
                batch,
                selection_cost,
                selection_blocked,
                active_dims,
                encoder,
            )
            selected = sparse > 0.0
            counts += selected.detach().cpu().numpy().sum(axis=0)

    doc_count = max(int(matrix.shape[0]), 1)
    df_ratio = counts / float(doc_count)
    active = counts[counts > 0.0]
    report = {
        'documents': doc_count,
        'unique_dimensions': int(active.size),
        'mean_df': float(np.mean(active)) if active.size else 0.0,
        'max_df': float(np.max(active)) if active.size else 0.0,
        'mean_df_ratio': (
            float(np.mean(active) / doc_count)
            if active.size
            else 0.0
        ),
        'max_df_ratio': (
            float(np.max(active) / doc_count)
            if active.size
            else 0.0
        ),
    }
    return df_ratio.astype(np.float32), report


def build_df_selection_cost(
    *,
    df_ratio: np.ndarray,
    doc_count: int,
    weight: float,
    power: float,
) -> np.ndarray:
    if weight <= 0.0:
        return np.zeros_like(df_ratio, dtype=np.float32)
    if power <= 0.0:
        raise ValueError('--df-selection-power must be positive.')
    return weight * build_normalized_df_cost(
        df_ratio=df_ratio,
        doc_count=doc_count,
        power=power,
    )


def build_query_selection_cost(
    *,
    df_ratio: np.ndarray,
    doc_count: int,
    weight: float,
    power: float,
) -> np.ndarray:
    if weight <= 0.0:
        return np.zeros_like(df_ratio, dtype=np.float32)
    return weight * build_normalized_df_cost(
        df_ratio=df_ratio,
        doc_count=doc_count,
        power=power,
    )


def build_normalized_df_cost(
    *,
    df_ratio: np.ndarray,
    doc_count: int,
    power: float,
) -> np.ndarray:
    if power <= 0.0:
        raise ValueError('DF cost power must be positive.')
    scale = math.log1p(max(doc_count, 1))
    normalized_log_df = np.log1p(df_ratio * float(doc_count)) / scale
    if power != 1.0:
        normalized_log_df = np.power(normalized_log_df, power)
    return normalized_log_df.astype(np.float32)


def encode_latents_with_selection_cost(
    records: Sequence[EmbeddingRecord],
    model: TopKSAE,
    *,
    batch_size: int,
    normalize: str,
    selection_cost: torch.Tensor | None,
    selection_blocked: torch.Tensor | None,
    active_dims: int | None,
    encoder: nn.Module | None = None,
    device: str,
) -> list[LatentRecord]:
    embeddings = records_to_matrix(records)
    if normalize == 'l2':
        embeddings = l2_normalize(embeddings)
    elif normalize != 'none':
        raise ValueError(f'Unsupported normalization: {normalize}')

    latents: list[LatentRecord] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            end = min(start + batch_size, len(records))
            batch = torch.from_numpy(embeddings[start:end]).to(device)
            sparse = encode_topk_with_selection_cost(
                model,
                batch,
                selection_cost,
                selection_blocked,
                active_dims,
                encoder,
            ).detach().cpu().numpy()
            for offset, vector in enumerate(sparse):
                row = records[start + offset]
                nz = np.flatnonzero(vector > 0.0)
                weights = vector[nz].astype(np.float32)
                order = np.argsort(nz)
                dims = [int(nz[i]) for i in order]
                values = [float(weights[i]) for i in order]
                norm = float(np.linalg.norm(weights))
                latents.append(
                    LatentRecord(
                        record_id=row.record_id,
                        dimensions=dims,
                        weights=values,
                        norm=norm,
                        metadata=row.metadata,
                    )
                )
    return latents


def train_retrieval_sae(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    pseudo_queries: Sequence[EmbeddingRecord],
    config: RetrievalTrainConfig,
    train_query_indices: set[int],
    teacher_doc_neighbors: int,
    output_dir: Path,
    device: str,
) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)

    doc_matrix = records_to_matrix(documents)
    query_matrix = records_to_matrix(queries)
    if config.normalize == 'l2':
        doc_matrix = l2_normalize(doc_matrix)
        query_matrix = l2_normalize(query_matrix)
    elif config.normalize != 'none':
        raise ValueError(f'Unsupported normalization: {config.normalize}')
    if config.query_active_dims < 0:
        raise ValueError('--query-active-dims must be non-negative.')
    if config.query_active_dims > config.active_dims:
        raise ValueError('--query-active-dims cannot exceed --active-dims.')
    if config.freeze_document_model and not config.separate_query_encoder:
        raise ValueError(
            '--freeze-document-model requires --separate-query-encoder.'
        )
    if config.listwise_weight < 0.0:
        raise ValueError('--listwise-weight must be non-negative.')
    if config.listwise_temperature <= 0.0:
        raise ValueError('--listwise-temperature must be positive.')
    if config.listwise_query_only and not config.separate_query_encoder:
        raise ValueError(
            '--listwise-query-only requires --separate-query-encoder.'
        )
    if config.query_teacher_weight < 0.0:
        raise ValueError('--query-teacher-weight must be non-negative.')
    if config.query_teacher_weight > 0.0:
        if config.query_teacher_top_k <= 0:
            raise ValueError('--query-teacher-top-k must be positive.')
        if config.query_teacher_sample_k <= 0:
            raise ValueError('--query-teacher-sample-k must be positive.')
        if config.query_teacher_sample_k > config.query_teacher_top_k:
            raise ValueError(
                '--query-teacher-sample-k cannot exceed '
                '--query-teacher-top-k.'
            )
        if config.query_teacher_temperature <= 0.0:
            raise ValueError('--query-teacher-temperature must be positive.')
    if config.query_teacher_query_only and not config.separate_query_encoder:
        raise ValueError(
            '--query-teacher-query-only requires --separate-query-encoder.'
        )
    if not -1.0 <= config.query_teacher_pseudo_fraction <= 1.0:
        raise ValueError(
            '--query-teacher-pseudo-fraction must be between -1 and 1.'
        )
    if config.query_selection_cost_weight < 0.0:
        raise ValueError(
            '--query-selection-cost-weight must be non-negative.'
        )
    if config.query_selection_cost_power <= 0.0:
        raise ValueError('--query-selection-cost-power must be positive.')
    if config.query_selection_warmup_epochs < 0:
        raise ValueError(
            '--query-selection-warmup-epochs must be non-negative.'
        )
    if config.query_fanout_weight < 0.0:
        raise ValueError('--query-fanout-weight must be non-negative.')
    if config.query_fanout_warmup_epochs < 0:
        raise ValueError(
            '--query-fanout-warmup-epochs must be non-negative.'
        )
    if config.df_selection_weight < 0.0:
        raise ValueError('--df-selection-weight must be non-negative.')
    if not 0.0 <= config.df_selection_momentum < 1.0:
        raise ValueError('--df-selection-momentum must be in [0, 1).')
    if config.df_selection_warmup_epochs < 0:
        raise ValueError('--df-selection-warmup-epochs must be non-negative.')
    if not 0.0 <= config.df_selection_mask_ratio <= 1.0:
        raise ValueError('--df-selection-mask-ratio must be in [0, 1].')
    if config.fanout_loss_weight < 0.0:
        raise ValueError('--fanout-loss-weight must be non-negative.')
    if not 0.0 <= config.fanout_loss_momentum < 1.0:
        raise ValueError('--fanout-loss-momentum must be in [0, 1).')
    if config.fanout_loss_warmup_epochs < 0:
        raise ValueError('--fanout-loss-warmup-epochs must be non-negative.')
    if config.fanout_loss_power <= 0.0:
        raise ValueError('--fanout-loss-power must be positive.')

    train_query_list = sorted(train_query_indices)
    query_anchor_indices = {
        query_index: position
        for position, query_index in enumerate(train_query_list)
    }
    qrel_pairs = positive_pairs(
        documents,
        queries,
        train_query_indices,
        query_anchor_indices,
    )
    anchor_parts = [query_matrix[train_query_list]]
    pseudo_matrix = np.empty((0, config.input_dim), dtype=np.float32)
    pseudo_pairs: list[tuple[int, int]] = []
    if pseudo_queries:
        pseudo_matrix = records_to_matrix(pseudo_queries)
        if config.normalize == 'l2':
            pseudo_matrix = l2_normalize(pseudo_matrix)
        pseudo_anchor_offset = len(train_query_list)
        anchor_parts.append(pseudo_matrix)
        if not config.skip_pseudo_pairs:
            pseudo_pairs = pseudo_query_pairs(
                documents,
                pseudo_queries,
                anchor_offset=pseudo_anchor_offset,
            )
    doc_anchor_offset = len(train_query_list) + len(pseudo_queries)
    if teacher_doc_neighbors > 0:
        anchor_parts.append(doc_matrix)
    teacher_pairs = dense_teacher_pairs(
        doc_matrix,
        anchor_offset=doc_anchor_offset,
        neighbors=teacher_doc_neighbors,
    )
    pairs = qrel_pairs + pseudo_pairs + teacher_pairs
    if not pairs:
        raise ValueError('No query/document positive pairs found.')

    model = TopKSAE(
        input_dim=config.input_dim,
        latent_dims=config.latent_dims,
        active_dims=config.active_dims,
    ).to(device)
    init_payload = load_model_payload(config.init_model_dir, device=device)
    if init_payload is not None:
        init_config = init_payload.get('config', {})
        if int(init_config.get('input_dim', config.input_dim)) != config.input_dim:
            raise ValueError('Loaded model input_dim does not match config.')
        if int(init_config.get('latent_dims', config.latent_dims)) != (
            config.latent_dims
        ):
            raise ValueError('Loaded model latent_dims does not match config.')
        model.load_state_dict(init_payload['state_dict'])
    query_encoder: nn.Linear | None = None
    if config.separate_query_encoder:
        query_encoder = nn.Linear(
            config.input_dim,
            config.latent_dims,
        ).to(device)
        query_encoder.load_state_dict(model.encoder.state_dict())
    if config.freeze_document_model:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    optimizer_params = list(model.parameters())
    if query_encoder is not None:
        optimizer_params.extend(query_encoder.parameters())
    optimizer_params = [
        parameter
        for parameter in optimizer_params
        if parameter.requires_grad
    ]
    if not optimizer_params:
        raise ValueError('No trainable parameters remain.')
    optimizer = torch.optim.AdamW(
        optimizer_params,
        lr=config.learning_rate,
        weight_decay=1.0e-5,
    )

    pair_tensor = torch.tensor(pairs, dtype=torch.long)
    pair_loader = DataLoader(
        TensorDataset(pair_tensor),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )
    train_query_matrix = query_matrix[sorted(train_query_indices)]
    recon_matrix = np.concatenate([doc_matrix, train_query_matrix], axis=0)
    anchor_matrix = np.concatenate(anchor_parts, axis=0)
    recon_tensor = torch.from_numpy(recon_matrix.astype(np.float32))
    anchor_tensor = torch.from_numpy(anchor_matrix.astype(np.float32))
    doc_tensor = torch.from_numpy(doc_matrix.astype(np.float32))
    query_teacher_matrix = train_query_matrix
    query_teacher_real_count = int(train_query_matrix.shape[0])
    if config.query_teacher_include_pseudo and pseudo_matrix.shape[0] > 0:
        query_teacher_matrix = np.concatenate(
            [train_query_matrix, pseudo_matrix],
            axis=0,
        )
    query_teacher_tensor = torch.from_numpy(
        query_teacher_matrix.astype(np.float32),
    )
    query_teacher_doc_indices: torch.Tensor | None = None
    query_teacher_scores: torch.Tensor | None = None
    if config.query_teacher_weight > 0.0:
        teacher_indices, teacher_scores = dense_teacher_lists_for_matrix(
            doc_matrix,
            query_teacher_matrix,
            top_k=config.query_teacher_top_k,
        )
        query_teacher_doc_indices = torch.from_numpy(teacher_indices)
        query_teacher_scores = torch.from_numpy(teacher_scores)
    selection_cost = torch.zeros(
        config.latent_dims,
        dtype=torch.float32,
        device=device,
    )
    selection_blocked = torch.zeros(
        config.latent_dims,
        dtype=torch.bool,
        device=device,
    )
    loaded_selection_cost = load_optional_state_vector(
        init_payload,
        'selection_cost',
        size=config.latent_dims,
        dtype=torch.float32,
        device=device,
    )
    if loaded_selection_cost is not None:
        selection_cost.copy_(loaded_selection_cost)
    loaded_selection_blocked = load_optional_state_vector(
        init_payload,
        'selection_blocked',
        size=config.latent_dims,
        dtype=torch.bool,
        device=device,
    )
    if loaded_selection_blocked is not None:
        selection_blocked.copy_(loaded_selection_blocked)
    fanout_cost = torch.zeros(
        config.latent_dims,
        dtype=torch.float32,
        device=device,
    )
    query_selection_cost = torch.zeros(
        config.latent_dims,
        dtype=torch.float32,
        device=device,
    )
    use_selection_cost = config.df_selection_weight > 0.0
    use_selection_mask = config.df_selection_mask_ratio > 0.0
    use_fanout_loss = config.fanout_loss_weight > 0.0
    use_query_fanout_loss = config.query_fanout_weight > 0.0
    use_query_selection_cost = config.query_selection_cost_weight > 0.0
    use_listwise = config.listwise_weight > 0.0
    use_query_teacher = config.query_teacher_weight > 0.0
    use_selection_control = use_selection_cost or use_selection_mask
    use_fanout_tracking = use_fanout_loss or use_query_fanout_loss
    use_df_tracking = (
        use_selection_control
        or use_fanout_tracking
        or use_query_selection_cost
    )
    query_active_dims = effective_query_active_dims(config)

    if use_query_selection_cost:
        df_ratio, _ = estimate_selection_df(
            model=model,
            matrix=doc_matrix,
            selection_cost=selection_cost if use_selection_cost else None,
            selection_blocked=(
                selection_blocked
                if use_selection_mask
                else None
            ),
            active_dims=config.active_dims,
            batch_size=config.reconstruction_batch_size,
            device=device,
        )
        next_cost = build_query_selection_cost(
            df_ratio=df_ratio,
            doc_count=doc_matrix.shape[0],
            weight=config.query_selection_cost_weight,
            power=config.query_selection_cost_power,
        )
        query_selection_cost.copy_(torch.from_numpy(next_cost).to(device))

    started = time.perf_counter()
    epoch_metrics: list[dict[str, Any]] = []
    for epoch in range(config.epochs):
        active_selection_cost = None
        if use_selection_cost and epoch >= config.df_selection_warmup_epochs:
            active_selection_cost = selection_cost
        active_query_selection_cost = active_selection_cost
        if (
            use_query_selection_cost
            and epoch >= config.query_selection_warmup_epochs
        ):
            active_query_selection_cost = query_selection_cost
        active_selection_blocked = None
        if use_selection_mask and epoch >= config.df_selection_warmup_epochs:
            active_selection_blocked = selection_blocked
        active_fanout_cost = None
        if (
            use_fanout_tracking
            and epoch >= config.fanout_loss_warmup_epochs
        ):
            active_fanout_cost = fanout_cost
        losses = []
        contrastive_losses = []
        listwise_losses = []
        query_teacher_losses = []
        reconstruction_losses = []
        load_losses = []
        fanout_losses = []
        query_fanout_losses = []
        active_counts = []
        for (batch_pairs,) in pair_loader:
            query_batch = anchor_tensor[batch_pairs[:, 0]].to(device)
            positive_batch = doc_tensor[batch_pairs[:, 1]].to(device)

            recon_indices = torch.randint(
                low=0,
                high=recon_tensor.shape[0],
                size=(config.reconstruction_batch_size,),
            )
            recon_batch = recon_tensor[recon_indices].to(device)

            optimizer.zero_grad(set_to_none=True)

            anchor_sparse = encode_anchor_batch_with_selection_cost(
                model,
                query_batch,
                batch_pairs[:, 0],
                doc_anchor_offset=doc_anchor_offset,
                query_selection_cost=active_query_selection_cost,
                document_selection_cost=active_selection_cost,
                selection_blocked=active_selection_blocked,
                query_active_dims=query_active_dims,
                document_active_dims=config.active_dims,
                query_encoder=query_encoder,
            )
            positive_sparse = encode_topk_with_selection_cost(
                model,
                positive_batch,
                active_selection_cost,
                active_selection_blocked,
                config.active_dims,
            )
            anchor_unit = sparse_unit(anchor_sparse)
            positive_unit = sparse_unit(positive_sparse)
            logits = (anchor_unit @ positive_unit.T) / config.temperature
            labels = torch.arange(logits.shape[0], device=device)
            contrastive_loss = 0.5 * (
                F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.T, labels)
            )
            listwise_loss = anchor_sparse.new_zeros(())
            if use_listwise:
                listwise_loss = inbatch_listwise_loss(
                    query_batch=query_batch,
                    positive_batch=positive_batch,
                    query_unit=anchor_unit,
                    positive_unit=positive_unit,
                    temperature=config.listwise_temperature,
                    query_only=config.listwise_query_only,
                )
            batch_query_teacher_loss = anchor_sparse.new_zeros(())
            batch_query_fanout_loss = anchor_sparse.new_zeros(())
            query_fanout_terms = []
            if (
                use_query_fanout_loss
                and epoch >= config.query_fanout_warmup_epochs
            ):
                query_rows = batch_pairs[:, 0] < doc_anchor_offset
                if bool(torch.any(query_rows).detach().cpu()):
                    query_fanout_terms.append(
                        fanout_loss(
                            anchor_sparse[
                                query_rows.to(anchor_sparse.device)
                            ],
                            active_fanout_cost,
                        )
                    )
            if use_query_teacher:
                assert query_teacher_doc_indices is not None
                assert query_teacher_scores is not None
                teacher_query_indices = sample_query_teacher_indices(
                    batch_size=query_batch.shape[0],
                    total_count=query_teacher_tensor.shape[0],
                    real_count=query_teacher_real_count,
                    pseudo_fraction=config.query_teacher_pseudo_fraction,
                )
                candidate_doc_indices = query_teacher_doc_indices[
                    teacher_query_indices,
                    :config.query_teacher_sample_k,
                ]
                candidate_scores = query_teacher_scores[
                    teacher_query_indices,
                    :config.query_teacher_sample_k,
                ].to(device)
                candidate_docs = doc_tensor[candidate_doc_indices.reshape(-1)]
                candidate_docs = candidate_docs.reshape(
                    query_batch.shape[0],
                    config.query_teacher_sample_k,
                    -1,
                ).to(device)
                teacher_queries = query_teacher_tensor[
                    teacher_query_indices
                ].to(device)
                batch_query_teacher_loss = query_teacher_loss(
                    model=model,
                    query_encoder=query_encoder,
                    query_batch=teacher_queries,
                    candidate_docs=candidate_docs,
                    teacher_scores=candidate_scores,
                    query_selection_cost=active_query_selection_cost,
                    document_selection_cost=active_selection_cost,
                    selection_blocked=active_selection_blocked,
                    query_active_dims=query_active_dims,
                    document_active_dims=config.active_dims,
                    temperature=config.query_teacher_temperature,
                    query_only=config.query_teacher_query_only,
                )
                if (
                    use_query_fanout_loss
                    and epoch >= config.query_fanout_warmup_epochs
                ):
                    teacher_query_sparse = encode_topk_with_selection_cost(
                        model,
                        teacher_queries,
                        active_query_selection_cost,
                        active_selection_blocked,
                        query_active_dims,
                        query_encoder,
                    )
                    query_fanout_terms.append(
                        fanout_loss(
                            teacher_query_sparse,
                            active_fanout_cost,
                        )
                    )
            if query_fanout_terms:
                batch_query_fanout_loss = torch.mean(
                    torch.stack(query_fanout_terms)
                )

            reconstruction, recon_sparse = reconstruction_with_selection_cost(
                model,
                recon_batch,
                active_selection_cost,
                active_selection_blocked,
                config.active_dims,
            )
            reconstruction_loss = torch.mean(
                (reconstruction - recon_batch) ** 2
            )
            activation_l1 = (
                torch.mean(torch.abs(anchor_sparse))
                + torch.mean(torch.abs(positive_sparse))
                + torch.mean(torch.abs(recon_sparse))
            ) / 3.0
            balance_loss = (
                load_balance_loss(anchor_sparse)
                + load_balance_loss(positive_sparse)
                + load_balance_loss(recon_sparse)
            ) / 3.0
            batch_fanout_loss = (
                fanout_loss(anchor_sparse, active_fanout_cost)
                + fanout_loss(positive_sparse, active_fanout_cost)
                + fanout_loss(recon_sparse, active_fanout_cost)
            ) / 3.0

            loss = (
                config.contrastive_weight * contrastive_loss
                + config.listwise_weight * listwise_loss
                + config.query_teacher_weight * batch_query_teacher_loss
                + config.reconstruction_weight * reconstruction_loss
                + config.activation_l1_weight * activation_l1
                + config.load_balance_weight * balance_loss
                + config.fanout_loss_weight * batch_fanout_loss
                + config.query_fanout_weight * batch_query_fanout_loss
            )
            loss.backward()
            optimizer.step()

            losses.append(float(loss.detach().cpu()))
            contrastive_losses.append(float(contrastive_loss.detach().cpu()))
            listwise_losses.append(float(listwise_loss.detach().cpu()))
            query_teacher_losses.append(
                float(batch_query_teacher_loss.detach().cpu())
            )
            reconstruction_losses.append(
                float(reconstruction_loss.detach().cpu())
            )
            load_losses.append(float(balance_loss.detach().cpu()))
            fanout_losses.append(float(batch_fanout_loss.detach().cpu()))
            query_fanout_losses.append(
                float(batch_query_fanout_loss.detach().cpu())
            )
            active = torch.count_nonzero(
                anchor_sparse,
                dim=1,
            ).float().mean()
            active_counts.append(float(active.detach().cpu()))

        df_report: dict[str, Any] = {}
        if use_df_tracking:
            df_ratio, df_report = estimate_selection_df(
                model=model,
                matrix=doc_matrix,
                selection_cost=active_selection_cost,
                selection_blocked=active_selection_blocked,
                active_dims=config.active_dims,
                batch_size=config.reconstruction_batch_size,
                device=device,
            )
            if (
                use_selection_cost
                and not config.freeze_selection_state
                and epoch + 1 >= config.df_selection_warmup_epochs
            ):
                next_cost = build_df_selection_cost(
                    df_ratio=df_ratio,
                    doc_count=doc_matrix.shape[0],
                    weight=config.df_selection_weight,
                    power=config.df_selection_power,
                )
                next_cost_tensor = torch.from_numpy(next_cost).to(device)
                selection_cost.mul_(config.df_selection_momentum)
                selection_cost.add_(
                    next_cost_tensor,
                    alpha=1.0 - config.df_selection_momentum,
                )
            if (
                use_selection_mask
                and not config.freeze_selection_state
                and epoch + 1 >= config.df_selection_warmup_epochs
            ):
                next_blocked = torch.from_numpy(
                    df_ratio >= config.df_selection_mask_ratio,
                ).to(device)
                # Keep high-DF masks sticky. Otherwise a global latent can
                # oscillate between masked and unmasked states across epochs.
                selection_blocked.logical_or_(next_blocked)
            if use_fanout_tracking and (
                epoch + 1 >= config.fanout_loss_warmup_epochs
            ):
                next_fanout = build_normalized_df_cost(
                    df_ratio=df_ratio,
                    doc_count=doc_matrix.shape[0],
                    power=config.fanout_loss_power,
                )
                next_fanout_tensor = torch.from_numpy(next_fanout).to(device)
                fanout_cost.mul_(config.fanout_loss_momentum)
                fanout_cost.add_(
                    next_fanout_tensor,
                    alpha=1.0 - config.fanout_loss_momentum,
                )
            if use_query_selection_cost:
                next_query_cost = build_query_selection_cost(
                    df_ratio=df_ratio,
                    doc_count=doc_matrix.shape[0],
                    weight=config.query_selection_cost_weight,
                    power=config.query_selection_cost_power,
                )
                query_selection_cost.copy_(
                    torch.from_numpy(next_query_cost).to(device)
                )

        epoch_record = {
            'epoch': epoch + 1,
            'loss': statistics.fmean(losses),
            'contrastive_loss': statistics.fmean(contrastive_losses),
            'listwise_loss': statistics.fmean(listwise_losses),
            'query_teacher_loss': statistics.fmean(query_teacher_losses),
            'reconstruction_loss': statistics.fmean(
                reconstruction_losses
            ),
            'load_balance_loss': statistics.fmean(load_losses),
            'fanout_loss': statistics.fmean(fanout_losses),
            'query_fanout_loss': statistics.fmean(query_fanout_losses),
            'mean_active_dims': statistics.fmean(active_counts),
        }
        if use_df_tracking:
            epoch_record['document_selection_df'] = df_report
        if use_selection_control:
            epoch_record['selection_cost'] = selection_cost_summary(
                selection_cost.detach().cpu().numpy(),
            )
            epoch_record['selection_blocked'] = selection_blocked_summary(
                selection_blocked.detach().cpu().numpy(),
            )
        if use_fanout_tracking:
            epoch_record['fanout_cost'] = selection_cost_summary(
                fanout_cost.detach().cpu().numpy(),
            )
        if use_query_selection_cost:
            epoch_record['query_selection_cost'] = selection_cost_summary(
                query_selection_cost.detach().cpu().numpy(),
            )
        epoch_metrics.append(epoch_record)
        print(
            f"epoch={epoch + 1} loss={epoch_metrics[-1]['loss']:.6f} "
            f"contrast={epoch_metrics[-1]['contrastive_loss']:.6f} "
            f"listwise={epoch_metrics[-1]['listwise_loss']:.6f} "
            f"query_teacher={epoch_metrics[-1]['query_teacher_loss']:.6f} "
            f"recon={epoch_metrics[-1]['reconstruction_loss']:.6f} "
            f"load={epoch_metrics[-1]['load_balance_loss']:.6f} "
            f"fanout={epoch_metrics[-1]['fanout_loss']:.6f} "
            f"query_fanout={epoch_metrics[-1]['query_fanout_loss']:.6f}",
            flush=True,
        )

    final_selection_cost = selection_cost.detach().cpu().numpy()
    final_selection_blocked = selection_blocked.detach().cpu().numpy()
    final_fanout_cost = fanout_cost.detach().cpu().numpy()
    final_query_selection_cost = query_selection_cost.detach().cpu().numpy()
    save_model(
        model=model,
        config=config,
        output_dir=output_dir / 'model',
        selection_cost=(
            final_selection_cost
            if use_selection_control
            else None
        ),
        selection_blocked=(
            final_selection_blocked
            if use_selection_control
            else None
        ),
        query_selection_cost=(
            final_query_selection_cost
            if use_query_selection_cost
            else None
        ),
        query_encoder=query_encoder,
    )
    if use_selection_control:
        np.save(output_dir / 'selection_cost.npy', final_selection_cost)
        np.save(output_dir / 'selection_blocked.npy', final_selection_blocked)
        write_json(
            output_dir / 'selection_cost_summary.json',
            {
                'cost': selection_cost_summary(final_selection_cost),
                'blocked': selection_blocked_summary(final_selection_blocked),
            },
        )
    if use_fanout_tracking:
        np.save(output_dir / 'fanout_cost.npy', final_fanout_cost)
        write_json(
            output_dir / 'fanout_cost_summary.json',
            selection_cost_summary(final_fanout_cost),
        )
    if use_query_selection_cost:
        np.save(
            output_dir / 'query_selection_cost.npy',
            final_query_selection_cost,
        )
        write_json(
            output_dir / 'query_selection_cost_summary.json',
            selection_cost_summary(final_query_selection_cost),
        )
    metrics = {
        'config': asdict(config),
        'positive_pairs': len(pairs),
        'qrel_pairs': len(qrel_pairs),
        'pseudo_query_pairs': len(pseudo_pairs),
        'teacher_pairs': len(teacher_pairs),
        'teacher_doc_neighbors': teacher_doc_neighbors,
        'query_teacher': {
            'enabled': use_query_teacher,
            'top_k': config.query_teacher_top_k,
            'sample_k': config.query_teacher_sample_k,
            'anchors': int(query_teacher_matrix.shape[0]),
            'include_pseudo': config.query_teacher_include_pseudo,
            'pseudo_fraction': config.query_teacher_pseudo_fraction,
        },
        'train_queries': len(train_query_indices),
        'epochs': epoch_metrics,
        'elapsed_seconds': time.perf_counter() - started,
        'final_loss': epoch_metrics[-1]['loss'] if epoch_metrics else None,
    }
    if use_selection_control:
        metrics['selection_cost'] = selection_cost_summary(
            final_selection_cost,
        )
        metrics['selection_blocked'] = selection_blocked_summary(
            final_selection_blocked,
        )
    if use_fanout_tracking:
        metrics['fanout_cost'] = selection_cost_summary(final_fanout_cost)
    if use_query_selection_cost:
        metrics['query_selection_cost'] = selection_cost_summary(
            final_query_selection_cost,
        )
    write_json(output_dir / 'training_metrics.json', metrics)
    return metrics


def latent_df_report(records: Sequence[LatentRecord]) -> dict[str, Any]:
    idf = compute_idf(records)
    dfs = []
    doc_count = len(records)
    for value in idf.values():
        # Invert the smoothed IDF approximately for reporting only.
        freq = ((doc_count + 1.0) / np.exp(value - 1.0)) - 0.5
        dfs.append(float(freq))
    if not dfs:
        return {'dimensions': 0}
    return {
        'dimensions': len(dfs),
        'mean_df': statistics.fmean(dfs),
        'max_df': max(dfs),
        'mean_df_ratio': statistics.fmean(dfs) / doc_count,
        'max_df_ratio': max(dfs) / doc_count,
    }


def filter_records(
    records: Sequence[EmbeddingRecord],
    indices: Sequence[int],
) -> list[EmbeddingRecord]:
    wanted = set(indices)
    return [
        record
        for index, record in enumerate(records)
        if index in wanted
    ]


def filter_rankings(
    rankings: dict[str, list[tuple[str, float]]],
    queries: Sequence[EmbeddingRecord],
    indices: Sequence[int],
) -> dict[str, list[tuple[str, float]]]:
    wanted = {
        queries[index].record_id
        for index in indices
    }
    return {
        query_id: rows
        for query_id, rows in rankings.items()
        if query_id in wanted
    }


def split_qrels(
    queries: Sequence[EmbeddingRecord],
    indices: Sequence[int],
) -> dict[str, set[str]]:
    return qrels_from_queries(filter_records(queries, indices))


def load_query_encoder(
    model_dir: Path,
    *,
    config: RetrievalTrainConfig,
    device: str,
) -> nn.Linear | None:
    payload = torch.load(
        model_dir / 'sae.pt',
        map_location=torch.device(device),
        weights_only=False,
    )
    state = payload.get('query_encoder_state_dict')
    if state is None:
        return None
    query_encoder = nn.Linear(
        config.input_dim,
        config.latent_dims,
    ).to(device)
    query_encoder.load_state_dict(state)
    query_encoder.eval()
    return query_encoder


def main() -> int:
    args = parse_args()
    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    pseudo_queries = (
        load_embedding_records(args.pseudo_queries)
        if args.pseudo_queries
        else []
    )
    train_indices, test_indices = split_queries(
        queries,
        train_fraction=args.train_fraction,
        seed=args.seed,
    )
    input_dim = len(documents[0].embedding)
    config = RetrievalTrainConfig(
        input_dim=input_dim,
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
        query_active_dims=args.query_active_dims,
        separate_query_encoder=args.separate_query_encoder,
        init_model_dir=str(args.init_model_dir or ''),
        freeze_document_model=args.freeze_document_model,
        freeze_selection_state=args.freeze_selection_state,
        skip_pseudo_pairs=args.skip_pseudo_pairs,
        normalize='l2',
        epochs=args.epochs,
        batch_size=args.batch_size,
        reconstruction_batch_size=args.reconstruction_batch_size,
        learning_rate=args.learning_rate,
        contrastive_weight=args.contrastive_weight,
        listwise_weight=args.listwise_weight,
        listwise_temperature=args.listwise_temperature,
        listwise_query_only=args.listwise_query_only,
        query_teacher_weight=args.query_teacher_weight,
        query_teacher_top_k=args.query_teacher_top_k,
        query_teacher_sample_k=args.query_teacher_sample_k,
        query_teacher_temperature=args.query_teacher_temperature,
        query_teacher_query_only=args.query_teacher_query_only,
        query_teacher_include_pseudo=args.query_teacher_include_pseudo,
        query_teacher_pseudo_fraction=args.query_teacher_pseudo_fraction,
        query_selection_cost_weight=args.query_selection_cost_weight,
        query_selection_cost_power=args.query_selection_cost_power,
        query_selection_warmup_epochs=args.query_selection_warmup_epochs,
        query_fanout_weight=args.query_fanout_weight,
        query_fanout_warmup_epochs=args.query_fanout_warmup_epochs,
        reconstruction_weight=args.reconstruction_weight,
        activation_l1_weight=args.activation_l1_weight,
        load_balance_weight=args.load_balance_weight,
        df_selection_weight=args.df_selection_weight,
        df_selection_momentum=args.df_selection_momentum,
        df_selection_warmup_epochs=args.df_selection_warmup_epochs,
        df_selection_power=args.df_selection_power,
        df_selection_mask_ratio=args.df_selection_mask_ratio,
        fanout_loss_weight=args.fanout_loss_weight,
        fanout_loss_momentum=args.fanout_loss_momentum,
        fanout_loss_warmup_epochs=args.fanout_loss_warmup_epochs,
        fanout_loss_power=args.fanout_loss_power,
        temperature=args.temperature,
        seed=args.seed,
    )
    ensure_dir(args.output_dir)
    train_metrics = train_retrieval_sae(
        documents=documents,
        queries=queries,
        pseudo_queries=pseudo_queries,
        config=config,
        train_query_indices=set(train_indices),
        teacher_doc_neighbors=args.teacher_doc_neighbors,
        output_dir=args.output_dir,
        device=args.device,
    )

    from research_sae_common import load_sae_model

    model = load_sae_model(args.output_dir / 'model', device=args.device)
    query_encoder = load_query_encoder(
        args.output_dir / 'model',
        config=config,
        device=args.device,
    )
    selection_cost = None
    selection_cost_path = args.output_dir / 'selection_cost.npy'
    if selection_cost_path.exists():
        selection_cost = torch.from_numpy(
            np.load(selection_cost_path).astype(np.float32),
        ).to(args.device)
    selection_blocked = None
    selection_blocked_path = args.output_dir / 'selection_blocked.npy'
    if selection_blocked_path.exists():
        selection_blocked = torch.from_numpy(
            np.load(selection_blocked_path).astype(bool),
        ).to(args.device)
    query_selection_cost = selection_cost
    query_selection_cost_path = args.output_dir / 'query_selection_cost.npy'
    if query_selection_cost_path.exists():
        query_selection_cost = torch.from_numpy(
            np.load(query_selection_cost_path).astype(np.float32),
        ).to(args.device)
    doc_latents = encode_latents_with_selection_cost(
        documents,
        model,
        batch_size=args.reconstruction_batch_size,
        normalize='l2',
        selection_cost=selection_cost,
        selection_blocked=selection_blocked,
        active_dims=args.active_dims,
        encoder=None,
        device=args.device,
    )
    query_latents = encode_latents_with_selection_cost(
        queries,
        model,
        batch_size=args.reconstruction_batch_size,
        normalize='l2',
        selection_cost=query_selection_cost,
        selection_blocked=selection_blocked,
        active_dims=(
            args.query_active_dims
            if args.query_active_dims > 0
            else args.active_dims
        ),
        encoder=query_encoder,
        device=args.device,
    )
    write_latent_records(args.output_dir / 'doc_latents.jsonl', doc_latents)
    write_latent_records(args.output_dir / 'query_latents.jsonl', query_latents)

    qrels = qrels_from_queries(queries)
    train_qrels = split_qrels(queries, train_indices)
    test_qrels = split_qrels(queries, test_indices)
    dense = dense_rankings(documents, queries, top_k=args.top_k)
    sae = sparse_rankings(
        doc_latents,
        query_latents,
        top_k=args.top_k,
        score_mode=args.score_mode,
    )
    metrics = {
        'config': asdict(config),
        'split': {
            'train_fraction': args.train_fraction,
            'train_queries': len(train_indices),
            'test_queries': len(test_indices),
            'train_query_ids': [
                queries[index].record_id
                for index in train_indices
            ],
            'test_query_ids': [
                queries[index].record_id
                for index in test_indices
            ],
        },
        'score_mode': args.score_mode,
        'training': train_metrics,
        'density': {
            'documents': latent_density_report(doc_latents),
            'queries': latent_density_report(query_latents),
            'document_df': latent_df_report(doc_latents),
        },
        'rankings': {
            'dense_all': evaluate_rankings(
                dense,
                qrels,
                ks=(20, args.top_k),
            ),
            'retrieval_sae_all': evaluate_rankings(
                sae,
                qrels,
                ks=(20, args.top_k),
            ),
            'dense_train': evaluate_rankings(
                filter_rankings(dense, queries, train_indices),
                train_qrels,
                ks=(20, args.top_k),
            ),
            'retrieval_sae_train': evaluate_rankings(
                filter_rankings(sae, queries, train_indices),
                train_qrels,
                ks=(20, args.top_k),
            ),
            'dense_test': evaluate_rankings(
                filter_rankings(dense, queries, test_indices),
                test_qrels,
                ks=(20, args.top_k),
            ),
            'retrieval_sae_test': evaluate_rankings(
                filter_rankings(sae, queries, test_indices),
                test_qrels,
                ks=(20, args.top_k),
            ),
        },
    }
    write_json(args.output_dir / 'retrieval_sae_metrics.json', metrics)
    print(f'wrote retrieval-aware SAE -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
