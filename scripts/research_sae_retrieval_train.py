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
    normalize: str
    epochs: int
    batch_size: int
    reconstruction_batch_size: int
    learning_rate: float
    contrastive_weight: float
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
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--reconstruction-batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--contrastive-weight', type=float, default=1.0)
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
) -> torch.Tensor:
    activations = torch.relu(model.encoder(x))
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
    k = min(model.active_dims, activations.shape[-1])
    _, indices = torch.topk(selection_scores, k=k, dim=-1)
    values = torch.gather(activations, dim=-1, index=indices)
    sparse = torch.zeros_like(activations)
    return sparse.scatter(dim=-1, index=indices, src=values)


def reconstruction_with_selection_cost(
    model: TopKSAE,
    x: torch.Tensor,
    selection_cost: torch.Tensor | None,
    selection_blocked: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    sparse = encode_topk_with_selection_cost(
        model,
        x,
        selection_cost,
        selection_blocked,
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
    doc_anchor_offset = len(train_query_list)
    if teacher_doc_neighbors > 0:
        anchor_parts.append(doc_matrix)
    teacher_pairs = dense_teacher_pairs(
        doc_matrix,
        anchor_offset=doc_anchor_offset,
        neighbors=teacher_doc_neighbors,
    )
    pairs = qrel_pairs + teacher_pairs
    if not pairs:
        raise ValueError('No query/document positive pairs found.')

    model = TopKSAE(
        input_dim=config.input_dim,
        latent_dims=config.latent_dims,
        active_dims=config.active_dims,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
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
    fanout_cost = torch.zeros(
        config.latent_dims,
        dtype=torch.float32,
        device=device,
    )
    use_selection_cost = config.df_selection_weight > 0.0
    use_selection_mask = config.df_selection_mask_ratio > 0.0
    use_fanout_loss = config.fanout_loss_weight > 0.0
    use_selection_control = use_selection_cost or use_selection_mask
    use_df_tracking = use_selection_control or use_fanout_loss

    started = time.perf_counter()
    epoch_metrics: list[dict[str, Any]] = []
    for epoch in range(config.epochs):
        active_selection_cost = None
        if use_selection_cost and epoch >= config.df_selection_warmup_epochs:
            active_selection_cost = selection_cost
        active_selection_blocked = None
        if use_selection_mask and epoch >= config.df_selection_warmup_epochs:
            active_selection_blocked = selection_blocked
        active_fanout_cost = None
        if use_fanout_loss and epoch >= config.fanout_loss_warmup_epochs:
            active_fanout_cost = fanout_cost
        losses = []
        contrastive_losses = []
        reconstruction_losses = []
        load_losses = []
        fanout_losses = []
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

            query_sparse = encode_topk_with_selection_cost(
                model,
                query_batch,
                active_selection_cost,
                active_selection_blocked,
            )
            positive_sparse = encode_topk_with_selection_cost(
                model,
                positive_batch,
                active_selection_cost,
                active_selection_blocked,
            )
            query_unit = sparse_unit(query_sparse)
            positive_unit = sparse_unit(positive_sparse)
            logits = (query_unit @ positive_unit.T) / config.temperature
            labels = torch.arange(logits.shape[0], device=device)
            contrastive_loss = 0.5 * (
                F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.T, labels)
            )

            reconstruction, recon_sparse = reconstruction_with_selection_cost(
                model,
                recon_batch,
                active_selection_cost,
                active_selection_blocked,
            )
            reconstruction_loss = torch.mean(
                (reconstruction - recon_batch) ** 2
            )
            activation_l1 = (
                torch.mean(torch.abs(query_sparse))
                + torch.mean(torch.abs(positive_sparse))
                + torch.mean(torch.abs(recon_sparse))
            ) / 3.0
            balance_loss = (
                load_balance_loss(query_sparse)
                + load_balance_loss(positive_sparse)
                + load_balance_loss(recon_sparse)
            ) / 3.0
            batch_fanout_loss = (
                fanout_loss(query_sparse, active_fanout_cost)
                + fanout_loss(positive_sparse, active_fanout_cost)
                + fanout_loss(recon_sparse, active_fanout_cost)
            ) / 3.0

            loss = (
                config.contrastive_weight * contrastive_loss
                + config.reconstruction_weight * reconstruction_loss
                + config.activation_l1_weight * activation_l1
                + config.load_balance_weight * balance_loss
                + config.fanout_loss_weight * batch_fanout_loss
            )
            loss.backward()
            optimizer.step()

            losses.append(float(loss.detach().cpu()))
            contrastive_losses.append(float(contrastive_loss.detach().cpu()))
            reconstruction_losses.append(
                float(reconstruction_loss.detach().cpu())
            )
            load_losses.append(float(balance_loss.detach().cpu()))
            fanout_losses.append(float(batch_fanout_loss.detach().cpu()))
            active = torch.count_nonzero(
                query_sparse,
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
                batch_size=config.reconstruction_batch_size,
                device=device,
            )
            if use_selection_cost and (
                epoch + 1 >= config.df_selection_warmup_epochs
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
            if use_selection_mask and (
                epoch + 1 >= config.df_selection_warmup_epochs
            ):
                next_blocked = torch.from_numpy(
                    df_ratio >= config.df_selection_mask_ratio,
                ).to(device)
                # Keep high-DF masks sticky. Otherwise a global latent can
                # oscillate between masked and unmasked states across epochs.
                selection_blocked.logical_or_(next_blocked)
            if use_fanout_loss and (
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

        epoch_record = {
            'epoch': epoch + 1,
            'loss': statistics.fmean(losses),
            'contrastive_loss': statistics.fmean(contrastive_losses),
            'reconstruction_loss': statistics.fmean(
                reconstruction_losses
            ),
            'load_balance_loss': statistics.fmean(load_losses),
            'fanout_loss': statistics.fmean(fanout_losses),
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
        if use_fanout_loss:
            epoch_record['fanout_cost'] = selection_cost_summary(
                fanout_cost.detach().cpu().numpy(),
            )
        epoch_metrics.append(epoch_record)
        print(
            f"epoch={epoch + 1} loss={epoch_metrics[-1]['loss']:.6f} "
            f"contrast={epoch_metrics[-1]['contrastive_loss']:.6f} "
            f"recon={epoch_metrics[-1]['reconstruction_loss']:.6f} "
            f"load={epoch_metrics[-1]['load_balance_loss']:.6f} "
            f"fanout={epoch_metrics[-1]['fanout_loss']:.6f}",
            flush=True,
        )

    final_selection_cost = selection_cost.detach().cpu().numpy()
    final_selection_blocked = selection_blocked.detach().cpu().numpy()
    final_fanout_cost = fanout_cost.detach().cpu().numpy()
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
    if use_fanout_loss:
        np.save(output_dir / 'fanout_cost.npy', final_fanout_cost)
        write_json(
            output_dir / 'fanout_cost_summary.json',
            selection_cost_summary(final_fanout_cost),
        )
    metrics = {
        'config': asdict(config),
        'positive_pairs': len(pairs),
        'qrel_pairs': len(qrel_pairs),
        'teacher_pairs': len(teacher_pairs),
        'teacher_doc_neighbors': teacher_doc_neighbors,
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
    if use_fanout_loss:
        metrics['fanout_cost'] = selection_cost_summary(final_fanout_cost)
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


def main() -> int:
    args = parse_args()
    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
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
        normalize='l2',
        epochs=args.epochs,
        batch_size=args.batch_size,
        reconstruction_batch_size=args.reconstruction_batch_size,
        learning_rate=args.learning_rate,
        contrastive_weight=args.contrastive_weight,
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
        config=config,
        train_query_indices=set(train_indices),
        teacher_doc_neighbors=args.teacher_doc_neighbors,
        output_dir=args.output_dir,
        device=args.device,
    )

    from research_sae_common import load_sae_model

    model = load_sae_model(args.output_dir / 'model', device=args.device)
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
    doc_latents = encode_latents_with_selection_cost(
        documents,
        model,
        batch_size=args.reconstruction_batch_size,
        normalize='l2',
        selection_cost=selection_cost,
        selection_blocked=selection_blocked,
        device=args.device,
    )
    query_latents = encode_latents_with_selection_cost(
        queries,
        model,
        batch_size=args.reconstruction_batch_size,
        normalize='l2',
        selection_cost=selection_cost,
        selection_blocked=selection_blocked,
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
