#!/usr/bin/env python3

from __future__ import annotations

import argparse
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
    encode_latents,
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
) -> None:
    ensure_dir(output_dir)
    torch.save(
        {
            'config': asdict(config),
            'state_dict': model.state_dict(),
            'trainer': 'retrieval_aware_topk_sae',
        },
        output_dir / 'sae.pt',
    )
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

    started = time.perf_counter()
    epoch_metrics: list[dict[str, Any]] = []
    for epoch in range(config.epochs):
        losses = []
        contrastive_losses = []
        reconstruction_losses = []
        load_losses = []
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

            query_sparse = model.encode_topk(query_batch)
            positive_sparse = model.encode_topk(positive_batch)
            query_unit = sparse_unit(query_sparse)
            positive_unit = sparse_unit(positive_sparse)
            logits = (query_unit @ positive_unit.T) / config.temperature
            labels = torch.arange(logits.shape[0], device=device)
            contrastive_loss = 0.5 * (
                F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.T, labels)
            )

            reconstruction, recon_sparse = model(recon_batch)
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

            loss = (
                config.contrastive_weight * contrastive_loss
                + config.reconstruction_weight * reconstruction_loss
                + config.activation_l1_weight * activation_l1
                + config.load_balance_weight * balance_loss
            )
            loss.backward()
            optimizer.step()

            losses.append(float(loss.detach().cpu()))
            contrastive_losses.append(float(contrastive_loss.detach().cpu()))
            reconstruction_losses.append(
                float(reconstruction_loss.detach().cpu())
            )
            load_losses.append(float(balance_loss.detach().cpu()))
            active = torch.count_nonzero(
                query_sparse,
                dim=1,
            ).float().mean()
            active_counts.append(float(active.detach().cpu()))

        epoch_metrics.append(
            {
                'epoch': epoch + 1,
                'loss': statistics.fmean(losses),
                'contrastive_loss': statistics.fmean(contrastive_losses),
                'reconstruction_loss': statistics.fmean(
                    reconstruction_losses
                ),
                'load_balance_loss': statistics.fmean(load_losses),
                'mean_active_dims': statistics.fmean(active_counts),
            }
        )
        print(
            f"epoch={epoch + 1} loss={epoch_metrics[-1]['loss']:.6f} "
            f"contrast={epoch_metrics[-1]['contrastive_loss']:.6f} "
            f"recon={epoch_metrics[-1]['reconstruction_loss']:.6f} "
            f"load={epoch_metrics[-1]['load_balance_loss']:.6f}",
            flush=True,
        )

    save_model(model=model, config=config, output_dir=output_dir / 'model')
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
    doc_latents = encode_latents(
        documents,
        model,
        batch_size=args.reconstruction_batch_size,
        normalize='l2',
        device=args.device,
    )
    query_latents = encode_latents(
        queries,
        model,
        batch_size=args.reconstruction_batch_size,
        normalize='l2',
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
