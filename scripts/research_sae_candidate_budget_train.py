#!/usr/bin/env python3

from __future__ import annotations

import argparse
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from research_sae_candidate_budget_gate_eval import (
    GateConfig,
    collect_unified_summary,
    document_postings_matrix,
    load_model,
    load_query_encoder,
    resolve_base_cost,
    resolve_selection_blocked,
    run_unified_eval,
    select_incremental_budget_dims,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    compute_idf,
    ensure_dir,
    evaluate_rankings,
    latent_density_report,
    l2_normalize,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    records_to_matrix,
    sparse_rankings,
    write_json,
    write_latent_records,
)
from research_sae_retrieval_train import (
    filter_rankings,
    split_qrels,
    split_queries,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a query encoder with candidate-budget gating.',
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--pseudo-queries', type=Path)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--candidate-budget-weight', type=float, default=0.01)
    parser.add_argument('--query-active-dims', type=int, default=0)
    parser.add_argument('--pool-factor', type=int, default=4)
    parser.add_argument('--min-pool', type=int, default=128)
    parser.add_argument('--cost-power', type=float, default=1.0)
    parser.add_argument('--cost-mode', choices=['log', 'ratio'], default='log')
    parser.add_argument(
        '--base-cost',
        choices=['none', 'auto', 'query', 'document'],
        default='auto',
    )
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--teacher-top-k', type=int, default=100)
    parser.add_argument('--teacher-sample-k', type=int, default=64)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--retention-weight', type=float, default=0.0)
    parser.add_argument('--retention-temperature', type=float, default=0.05)
    parser.add_argument('--qrel-margin-weight', type=float, default=0.0)
    parser.add_argument('--qrel-margin', type=float, default=0.05)
    parser.add_argument('--pseudo-fraction', type=float, default=0.10)
    parser.add_argument('--activation-l1-weight', type=float, default=1.0e-5)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--train-fraction', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--skip-unified-eval', action='store_true')
    return parser.parse_args()


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    output = {}
    for key, value in vars(args).items():
        output[key] = str(value) if isinstance(value, Path) else value
    return output


def dense_teacher_lists(
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    *,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < top_k <= doc_matrix.shape[0]:
        raise ValueError('--teacher-top-k is outside document count.')
    scores = query_matrix @ doc_matrix.T
    selected = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
    selected_scores = np.take_along_axis(scores, selected, axis=1)
    order = np.argsort(-selected_scores, axis=1)
    selected = np.take_along_axis(selected, order, axis=1)
    selected_scores = np.take_along_axis(selected_scores, order, axis=1)
    return selected.astype(np.int64), selected_scores.astype(np.float32)


def sample_anchor_indices(
    *,
    batch_size: int,
    real_count: int,
    total_count: int,
    pseudo_fraction: float,
) -> torch.Tensor:
    pseudo_count = total_count - real_count
    if pseudo_fraction < 0.0 or pseudo_count <= 0:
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
    return indices[torch.randperm(indices.shape[0])]


def build_doc_score_matrix(
    doc_latents: Sequence[LatentRecord],
    *,
    latent_dims: int,
    score_mode: str,
) -> np.ndarray:
    idf = compute_idf(doc_latents)
    matrix = np.zeros((len(doc_latents), latent_dims), dtype=np.float32)
    for doc_index, latent in enumerate(doc_latents):
        norm = latent.norm or 1.0
        for dim, weight in zip(latent.dimensions, latent.weights):
            adjusted = weight
            if score_mode in {'normalized_idf_dot', 'normalized_dot'}:
                adjusted = adjusted / norm
            if score_mode in {'idf_dot', 'normalized_idf_dot'}:
                adjusted *= idf.get(dim, 1.0)
            elif score_mode not in {'dot', 'normalized_dot'}:
                raise ValueError(f'Unsupported score mode: {score_mode}')
            matrix[doc_index, dim] = adjusted
    return matrix


def clone_linear(layer: nn.Linear, *, device: str) -> nn.Linear:
    clone = nn.Linear(layer.in_features, layer.out_features).to(device)
    clone.load_state_dict(layer.state_dict())
    clone.eval()
    for parameter in clone.parameters():
        parameter.requires_grad_(False)
    return clone


def candidate_budget_sparse(
    activations: torch.Tensor,
    *,
    postings: np.ndarray,
    blocked: np.ndarray,
    base_cost: np.ndarray,
    weight: float,
    config: GateConfig,
) -> torch.Tensor:
    activation_rows = activations.detach().cpu().numpy()
    sparse = torch.zeros_like(activations)
    for row_index, row in enumerate(activation_rows):
        # Selection is intentionally non-differentiable here: this prototype
        # tests train/export consistency for the exact greedy budget gate.
        dims, _, _, _ = select_incremental_budget_dims(
            row,
            postings=postings,
            blocked=blocked,
            base_cost=base_cost,
            weight=weight,
            config=config,
        )
        if dims.size == 0:
            continue
        index = torch.as_tensor(dims, dtype=torch.long, device=activations.device)
        values = activations[row_index].gather(dim=0, index=index)
        sparse[row_index].scatter_(dim=0, index=index, src=values)
    return sparse


def build_qrel_positive_indices(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    train_indices: Sequence[int],
    teacher_anchor_count: int,
) -> list[list[int]]:
    doc_index = {
        document.record_id: index
        for index, document in enumerate(documents)
    }
    positives: list[list[int]] = []
    for query_index in train_indices:
        row = queries[query_index]
        positives.append(
            [
                doc_index[doc_id]
                for doc_id in row.relevant_ids or []
                if doc_id in doc_index
            ]
        )
    while len(positives) < teacher_anchor_count:
        positives.append([])
    return positives


def qrel_margin_loss(
    *,
    sparse: torch.Tensor,
    rows: torch.Tensor,
    candidate_indices: torch.Tensor,
    doc_score_tensor: torch.Tensor,
    positives_by_teacher_row: Sequence[Sequence[int]],
    margin: float,
) -> torch.Tensor:
    query_positions: list[int] = []
    positive_indices: list[int] = []
    negative_indices: list[int] = []

    rows_cpu = rows.detach().cpu().tolist()
    candidates_cpu = candidate_indices.detach().cpu().tolist()
    for batch_position, teacher_row in enumerate(rows_cpu):
        if teacher_row >= len(positives_by_teacher_row):
            continue
        positives = positives_by_teacher_row[teacher_row]
        if not positives:
            continue
        positive_set = set(positives)
        negatives = [
            int(doc_index)
            for doc_index in candidates_cpu[batch_position]
            if int(doc_index) not in positive_set
        ]
        if not negatives:
            continue
        query_positions.append(batch_position)
        positive_indices.append(int(positives[0]))
        negative_indices.append(negatives[0])

    if not query_positions:
        return sparse.new_zeros(())

    query_index = torch.as_tensor(
        query_positions,
        dtype=torch.long,
        device=sparse.device,
    )
    positive_index = torch.as_tensor(
        positive_indices,
        dtype=torch.long,
        device=sparse.device,
    )
    negative_index = torch.as_tensor(
        negative_indices,
        dtype=torch.long,
        device=sparse.device,
    )
    query_sparse = sparse.index_select(0, query_index)
    positive_docs = doc_score_tensor.index_select(0, positive_index)
    negative_docs = doc_score_tensor.index_select(0, negative_index)
    positive_scores = torch.sum(query_sparse * positive_docs, dim=1)
    negative_scores = torch.sum(query_sparse * negative_docs, dim=1)
    return torch.mean(F.relu(margin - positive_scores + negative_scores))


def encode_queries(
    records: Sequence[EmbeddingRecord],
    *,
    query_encoder: nn.Module,
    postings: np.ndarray,
    blocked: np.ndarray,
    base_cost: np.ndarray,
    weight: float,
    config: GateConfig,
    batch_size: int,
    device: str,
) -> list[LatentRecord]:
    embeddings = l2_normalize(records_to_matrix(records))
    output: list[LatentRecord] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            end = min(start + batch_size, len(records))
            batch = torch.from_numpy(embeddings[start:end]).to(device)
            activations = torch.relu(query_encoder(batch))
            sparse = candidate_budget_sparse(
                activations,
                postings=postings,
                blocked=blocked,
                base_cost=base_cost,
                weight=weight,
                config=config,
            ).detach().cpu().numpy()
            for offset, vector in enumerate(sparse):
                row = records[start + offset]
                nz = np.flatnonzero(vector > 0.0)
                weights = vector[nz].astype(np.float32)
                order = np.argsort(nz)
                dims = [int(nz[i]) for i in order]
                values = [float(weights[i]) for i in order]
                output.append(
                    LatentRecord(
                        record_id=row.record_id,
                        dimensions=dims,
                        weights=values,
                        norm=float(np.linalg.norm(weights)),
                        metadata=row.metadata,
                    )
                )
    return output


def main() -> int:
    args = parse_args()
    if args.candidate_budget_weight < 0.0:
        raise ValueError('--candidate-budget-weight must be non-negative.')
    if args.retention_weight < 0.0:
        raise ValueError('--retention-weight must be non-negative.')
    if args.retention_temperature <= 0.0:
        raise ValueError('--retention-temperature must be positive.')
    if args.qrel_margin_weight < 0.0:
        raise ValueError('--qrel-margin-weight must be non-negative.')
    if args.qrel_margin < 0.0:
        raise ValueError('--qrel-margin must be non-negative.')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    started = time.perf_counter()
    script_dir = Path(__file__).resolve().parent
    ensure_dir(args.output_dir)
    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    pseudo_queries = (
        load_embedding_records(args.pseudo_queries)
        if args.pseudo_queries and args.pseudo_queries.exists()
        else []
    )
    train_indices, test_indices = split_queries(
        queries,
        train_fraction=args.train_fraction,
        seed=args.seed,
    )
    doc_matrix = l2_normalize(records_to_matrix(documents))
    query_matrix = l2_normalize(records_to_matrix(queries))
    train_query_matrix = query_matrix[train_indices]
    pseudo_matrix = (
        l2_normalize(records_to_matrix(pseudo_queries))
        if pseudo_queries
        else np.empty((0, doc_matrix.shape[1]), dtype=np.float32)
    )
    teacher_matrix = train_query_matrix
    real_teacher_count = int(train_query_matrix.shape[0])
    if pseudo_matrix.shape[0] > 0:
        teacher_matrix = np.concatenate([train_query_matrix, pseudo_matrix])

    model, payload = load_model(args.run_dir / 'model', device=args.device)
    config_payload = payload['config']
    query_encoder = load_query_encoder(
        payload,
        input_dim=int(config_payload['input_dim']),
        latent_dims=int(config_payload['latent_dims']),
        device=args.device,
    )
    if query_encoder is None:
        query_encoder = nn.Linear(
            int(config_payload['input_dim']),
            int(config_payload['latent_dims']),
        ).to(args.device)
        query_encoder.load_state_dict(model.encoder.state_dict())
    retention_encoder = clone_linear(query_encoder, device=args.device)
    query_encoder.train()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        query_encoder.parameters(),
        lr=args.learning_rate,
        weight_decay=1.0e-5,
    )

    doc_latents = load_latent_records(args.run_dir / 'doc_latents.jsonl')
    latent_dims = int(config_payload['latent_dims'])
    active_dims = (
        args.query_active_dims
        if args.query_active_dims > 0
        else int(config_payload.get('query_active_dims') or 0)
    )
    if active_dims <= 0:
        active_dims = int(config_payload['active_dims'])
    active_dims = min(active_dims, int(config_payload['active_dims']))
    gate_config = GateConfig(
        active_dims=active_dims,
        pool_factor=args.pool_factor,
        min_pool=args.min_pool,
        cost_power=args.cost_power,
        cost_mode=args.cost_mode,
        base_cost=args.base_cost,
    )
    postings = document_postings_matrix(doc_latents, latent_dims=latent_dims)
    blocked = resolve_selection_blocked(args.run_dir, latent_dims)
    base_cost = resolve_base_cost(args, latent_dims)
    doc_score_matrix = build_doc_score_matrix(
        doc_latents,
        latent_dims=latent_dims,
        score_mode=args.score_mode,
    )
    teacher_indices, teacher_scores = dense_teacher_lists(
        doc_matrix,
        teacher_matrix,
        top_k=args.teacher_top_k,
    )
    teacher_tensor = torch.from_numpy(teacher_matrix.astype(np.float32))
    teacher_indices_tensor = torch.from_numpy(teacher_indices)
    teacher_scores_tensor = torch.from_numpy(teacher_scores)
    doc_score_tensor = torch.from_numpy(doc_score_matrix)
    doc_score_device = doc_score_tensor.to(args.device)
    positives_by_teacher_row = build_qrel_positive_indices(
        documents=documents,
        queries=queries,
        train_indices=train_indices,
        teacher_anchor_count=teacher_matrix.shape[0],
    )
    batches_per_epoch = max(1, int(np.ceil(teacher_matrix.shape[0] / args.batch_size)))

    epoch_metrics: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        losses: list[float] = []
        teacher_losses: list[float] = []
        retention_losses: list[float] = []
        qrel_margin_losses: list[float] = []
        l1_losses: list[float] = []
        for _ in range(batches_per_epoch):
            rows = sample_anchor_indices(
                batch_size=args.batch_size,
                real_count=real_teacher_count,
                total_count=teacher_matrix.shape[0],
                pseudo_fraction=args.pseudo_fraction,
            )
            candidate_indices = teacher_indices_tensor[
                rows,
                :args.teacher_sample_k,
            ]
            candidate_scores = teacher_scores_tensor[
                rows,
                :args.teacher_sample_k,
            ].to(args.device)
            batch = teacher_tensor[rows].to(args.device)
            candidate_doc_scores = doc_score_tensor[
                candidate_indices.reshape(-1)
            ].reshape(
                rows.shape[0],
                args.teacher_sample_k,
                latent_dims,
            ).to(args.device)

            optimizer.zero_grad(set_to_none=True)
            activations = torch.relu(query_encoder(batch))
            sparse = candidate_budget_sparse(
                activations,
                postings=postings,
                blocked=blocked,
                base_cost=base_cost,
                weight=args.candidate_budget_weight,
                config=gate_config,
            )
            student_scores = torch.sum(
                sparse.unsqueeze(1) * candidate_doc_scores,
                dim=2,
            )
            student_logits = student_scores / args.teacher_temperature
            teacher_probs = F.softmax(
                candidate_scores.detach() / args.teacher_temperature,
                dim=1,
            )
            teacher_loss = F.kl_div(
                F.log_softmax(student_logits, dim=1),
                teacher_probs,
                reduction='batchmean',
            )
            retention_loss = sparse.new_zeros(())
            if args.retention_weight > 0.0:
                with torch.no_grad():
                    retention_activations = torch.relu(retention_encoder(batch))
                    retention_sparse = candidate_budget_sparse(
                        retention_activations,
                        postings=postings,
                        blocked=blocked,
                        base_cost=base_cost,
                        weight=args.candidate_budget_weight,
                        config=gate_config,
                    )
                    retention_scores = torch.sum(
                        retention_sparse.unsqueeze(1) * candidate_doc_scores,
                        dim=2,
                    )
                    retention_probs = F.softmax(
                        retention_scores / args.retention_temperature,
                        dim=1,
                    )
                retention_loss = F.kl_div(
                    F.log_softmax(
                        student_scores / args.retention_temperature,
                        dim=1,
                    ),
                    retention_probs,
                    reduction='batchmean',
                )
            margin_loss = sparse.new_zeros(())
            if args.qrel_margin_weight > 0.0:
                margin_loss = qrel_margin_loss(
                    sparse=sparse,
                    rows=rows,
                    candidate_indices=candidate_indices,
                    doc_score_tensor=doc_score_device,
                    positives_by_teacher_row=positives_by_teacher_row,
                    margin=args.qrel_margin,
                )
            l1_loss = torch.mean(torch.abs(sparse))
            loss = (
                teacher_loss
                + args.retention_weight * retention_loss
                + args.qrel_margin_weight * margin_loss
                + args.activation_l1_weight * l1_loss
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            teacher_losses.append(float(teacher_loss.detach().cpu()))
            retention_losses.append(float(retention_loss.detach().cpu()))
            qrel_margin_losses.append(float(margin_loss.detach().cpu()))
            l1_losses.append(float(l1_loss.detach().cpu()))

        epoch_record = {
            'epoch': float(epoch + 1),
            'loss': float(np.mean(losses)),
            'teacher_loss': float(np.mean(teacher_losses)),
            'retention_loss': float(np.mean(retention_losses)),
            'qrel_margin_loss': float(np.mean(qrel_margin_losses)),
            'activation_l1': float(np.mean(l1_losses)),
        }
        epoch_metrics.append(epoch_record)
        print(
            f"epoch={epoch + 1} loss={epoch_record['loss']:.6f} "
            f"teacher={epoch_record['teacher_loss']:.6f} "
            f"retention={epoch_record['retention_loss']:.6f} "
            f"qrel_margin={epoch_record['qrel_margin_loss']:.6f}",
            flush=True,
        )

    query_encoder.eval()
    torch.save(
        {
            'base_run_dir': str(args.run_dir),
            'candidate_budget_weight': args.candidate_budget_weight,
            'gate_config': gate_config.__dict__,
            'query_encoder_state_dict': query_encoder.state_dict(),
        },
        args.output_dir / 'candidate_budget_query_encoder.pt',
    )
    write_json(
        args.output_dir / 'training_metrics.json',
        {
            'dataset': args.dataset,
            'config': serializable_args(args),
            'epochs': epoch_metrics,
            'elapsed_seconds': time.perf_counter() - started,
            'train_queries': len(train_indices),
            'test_queries': len(test_indices),
            'teacher_anchors': int(teacher_matrix.shape[0]),
        },
    )
    query_latents = encode_queries(
        queries,
        query_encoder=query_encoder,
        postings=postings,
        blocked=blocked,
        base_cost=base_cost,
        weight=args.candidate_budget_weight,
        config=gate_config,
        batch_size=args.batch_size,
        device=args.device,
    )
    query_latents_path = args.output_dir / 'query_latents.jsonl'
    write_latent_records(query_latents_path, query_latents)
    doc_latents_path = args.output_dir / 'doc_latents.jsonl'
    shutil.copyfile(args.run_dir / 'doc_latents.jsonl', doc_latents_path)

    qrels = qrels_from_queries(queries)
    sae = sparse_rankings(
        doc_latents,
        query_latents,
        top_k=args.top_k,
        score_mode=args.score_mode,
    )
    metrics = {
        'density': {
            'documents': latent_density_report(doc_latents),
            'queries': latent_density_report(query_latents),
        },
        'rankings': {
            'retrieval_sae_all': evaluate_rankings(
                sae,
                qrels,
                ks=(20, args.top_k),
            ),
            'retrieval_sae_train': evaluate_rankings(
                filter_rankings(sae, queries, train_indices),
                split_qrels(queries, train_indices),
                ks=(20, args.top_k),
            ),
            'retrieval_sae_test': evaluate_rankings(
                filter_rankings(sae, queries, test_indices),
                split_qrels(queries, test_indices),
                ks=(20, args.top_k),
            ),
        },
    }
    if not args.skip_unified_eval:
        unified_report = run_unified_eval(
            script_dir=script_dir,
            dataset=args.dataset,
            documents=args.documents,
            queries=args.queries,
            doc_latents=doc_latents_path,
            query_latents=query_latents_path,
            output_dir=args.output_dir,
            score_mode=args.score_mode,
            top_k=args.top_k,
        )
        metrics['unified'] = collect_unified_summary(
            unified_report,
            args.dataset,
        )
    write_json(args.output_dir / 'candidate_budget_train_metrics.json', metrics)
    print(f'wrote candidate-budget training -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
