#!/usr/bin/env python3
"""Test fundamental dense-neighborhood sparse training losses.

M362 asks whether the loss shape is the root issue. It trains small sparse
projectors over existing dense embeddings, without BM25, scorer, or qrel
admission, and gates by exact dense top-k overlap over the sampled document set.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import ensure_dir, write_json
from research_sae_m361_dense_knn_canary import (
    DEFAULT_M80_DIR,
    as_matrix,
    choose_device,
    choose_embedding_dim,
    count_embedding_dimensions,
    parse_embedding_rows,
    stable_sample,
    stringify_counts,
)


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m362-dense-loss-redesign')
DEFAULT_VARIANTS = [
    'recon_baseline:hard,0.0,0.0,0.0,0.0,0.0,1.0',
    'hard_kl_pair:hard,1.0,0.10,0.0,0.0,0.0,0.0',
    'soft_kl_pair:soft,1.0,0.10,0.0,0.0001,0.005,0.0',
    'soft_kl_pair_ce:soft,1.0,0.10,0.20,0.0001,0.005,0.0',
]


@dataclass(frozen=True)
class Variant:
    name: str
    train_mode: str
    kl_weight: float
    pairwise_weight: float
    ce_weight: float
    l1_weight: float
    concentration_weight: float
    reconstruction_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M362 dense-neighborhood loss redesign canary.',
    )
    parser.add_argument('--m80-dir', type=Path, default=DEFAULT_M80_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--variant', action='append', default=[])
    parser.add_argument('--max-docs', type=int, default=4096)
    parser.add_argument('--max-queries', type=int, default=128)
    parser.add_argument('--embedding-dim', type=int, default=0)
    parser.add_argument('--teacher-top-k', type=int, default=64)
    parser.add_argument('--hard-negative-k', type=int, default=64)
    parser.add_argument('--random-negative-k', type=int, default=64)
    parser.add_argument('--top-positive-k', type=int, default=10)
    parser.add_argument('--latent-dims', type=int, default=1024)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-rows', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--pairwise-margin', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=362)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def parse_variant(raw: str) -> Variant:
    name, sep, values = raw.partition(':')
    if not sep:
        raise ValueError(f'invalid variant: {raw}')
    parts = values.split(',')
    if len(parts) != 7:
        raise ValueError(f'variant needs mode plus six weights: {raw}')
    mode = parts[0]
    if mode not in {'hard', 'soft'}:
        raise ValueError(f'invalid train mode: {mode}')
    weights = [float(value) for value in parts[1:]]
    return Variant(name, mode, *weights)


def build_rows(
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    query_splits: list[str],
    query_families: list[str],
    *,
    teacher_top_k: int,
    hard_negative_k: int,
    random_negative_k: int,
    top_positive_k: int,
    seed: int,
) -> list[dict[str, Any]]:
    dense_scores = query_matrix @ doc_matrix.T
    rng = random.Random(seed)
    rows = []
    doc_count = int(doc_matrix.shape[0])
    all_doc_indices = list(range(doc_count))
    for query_index, scores in enumerate(dense_scores):
        order = np.argsort(-scores)
        positives = [int(index) for index in order[:teacher_top_k]]
        hard_start = min(teacher_top_k, len(order))
        hard_end = min(hard_start + hard_negative_k, len(order))
        hard_negatives = [int(index) for index in order[hard_start:hard_end]]
        used = set(positives) | set(hard_negatives)
        random_pool = [index for index in all_doc_indices if index not in used]
        rng.shuffle(random_pool)
        sampled = positives + hard_negatives + random_pool[:random_negative_k]
        positive_set = set(positives[:top_positive_k])
        rows.append({
            'query_index': query_index,
            'doc_indices': sampled,
            'teacher_scores': [float(scores[index]) for index in sampled],
            'labels': [1.0 if index in positive_set else 0.0 for index in sampled],
            'split': query_splits[query_index],
            'source_family': query_families[query_index],
        })
    return rows


class SparseProjector(nn.Module):
    def __init__(self, *, input_dim: int, latent_dims: int, active_dims: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dims = int(latent_dims)
        self.active_dims = int(active_dims)
        self.encoder = nn.Linear(self.input_dim, self.latent_dims)
        self.decoder = nn.Linear(self.latent_dims, self.input_dim)

    def soft_encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.encoder(x))

    def hard_encode(self, x: torch.Tensor) -> torch.Tensor:
        values = torch.relu(self.encoder(x))
        if self.active_dims >= self.latent_dims:
            return values
        top_values, indices = torch.topk(values, self.active_dims, dim=-1)
        out = torch.zeros_like(values)
        return out.scatter(1, indices, top_values)

    def encode(self, x: torch.Tensor, *, mode: str) -> torch.Tensor:
        if mode == 'soft':
            return self.soft_encode(x)
        if mode == 'hard':
            return self.hard_encode(x)
        raise ValueError(f'invalid encode mode: {mode}')

    def reconstruct(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.decoder(encoded)


def cosine_scores(query: torch.Tensor, docs: torch.Tensor) -> torch.Tensor:
    query_norm = query.norm(dim=-1).clamp_min(1.0e-12)
    doc_norm = docs.norm(dim=-1).clamp_min(1.0e-12)
    dot = torch.einsum('bd,bnd->bn', query, docs)
    return dot / (query_norm.unsqueeze(1) * doc_norm)


def batch_tensors(
    rows: list[dict[str, Any]],
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    query_indices = [int(row['query_index']) for row in rows]
    doc_indices = [row['doc_indices'] for row in rows]
    docs = np.asarray([
        doc_matrix[np.asarray(indices, dtype=np.int64)]
        for indices in doc_indices
    ])
    return {
        'queries': torch.tensor(
            query_matrix[query_indices],
            dtype=torch.float32,
            device=device,
        ),
        'docs': torch.tensor(docs, dtype=torch.float32, device=device),
        'teacher': torch.tensor(
            [row['teacher_scores'] for row in rows],
            dtype=torch.float32,
            device=device,
        ),
        'labels': torch.tensor(
            [row['labels'] for row in rows],
            dtype=torch.float32,
            device=device,
        ),
    }


def listwise_kl(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    student_temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    student = student_scores / max(student_temperature, 1.0e-6)
    teacher = teacher_scores / max(teacher_temperature, 1.0e-6)
    teacher_prob = F.softmax(teacher, dim=-1)
    return F.kl_div(
        F.log_softmax(student, dim=-1),
        teacher_prob,
        reduction='batchmean',
    )


def pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    positives = labels > 0.0
    negatives = labels <= 0.0
    valid = positives.any(dim=-1) & negatives.any(dim=-1)
    if not bool(valid.any()):
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    pos = scores.masked_fill(~positives, torch.finfo(scores.dtype).min)
    neg = scores.masked_fill(~negatives, torch.finfo(scores.dtype).min)
    return F.softplus(
        float(margin) + torch.logsumexp(neg, dim=-1)
        - torch.logsumexp(pos, dim=-1),
    ).masked_select(valid).mean()


def multi_positive_ce(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    positives = labels > 0.0
    if not bool(positives.any()):
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    logits = scores / max(temperature, 1.0e-6)
    pos_logits = logits.masked_fill(~positives, torch.finfo(logits.dtype).min)
    return -(
        torch.logsumexp(pos_logits, dim=-1)
        - torch.logsumexp(logits, dim=-1)
    ).mean()


def concentration_loss(encoded: torch.Tensor, *, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= int(encoded.shape[-1]):
        return torch.zeros((), dtype=encoded.dtype, device=encoded.device)
    values = F.relu(encoded)
    top_mass = torch.topk(values, active_dims, dim=-1).values.sum(dim=-1)
    total_mass = values.sum(dim=-1).clamp_min(1.0e-12)
    return (1.0 - top_mass / total_mass).mean()


def batches(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [
        rows[start:start + batch_size]
        for start in range(0, len(rows), batch_size)
    ]


def top_overlap(student: torch.Tensor, teacher: torch.Tensor, *, k: int) -> float:
    k = min(k, student.numel(), teacher.numel())
    if k <= 0:
        return 0.0
    student_top = set(torch.topk(student, k).indices.detach().cpu().tolist())
    teacher_top = set(torch.topk(teacher, k).indices.detach().cpu().tolist())
    return len(student_top & teacher_top) / float(k)


def rank_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    order = torch.argsort(scores, descending=True)
    ranked = labels[order]
    positives = float((labels > 0.0).sum().item())
    if positives <= 0.0:
        return {'recall_at_10': 0.0, 'mrr': 0.0, 'ndcg_at_10': 0.0}
    top10 = ranked[:10]
    recall = float((top10 > 0.0).sum().item()) / positives
    positive_positions = torch.nonzero(ranked > 0.0, as_tuple=False)
    mrr = 0.0
    if positive_positions.numel():
        mrr = 1.0 / float(int(positive_positions[0].item()) + 1)
    dcg = sum(
        float(gain) / math.log2(index + 2.0)
        for index, gain in enumerate(top10.detach().cpu().tolist())
    )
    ideal = sorted(labels.detach().cpu().tolist(), reverse=True)[:10]
    idcg = sum(
        float(gain) / math.log2(index + 2.0)
        for index, gain in enumerate(ideal)
    )
    return {
        'recall_at_10': recall,
        'mrr': mrr,
        'ndcg_at_10': dcg / idcg if idcg else 0.0,
    }


@torch.no_grad()
def encode_matrix(
    model: SparseProjector,
    matrix: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
    mode: str,
) -> torch.Tensor:
    chunks = []
    for start in range(0, matrix.shape[0], batch_size):
        batch = torch.tensor(
            matrix[start:start + batch_size],
            dtype=torch.float32,
            device=device,
        )
        chunks.append(model.encode(batch, mode=mode).detach().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def exact_overlap_eval(
    model: SparseProjector,
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    eval_query_indices: list[int],
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    doc_sparse = encode_matrix(
        model,
        doc_matrix,
        device=device,
        batch_size=batch_size,
        mode='hard',
    )
    query_sparse = encode_matrix(
        model,
        query_matrix[eval_query_indices],
        device=device,
        batch_size=batch_size,
        mode='hard',
    )
    doc_sparse = F.normalize(doc_sparse, p=2, dim=1)
    query_sparse = F.normalize(query_sparse, p=2, dim=1)
    sparse_scores = query_sparse @ doc_sparse.T
    dense_scores = torch.tensor(
        query_matrix[eval_query_indices] @ doc_matrix.T,
        dtype=torch.float32,
    )
    values: dict[str, list[float]] = defaultdict(list)
    for row in range(sparse_scores.shape[0]):
        values['exact_top10_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=10),
        )
        values['exact_top20_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=20),
        )
        values['exact_top100_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=100),
        )
    return {
        key: float(np.mean(items)) if items else 0.0
        for key, items in values.items()
    }


@torch.no_grad()
def candidate_eval(
    model: SparseProjector,
    rows: list[dict[str, Any]],
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    values: dict[str, list[float]] = defaultdict(list)
    for batch in batches(rows, batch_size):
        tensors = batch_tensors(
            batch,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            device=device,
        )
        q = model.encode(tensors['queries'], mode='hard')
        flat_docs = tensors['docs'].reshape(-1, tensors['docs'].shape[-1])
        d = model.encode(flat_docs, mode='hard').reshape(
            tensors['docs'].shape[0],
            tensors['docs'].shape[1],
            -1,
        )
        scores = cosine_scores(q, d)
        for index in range(scores.shape[0]):
            dense_metrics = rank_metrics(tensors['teacher'][index], tensors['labels'][index])
            sparse_metrics = rank_metrics(scores[index], tensors['labels'][index])
            values['candidate_top10_overlap'].append(
                top_overlap(scores[index], tensors['teacher'][index], k=10),
            )
            values['candidate_ndcg_at_10'].append(sparse_metrics['ndcg_at_10'])
            values['candidate_recall_at_10'].append(sparse_metrics['recall_at_10'])
            values['candidate_mrr'].append(sparse_metrics['mrr'])
            values['candidate_ndcg_tax'].append(
                sparse_metrics['ndcg_at_10'] - dense_metrics['ndcg_at_10'],
            )
    return {
        key: float(np.mean(items)) if items else 0.0
        for key, items in values.items()
    }


def train_variant(
    variant: Variant,
    *,
    rows: list[dict[str, Any]],
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    train_rows = [row for row in rows if str(row.get('split')) == 'train']
    eval_rows = [row for row in rows if str(row.get('split')) != 'train']
    if not train_rows:
        train_rows = list(rows)
    if not eval_rows:
        eval_rows = train_rows
    eval_query_indices = sorted({int(row['query_index']) for row in eval_rows})
    model = SparseProjector(
        input_dim=query_matrix.shape[-1],
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    rng = random.Random(args.seed)
    history = []
    for epoch in range(args.epochs):
        rng.shuffle(train_rows)
        losses: dict[str, list[float]] = defaultdict(list)
        model.train()
        for batch in batches(train_rows, args.batch_rows):
            tensors = batch_tensors(
                batch,
                query_matrix=query_matrix,
                doc_matrix=doc_matrix,
                device=device,
            )
            queries = tensors['queries']
            docs = tensors['docs']
            q_enc = model.encode(queries, mode=variant.train_mode)
            flat_docs = docs.reshape(-1, docs.shape[-1])
            d_enc = model.encode(flat_docs, mode=variant.train_mode).reshape(
                docs.shape[0],
                docs.shape[1],
                -1,
            )
            scores = cosine_scores(q_enc, d_enc)
            kl_loss = listwise_kl(
                scores,
                tensors['teacher'],
                student_temperature=args.student_temperature,
                teacher_temperature=args.teacher_temperature,
            )
            pair_loss = pairwise_loss(
                scores,
                tensors['labels'],
                margin=args.pairwise_margin,
            )
            ce_loss = multi_positive_ce(
                scores,
                tensors['labels'],
                temperature=args.student_temperature,
            )
            encoded = torch.cat([q_enc, d_enc.reshape(-1, d_enc.shape[-1])], dim=0)
            l1_loss = encoded.mean()
            conc_loss = concentration_loss(
                encoded,
                active_dims=args.active_dims,
            )
            recon_loss = torch.zeros((), dtype=scores.dtype, device=device)
            if variant.reconstruction_weight > 0.0:
                raw = torch.cat([queries, flat_docs], dim=0)
                recon_encoded = model.encode(raw, mode=variant.train_mode)
                recon_loss = F.mse_loss(model.reconstruct(recon_encoded), raw)
            loss = (
                variant.kl_weight * kl_loss
                + variant.pairwise_weight * pair_loss
                + variant.ce_weight * ce_loss
                + variant.l1_weight * l1_loss
                + variant.concentration_weight * conc_loss
                + variant.reconstruction_weight * recon_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses['loss'].append(float(loss.detach().cpu()))
            losses['kl'].append(float(kl_loss.detach().cpu()))
            losses['pairwise'].append(float(pair_loss.detach().cpu()))
            losses['ce'].append(float(ce_loss.detach().cpu()))
            losses['l1'].append(float(l1_loss.detach().cpu()))
            losses['concentration'].append(float(conc_loss.detach().cpu()))
            losses['reconstruction'].append(float(recon_loss.detach().cpu()))
        if epoch == 0 or (epoch + 1) == args.epochs or (epoch + 1) % 5 == 0:
            candidate_metrics = candidate_eval(
                model,
                eval_rows,
                query_matrix=query_matrix,
                doc_matrix=doc_matrix,
                device=device,
                batch_size=args.batch_rows,
            )
            exact_metrics = exact_overlap_eval(
                model,
                query_matrix=query_matrix,
                doc_matrix=doc_matrix,
                eval_query_indices=eval_query_indices,
                device=device,
                batch_size=max(args.batch_rows * 64, 256),
            )
            history.append({
                'epoch': epoch + 1,
                'train': {
                    key: float(np.mean(items)) if items else 0.0
                    for key, items in losses.items()
                },
                'candidate_eval': candidate_metrics,
                'exact_eval': exact_metrics,
            })
    return {
        'variant': variant.__dict__,
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
        'history': history,
        'final_candidate_eval': history[-1]['candidate_eval'],
        'final_exact_eval': history[-1]['exact_eval'],
    }


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M362 Dense-Neighborhood Loss Redesign',
        '',
        'This canary tests whether changing the fundamental representation '
        'loss improves exact dense top-k preservation. It uses dense '
        'embeddings only: no BM25, no scorer, no qrel admission.',
        '',
        '## Setup',
        '',
        f"- `m80_dir`: `{payload['inputs']['m80_dir']}`",
        f"- `device`: `{payload['device']}`",
        f"- `docs`: `{payload['docs']}`",
        f"- `queries`: `{payload['queries']}`",
        f"- `latent_dims`: `{payload['arguments']['latent_dims']}`",
        f"- `active_dims`: `{payload['arguments']['active_dims']}`",
        f"- `epochs`: `{payload['arguments']['epochs']}`",
        '',
        '## Final Metrics',
        '',
        '| Variant | Train mode | Exact O@10 | Exact O@20 | Exact O@100 | '
        'Candidate O@10 | Candidate NDCG tax | Candidate recall@10 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for result in payload['results']:
        exact = result['final_exact_eval']
        cand = result['final_candidate_eval']
        variant = result['variant']
        lines.append(
            f"| `{variant['name']}` | `{variant['train_mode']}` | "
            f"{exact.get('exact_top10_overlap', 0.0):.4f} | "
            f"{exact.get('exact_top20_overlap', 0.0):.4f} | "
            f"{exact.get('exact_top100_overlap', 0.0):.4f} | "
            f"{cand.get('candidate_top10_overlap', 0.0):.4f} | "
            f"{cand.get('candidate_ndcg_tax', 0.0):+.4f} | "
            f"{cand.get('candidate_recall_at_10', 0.0):.4f} |"
        )
    lines.extend([
        '',
        '## Interpretation Guide',
        '',
        '- If soft sparse training beats hard TopK training on exact overlap, '
        'the original hard-routing loss is likely starving useful gradients.',
        '- If both ranking-loss variants beat `recon_baseline`, reconstruction '
        'was the wrong primary objective for dense-faithful retrieval.',
        '- If exact overlap remains low, the next issue is architecture or '
        'support budget, not downstream scorer/admission.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    device = choose_device(args.device)
    variants = [
        parse_variant(raw)
        for raw in (args.variant or DEFAULT_VARIANTS)
    ]
    doc_counts = count_embedding_dimensions(args.m80_dir / 'documents.jsonl')
    query_counts = count_embedding_dimensions(args.m80_dir / 'queries.jsonl')
    embedding_dim = choose_embedding_dim(
        doc_counts,
        query_counts,
        args.embedding_dim,
    )
    docs = stable_sample(
        parse_embedding_rows(
            args.m80_dir / 'documents.jsonl',
            embedding_dim=embedding_dim,
        ),
        limit=args.max_docs,
        rng=rng,
    )
    queries = stable_sample(
        parse_embedding_rows(
            args.m80_dir / 'queries.jsonl',
            embedding_dim=embedding_dim,
        ),
        limit=args.max_queries,
        rng=rng,
    )
    if not docs or not queries:
        raise ValueError('documents and queries must both be non-empty')
    doc_matrix = as_matrix(docs)
    query_matrix = as_matrix(queries)
    rows = build_rows(
        query_matrix,
        doc_matrix,
        [row.split for row in queries],
        [row.source_family for row in queries],
        teacher_top_k=args.teacher_top_k,
        hard_negative_k=args.hard_negative_k,
        random_negative_k=args.random_negative_k,
        top_positive_k=args.top_positive_k,
        seed=args.seed,
    )
    results = [
        train_variant(
            variant,
            rows=rows,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            args=args,
            device=device,
        )
        for variant in variants
    ]
    payload = {
        'schema': 'ii42_m362_dense_loss_redesign_v1',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'inputs': {'m80_dir': str(args.m80_dir)},
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'device': str(device),
        'docs': len(docs),
        'queries': len(queries),
        'dimension_filter': {
            'embedding_dim': embedding_dim,
            'document_dimensions': stringify_counts(doc_counts),
            'query_dimensions': stringify_counts(query_counts),
        },
        'results': results,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / 'm362_dense_loss_redesign.json'
    md_path = args.output_dir / 'm362_dense_loss_redesign.md'
    write_json(json_path, payload)
    render_report(md_path, payload)
    print(f'wrote M362 dense loss JSON -> {json_path}')
    print(f'wrote M362 dense loss report -> {md_path}')


if __name__ == '__main__':
    main()
