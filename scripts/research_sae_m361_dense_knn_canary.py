#!/usr/bin/env python3
"""Run small dense-kNN preservation canaries over M80 embeddings.

This script tests the representation-level hypotheses behind M361 without
requiring old remote checkpoints. It uses existing dense embeddings from the
M80 artifact, builds exact query-to-document dense neighborhoods, and compares
small TopK sparse-projector objectives.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import ensure_dir, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_M80_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m80'
    / 'neutral-stage-a-v0'
)
DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m361-dense-knn-canary')
DEFAULT_VARIANTS = [
    'recon_only:1.0,0.0,0.0,0.0',
    'knn_kl:0.25,1.0,0.0,0.0',
    'knn_kl_pair:0.25,1.0,0.10,0.0',
    'knn_kl_ce:0.25,1.0,0.0,0.20',
]

T = TypeVar('T')


@dataclass(frozen=True)
class TextEmbedding:
    row_id: str
    source: str
    source_family: str
    split: str
    text: str
    vector: list[float]


@dataclass(frozen=True)
class Variant:
    name: str
    reconstruction_weight: float
    kl_weight: float
    pairwise_weight: float
    ce_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M361 dense-kNN sparse-preservation canaries.',
    )
    parser.add_argument('--m80-dir', type=Path, default=DEFAULT_M80_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--variant', action='append', default=[])
    parser.add_argument('--max-docs', type=int, default=4096)
    parser.add_argument('--max-queries', type=int, default=128)
    parser.add_argument('--embedding-dim', type=int, default=0)
    parser.add_argument('--teacher-top-k', type=int, default=32)
    parser.add_argument('--random-negative-k', type=int, default=32)
    parser.add_argument('--top-positive-k', type=int, default=5)
    parser.add_argument('--latent-dims', type=int, default=512)
    parser.add_argument('--active-dims', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-rows', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--pairwise-margin', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=361)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def count_embedding_dimensions(path: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    for row in read_jsonl(path):
        vector = row.get('embedding') or []
        if isinstance(vector, list) and vector:
            counts[len(vector)] += 1
        else:
            counts[0] += 1
    return counts


def choose_embedding_dim(
    doc_counts: Counter[int],
    query_counts: Counter[int],
    explicit_dim: int,
) -> int:
    if explicit_dim > 0:
        return explicit_dim
    common_dims = {
        dim for dim in doc_counts
        if dim > 0 and query_counts.get(dim, 0) > 0
    }
    if not common_dims:
        raise ValueError('no common non-empty embedding dimension found')
    return max(
        common_dims,
        key=lambda dim: (doc_counts[dim] + query_counts[dim], dim),
    )


def stringify_counts(counts: Counter[int]) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in sorted(counts.items())
    }


def parse_embedding_rows(path: Path, *, embedding_dim: int) -> list[TextEmbedding]:
    rows = []
    for row in read_jsonl(path):
        vector = row.get('embedding') or []
        if not isinstance(vector, list) or len(vector) != embedding_dim:
            continue
        rows.append(TextEmbedding(
            row_id=str(row.get('id') or row.get('record_id')),
            source=str(row.get('source') or 'unknown'),
            source_family=str(row.get('source_family') or 'unknown'),
            split=str(row.get('split') or 'unknown'),
            text=str(row.get('text') or ''),
            vector=[float(value) for value in vector],
        ))
    return rows


def stable_sample(
    rows: list[T],
    *,
    limit: int,
    rng: random.Random,
) -> list[T]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    return [rows[index] for index in sorted(indices[:limit])]


def parse_variant(raw: str) -> Variant:
    name, sep, values = raw.partition(':')
    if not sep:
        raise ValueError(f'invalid variant: {raw}')
    parts = [float(value) for value in values.split(',')]
    if len(parts) != 4:
        raise ValueError(f'variant needs four weights: {raw}')
    return Variant(name, parts[0], parts[1], parts[2], parts[3])


def choose_device(raw: str) -> torch.device:
    if raw != 'auto':
        return torch.device(raw)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None:
        if torch.backends.mps.is_available():
            return torch.device('mps')
    return torch.device('cpu')


def as_matrix(rows: list[TextEmbedding]) -> np.ndarray:
    dimensions = {len(row.vector) for row in rows}
    if len(dimensions) != 1:
        raise ValueError(f'expected exactly one embedding dimension: {dimensions}')
    matrix = np.asarray([row.vector for row in rows], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def build_knn_rows(
    queries: list[TextEmbedding],
    docs: list[TextEmbedding],
    *,
    teacher_top_k: int,
    random_negative_k: int,
    top_positive_k: int,
    seed: int,
) -> dict[str, Any]:
    query_matrix = as_matrix(queries)
    doc_matrix = as_matrix(docs)
    dense_scores = query_matrix @ doc_matrix.T
    rng = random.Random(seed)
    rows = []
    all_doc_indices = list(range(len(docs)))
    for query_index, query in enumerate(queries):
        scores = dense_scores[query_index]
        top_count = min(teacher_top_k, len(docs))
        if top_count <= 0:
            continue
        top_indices = np.argpartition(-scores, top_count - 1)[:top_count]
        top_indices = sorted(
            (int(index) for index in top_indices),
            key=lambda index: float(scores[index]),
            reverse=True,
        )
        negatives = [
            index for index in all_doc_indices
            if index not in set(top_indices)
        ]
        rng.shuffle(negatives)
        sampled = top_indices + negatives[:random_negative_k]
        labels = [
            1.0 if index in set(top_indices[:top_positive_k]) else 0.0
            for index in sampled
        ]
        rows.append({
            'query_index': query_index,
            'doc_indices': sampled,
            'teacher_scores': [float(scores[index]) for index in sampled],
            'labels': labels,
            'split': query.split,
            'source_family': query.source_family,
            'source': query.source,
        })
    return {
        'queries': query_matrix,
        'docs': doc_matrix,
        'rows': rows,
    }


class TopKSparseProjector(nn.Module):
    def __init__(self, *, input_dim: int, latent_dims: int, active_dims: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dims = int(latent_dims)
        self.active_dims = int(active_dims)
        self.encoder = nn.Linear(self.input_dim, self.latent_dims)
        self.decoder = nn.Linear(self.latent_dims, self.input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        activations = torch.relu(self.encoder(x))
        if self.active_dims >= self.latent_dims:
            return activations
        _, indices = torch.topk(activations, self.active_dims, dim=-1)
        mask = torch.zeros_like(activations)
        mask.scatter_(1, indices, 1.0)
        return activations * mask

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sparse = self.encode(x)
        return self.decoder(sparse), sparse


def sparse_scores(
    model: TopKSparseProjector,
    queries: torch.Tensor,
    docs: torch.Tensor,
) -> torch.Tensor:
    query_sparse = model.encode(queries)
    flat_docs = docs.reshape(-1, docs.shape[-1])
    doc_sparse = model.encode(flat_docs).reshape(
        docs.shape[0],
        docs.shape[1],
        -1,
    )
    query_norm = query_sparse.norm(dim=-1).clamp_min(1.0e-12)
    doc_norm = doc_sparse.norm(dim=-1).clamp_min(1.0e-12)
    dot = torch.einsum('bd,bnd->bn', query_sparse, doc_sparse)
    return dot / (query_norm.unsqueeze(1) * doc_norm)


def masked_kl(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    student_temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    student_logits = student_scores / max(student_temperature, 1.0e-6)
    teacher_logits = teacher_scores / max(teacher_temperature, 1.0e-6)
    teacher = F.softmax(teacher_logits, dim=-1)
    return F.kl_div(
        F.log_softmax(student_logits, dim=-1),
        teacher,
        reduction='batchmean',
    )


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
    positive_logits = logits.masked_fill(~positives, torch.finfo(logits.dtype).min)
    return -(
        torch.logsumexp(positive_logits, dim=-1)
        - torch.logsumexp(logits, dim=-1)
    ).mean()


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
    pos_scores = scores.masked_fill(~positives, torch.finfo(scores.dtype).min)
    neg_scores = scores.masked_fill(~negatives, torch.finfo(scores.dtype).min)
    pos = torch.logsumexp(pos_scores, dim=-1)
    neg = torch.logsumexp(neg_scores, dim=-1)
    losses = F.softplus(float(margin) + neg - pos)
    return losses.masked_select(valid).mean()


def batches(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [
        rows[start:start + batch_size]
        for start in range(0, len(rows), batch_size)
    ]


def batch_tensors(
    rows: list[dict[str, Any]],
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    query_indices = [int(row['query_index']) for row in rows]
    doc_indices = [row['doc_indices'] for row in rows]
    queries = torch.tensor(query_matrix[query_indices], dtype=torch.float32)
    docs = torch.tensor(
        np.asarray([
            doc_matrix[np.asarray(indices, dtype=np.int64)]
            for indices in doc_indices
        ]),
        dtype=torch.float32,
    )
    teacher = torch.tensor(
        [row['teacher_scores'] for row in rows],
        dtype=torch.float32,
    )
    labels = torch.tensor([row['labels'] for row in rows], dtype=torch.float32)
    return {
        'queries': queries.to(device),
        'docs': docs.to(device),
        'teacher': teacher.to(device),
        'labels': labels.to(device),
    }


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
    gains = top10.detach().cpu().numpy()
    dcg = sum(
        float(gain) / math.log2(index + 2.0)
        for index, gain in enumerate(gains)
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
def evaluate(
    model: TopKSparseProjector,
    rows: list[dict[str, Any]],
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    metric_values: dict[str, list[float]] = {
        'sparse_recall_at_10': [],
        'sparse_mrr': [],
        'sparse_ndcg_at_10': [],
        'dense_recall_at_10': [],
        'dense_mrr': [],
        'dense_ndcg_at_10': [],
        'top10_overlap': [],
        'top20_overlap': [],
    }
    family_values: dict[str, dict[str, list[float]]] = {}
    for batch in batches(rows, batch_size):
        tensors = batch_tensors(
            batch,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            device=device,
        )
        student = sparse_scores(model, tensors['queries'], tensors['docs'])
        teacher = tensors['teacher']
        labels = tensors['labels']
        for index, row in enumerate(batch):
            dense_metrics = rank_metrics(teacher[index], labels[index])
            sparse_metrics = rank_metrics(student[index], labels[index])
            metric_values['dense_recall_at_10'].append(
                dense_metrics['recall_at_10'],
            )
            metric_values['dense_mrr'].append(dense_metrics['mrr'])
            metric_values['dense_ndcg_at_10'].append(
                dense_metrics['ndcg_at_10'],
            )
            metric_values['sparse_recall_at_10'].append(
                sparse_metrics['recall_at_10'],
            )
            metric_values['sparse_mrr'].append(sparse_metrics['mrr'])
            metric_values['sparse_ndcg_at_10'].append(
                sparse_metrics['ndcg_at_10'],
            )
            metric_values['top10_overlap'].append(
                top_overlap(student[index], teacher[index], k=10),
            )
            metric_values['top20_overlap'].append(
                top_overlap(student[index], teacher[index], k=20),
            )
            family = str(row.get('source_family') or 'unknown')
            family_values.setdefault(family, defaultdict(list))
            family_values[family]['sparse_ndcg_at_10'].append(
                sparse_metrics['ndcg_at_10'],
            )
            family_values[family]['top10_overlap'].append(
                metric_values['top10_overlap'][-1],
            )

    out = {
        key: float(np.mean(values)) if values else 0.0
        for key, values in metric_values.items()
    }
    out['sparse_tax_ndcg_at_10'] = (
        out['sparse_ndcg_at_10'] - out['dense_ndcg_at_10']
    )
    out['sparse_tax_mrr'] = out['sparse_mrr'] - out['dense_mrr']
    out['sparse_tax_recall_at_10'] = (
        out['sparse_recall_at_10'] - out['dense_recall_at_10']
    )
    out['families'] = {
        family: {
            key: float(np.mean(values)) if values else 0.0
            for key, values in payload.items()
        }
        for family, payload in family_values.items()
    }
    return out


def train_variant(
    variant: Variant,
    rows: dict[str, Any],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    query_matrix = rows['queries']
    doc_matrix = rows['docs']
    all_rows = list(rows['rows'])
    train_rows = [
        row for row in all_rows
        if str(row.get('split')) == 'train'
    ]
    eval_rows = [
        row for row in all_rows
        if str(row.get('split')) != 'train'
    ]
    if not eval_rows:
        eval_rows = train_rows

    model = TopKSparseProjector(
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
            flat = torch.cat([queries, docs.reshape(-1, docs.shape[-1])], dim=0)
            recon, _ = model(flat)
            recon_loss = torch.mean((recon - flat) ** 2)
            scores = sparse_scores(model, queries, docs)
            kl_loss = masked_kl(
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
            loss = (
                variant.reconstruction_weight * recon_loss
                + variant.kl_weight * kl_loss
                + variant.pairwise_weight * pair_loss
                + variant.ce_weight * ce_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses['loss'].append(float(loss.detach().cpu()))
            losses['reconstruction'].append(float(recon_loss.detach().cpu()))
            losses['kl'].append(float(kl_loss.detach().cpu()))
            losses['pairwise'].append(float(pair_loss.detach().cpu()))
            losses['ce'].append(float(ce_loss.detach().cpu()))
        eval_metrics = evaluate(
            model,
            eval_rows,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            device=device,
            batch_size=args.batch_rows,
        )
        history.append({
            'epoch': epoch + 1,
            'train': {
                key: float(np.mean(value)) if value else 0.0
                for key, value in losses.items()
            },
            'eval': eval_metrics,
        })
    return {
        'variant': variant.__dict__,
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
        'history': history,
        'final_eval': history[-1]['eval'] if history else {},
    }


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dimension_filter = payload.get('dimension_filter', {})
    lines = [
        '# M361 Dense-kNN Sparse Preservation Canary',
        '',
        'This is a small no-checkpoint-required canary over existing M80 dense '
        'embeddings. It tests whether the objective itself moves sparse '
        'rankings toward exact dense neighborhoods.',
        '',
        '## Setup',
        '',
        f"- `m80_dir`: `{payload['inputs']['m80_dir']}`",
        f"- `device`: `{payload['device']}`",
        f"- `embedding_dim`: `{dimension_filter.get('embedding_dim')}`",
        f"- `docs`: `{payload['docs']}`",
        f"- `queries`: `{payload['queries']}`",
        f"- `skipped_docs`: `{dimension_filter.get('skipped_docs')}`",
        f"- `skipped_queries`: `{dimension_filter.get('skipped_queries')}`",
        f"- `latent_dims`: `{payload['arguments']['latent_dims']}`",
        f"- `active_dims`: `{payload['arguments']['active_dims']}`",
        f"- `epochs`: `{payload['arguments']['epochs']}`",
        '',
        '## Results',
        '',
        '| Variant | Top10 overlap | Top20 overlap | Sparse NDCG@10 | '
        'Dense NDCG@10 | NDCG tax | MRR tax | Recall tax |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for result in payload['results']:
        final = result['final_eval']
        lines.append(
            f"| `{result['variant']['name']}` | "
            f"{final.get('top10_overlap', 0.0):.4f} | "
            f"{final.get('top20_overlap', 0.0):.4f} | "
            f"{final.get('sparse_ndcg_at_10', 0.0):.4f} | "
            f"{final.get('dense_ndcg_at_10', 0.0):.4f} | "
            f"{final.get('sparse_tax_ndcg_at_10', 0.0):+.4f} | "
            f"{final.get('sparse_tax_mrr', 0.0):+.4f} | "
            f"{final.get('sparse_tax_recall_at_10', 0.0):+.4f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If `knn_kl` materially beats `recon_only`, reconstruction-only SAE '
        'is confirmed as objective-misaligned for dense preservation.',
        '- If `pairwise` or `CE` improves top overlap while hurting recall tax, '
        'ranking supervision is useful but can distort neighborhood coverage.',
        '- These are canary-scale results. A promotion decision still requires '
        'current M320/M344 atom export and full dense top-k overlap.',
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
    knn_rows = build_knn_rows(
        queries,
        docs,
        teacher_top_k=args.teacher_top_k,
        random_negative_k=args.random_negative_k,
        top_positive_k=args.top_positive_k,
        seed=args.seed,
    )
    results = [
        train_variant(variant, knn_rows, args=args, device=device)
        for variant in variants
    ]
    payload = {
        'schema': 'ii42_m361_dense_knn_canary_v1',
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
            'skipped_docs': sum(doc_counts.values()) - doc_counts[embedding_dim],
            'skipped_queries': (
                sum(query_counts.values()) - query_counts[embedding_dim]
            ),
        },
        'results': results,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / 'm361_dense_knn_canary.json'
    md_path = args.output_dir / 'm361_dense_knn_canary.md'
    write_json(json_path, payload)
    render_report(md_path, payload)
    print(f'wrote M361 dense-kNN canary JSON -> {json_path}')
    print(f'wrote M361 dense-kNN canary report -> {md_path}')


if __name__ == '__main__':
    main()
