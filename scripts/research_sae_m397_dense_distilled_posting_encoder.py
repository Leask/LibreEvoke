#!/usr/bin/env python3
"""M397 dense-distilled posting encoder canary.

This is not a traditional SAE experiment. It trains a small dense-to-posting
encoder so existing dense embeddings can emit signed sparse postings directly.
The training target is dense-teacher score preservation, not reconstruction.

Qrels are used only for final evaluation.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    pca_rotation,
    rows_from_scores,
    score_source,
    select_budget,
    summarize,
    top_indices,
    topk_sparse,
    write_json,
    zscore,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m397-dense-distilled-posting-encoder')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_VARIANTS = 'shared,dual'


@dataclass(frozen=True)
class PairBatch:
    query_indices: np.ndarray
    doc_indices: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


class DensePostingEncoder(nn.Module):
    def __init__(self, input_dims: int, posting_dims: int, variant: str):
        super().__init__()
        self.variant = variant
        self.doc_head = nn.Linear(input_dims, posting_dims, bias=False)
        if variant == 'shared':
            self.query_head = self.doc_head
        elif variant == 'dual':
            self.query_head = nn.Linear(input_dims, posting_dims, bias=False)
        else:
            raise ValueError(f'unknown variant: {variant}')

    def project_docs(self, docs: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.doc_head(docs), dim=-1)

    def project_queries(self, queries: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.query_head(queries), dim=-1)

    def forward(self, queries: torch.Tensor, docs: torch.Tensor) -> torch.Tensor:
        query_postings = self.project_queries(queries)
        doc_postings = self.project_docs(docs)
        return (query_postings * doc_postings).sum(dim=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a dense-teacher distilled posting encoder canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--variants', default=DEFAULT_VARIANTS)
    parser.add_argument('--posting-dims', type=int, default=256)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10,0.18')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--teacher-top-k', type=int, default=64)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-pairs', type=int, default=120000)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--seed', type=int, default=397)
    parser.add_argument('--report-name', default='m397_dense_posting_encoder.md')
    parser.add_argument('--json-name', default='m397_dense_posting_encoder.json')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_float_csv(raw: str) -> list[float]:
    values = [float(item) for item in parse_csv(raw)]
    if not values:
        raise ValueError('float csv must not be empty')
    return values


def alpha_suffix(alpha: float) -> str:
    return f'a{int(round(alpha * 100)):03d}'


def log(message: str) -> None:
    print(f'[m397] {message}', flush=True)


def split_queries(
    query_count: int,
    *,
    fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < fraction < 1.0:
        raise ValueError('train-query-fraction must be between 0 and 1')
    rng = np.random.default_rng(seed)
    indices = np.arange(query_count, dtype=np.int64)
    rng.shuffle(indices)
    train_count = max(1, int(round(query_count * fraction)))
    train = np.asarray(sorted(indices[:train_count].tolist()), dtype=np.int64)
    eval_indices = np.asarray(sorted(indices[train_count:].tolist()), dtype=np.int64)
    if len(eval_indices) == 0:
        eval_indices = train
    return train, eval_indices


def collect_training_pairs(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    teacher_top_k: int,
    random_negatives: int,
    max_train_pairs: int,
    seed: int,
) -> PairBatch:
    rng = np.random.default_rng(seed)
    query_chunks = []
    doc_chunks = []
    target_chunks = []
    weight_chunks = []
    doc_count = doc_matrix.shape[0]
    for query_index in train_queries.tolist():
        scores = doc_matrix @ query_matrix[int(query_index)]
        positives = top_indices(scores, top_k=teacher_top_k)
        negative_pool = rng.integers(
            0,
            doc_count,
            size=max(random_negatives * 2, random_negatives),
            dtype=np.int64,
        )
        positive_set = {int(index) for index in positives.tolist()}
        negatives = [
            int(index)
            for index in negative_pool.tolist()
            if int(index) not in positive_set
        ][:random_negatives]
        selected = np.asarray(
            positives.tolist() + negatives,
            dtype=np.int64,
        )
        if len(selected) == 0:
            continue
        weights = np.full((len(selected),), 0.25, dtype=np.float32)
        for row_index in range(len(positives)):
            rank = row_index + 1
            weights[row_index] = 1.0 + 6.0 / math.log2(float(rank) + 1.0)
        query_chunks.append(
            np.full((len(selected),), int(query_index), dtype=np.int64),
        )
        doc_chunks.append(selected)
        target_chunks.append(scores[selected].astype(np.float32))
        weight_chunks.append(weights)
    if not query_chunks:
        raise ValueError('no training pairs collected')
    query_indices = np.concatenate(query_chunks)
    doc_indices = np.concatenate(doc_chunks)
    targets = np.concatenate(target_chunks)
    weights = np.concatenate(weight_chunks)
    if len(targets) > max_train_pairs:
        selected = rng.choice(
            np.arange(len(targets)),
            size=max_train_pairs,
            replace=False,
        )
        query_indices = query_indices[selected]
        doc_indices = doc_indices[selected]
        targets = targets[selected]
        weights = weights[selected]
    return PairBatch(
        query_indices=query_indices,
        doc_indices=doc_indices,
        targets=targets,
        weights=weights,
    )


def train_encoder(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    pairs: PairBatch,
    variant: str,
    args: argparse.Namespace,
) -> tuple[DensePostingEncoder, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in variant))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DensePostingEncoder(
        input_dims=doc_matrix.shape[1],
        posting_dims=args.posting_dims,
        variant=variant,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(pairs.query_indices, dtype=torch.long),
        torch.tensor(pairs.doc_indices, dtype=torch.long),
        torch.tensor(pairs.targets, dtype=torch.float32),
        torch.tensor(pairs.weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    doc_tensor = torch.tensor(doc_matrix, dtype=torch.float32, device=device)
    query_tensor = torch.tensor(query_matrix, dtype=torch.float32, device=device)
    losses = []
    model.train()
    for _epoch in range(args.epochs):
        total_loss = 0.0
        total_weight = 0.0
        for query_indices, doc_indices, targets, weights in loader:
            query_indices = query_indices.to(device)
            doc_indices = doc_indices.to(device)
            targets = targets.to(device)
            weights = weights.to(device)
            predictions = model(query_tensor[query_indices], doc_tensor[doc_indices])
            loss = ((predictions - targets) ** 2 * weights).sum()
            loss = loss / torch.clamp(weights.sum(), min=1.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_weight = float(weights.sum().detach().cpu())
            total_loss += float(loss.detach().cpu()) * batch_weight
            total_weight += batch_weight
        losses.append(total_loss / max(total_weight, 1.0))
    return model.cpu(), {
        'device': str(device),
        'examples': int(len(pairs.targets)),
        'losses': [round(float(value), 6) for value in losses],
    }


def project_matrix(
    model: DensePostingEncoder,
    matrix: np.ndarray,
    *,
    kind: str,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(
                matrix[start:start + batch_size],
                dtype=torch.float32,
            )
            if kind == 'doc':
                projected = model.project_docs(batch)
            elif kind == 'query':
                projected = model.project_queries(batch)
            else:
                raise ValueError(f'unknown projection kind: {kind}')
            chunks.append(projected.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def evaluate_posting_source(
    *,
    source: str,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    doc_postings: np.ndarray,
    query_postings: np.ndarray,
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    args: argparse.Namespace,
    bm25: Any | None,
    query_texts: Sequence[str],
) -> tuple[dict[str, Any], dict[str, dict[str, list[tuple[str, float]]]]]:
    doc_sparse = topk_sparse(
        doc_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        query_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    heads = build_coordinate_heads(doc_sparse, prefix=args.prefix)
    doc_count = len(doc_ids)
    budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.budget)),
    )
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    rankings: dict[str, dict[str, list[tuple[str, float]]]] = {source: {}}
    touched: dict[str, list[int]] = {source: []}
    overlap_values: dict[str, list[float]] = {source: []}
    bm25_alphas = parse_float_csv(args.bm25_alphas) if bm25 is not None else []
    for alpha in bm25_alphas:
        alpha_source = f'{source}_bm25_zblend_{alpha_suffix(alpha)}'
        rankings[alpha_source] = {}
        touched[alpha_source] = []
        overlap_values[alpha_source] = []
    scored_query_indices = np.asarray(
        [
            int(query_index)
            for query_index in eval_queries.tolist()
            if query_ids[int(query_index)] in qrels
        ],
        dtype=np.int64,
    )
    dense_top_by_query = dense_top_indices_for_queries(
        doc_matrix=doc_matrix,
        query_matrix=query_matrix,
        query_indices=scored_query_indices,
        top_k=100,
        batch_size=getattr(args, 'query_batch_size', 32),
    )
    for query_index in eval_queries.tolist():
        query_id = query_ids[int(query_index)]
        if query_id not in qrels:
            continue
        candidates = heads.candidates(query_sparse[int(query_index)])
        sparse_scores = doc_sparse[candidates] @ query_sparse[int(query_index)]
        selected = select_budget(candidates, sparse_scores, budget_docs)
        selected_scores = doc_sparse[selected] @ query_sparse[int(query_index)]
        rankings[source][query_id] = rows_from_scores(
            doc_ids=doc_ids,
            doc_indices=selected,
            scores=selected_scores,
            top_k=args.top_k,
        )
        touched[source].append(len(selected))
        dense_top = set(
            int(index)
            for index in dense_top_by_query[int(query_index)].tolist()
        )
        source_top = set(
            int(index)
            for index in selected[
                np.argsort(-selected_scores, kind='mergesort')[:100]
            ].tolist()
        )
        overlap_values[source].append(
            len(dense_top & source_top) / float(max(len(dense_top), 1)),
        )
        if bm25 is None:
            continue
        bm25_scores = bm25.score_query(query_texts[int(query_index)])
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget_docs)
        union = np.asarray(
            sorted(set(selected.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        union_sparse = doc_sparse[union] @ query_sparse[int(query_index)]
        union_sparse_z = zscore(union_sparse)
        union_bm25_z = zscore(bm25_scores[union])
        for alpha in bm25_alphas:
            alpha_source = f'{source}_bm25_zblend_{alpha_suffix(alpha)}'
            union_scores = (1.0 - alpha) * union_sparse_z + alpha * union_bm25_z
            rankings[alpha_source][query_id] = rows_from_scores(
                doc_ids=doc_ids,
                doc_indices=union,
                scores=union_scores,
                top_k=args.top_k,
            )
            touched[alpha_source].append(len(union))
            alpha_top = set(
                int(index)
                for index in union[
                    np.argsort(-union_scores, kind='mergesort')[:100]
                ].tolist()
            )
            overlap_values[alpha_source].append(
                len(dense_top & alpha_top) / float(max(len(dense_top), 1)),
            )
    sources = {}
    for name, source_rankings in rankings.items():
        scored = score_source(rankings=source_rankings, qrels=qrels)
        touched_docs = [float(value) for value in touched[name]]
        scored['fanout'] = {
            'mean_touched_docs': average_float(touched_docs),
            'mean_touched_ratio': average_float(touched_docs) / float(max(doc_count, 1)),
        }
        scored['teacher_overlap'] = {
            'overlap_at_100': average_float(overlap_values[name]),
        }
        sources[name] = scored
    return sources, rankings


def dense_top_indices_for_queries(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_indices: np.ndarray,
    top_k: int,
    batch_size: int,
) -> dict[int, np.ndarray]:
    limit = min(int(top_k), int(doc_matrix.shape[0]))
    if limit <= 0 or len(query_indices) == 0:
        return {}
    batch_size = max(1, int(batch_size))
    try:
        return dense_top_indices_for_queries_torch(
            doc_matrix=doc_matrix,
            query_matrix=query_matrix,
            query_indices=query_indices,
            top_k=limit,
            batch_size=batch_size,
        )
    except RuntimeError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return dense_top_indices_for_queries_numpy(
            doc_matrix=doc_matrix,
            query_matrix=query_matrix,
            query_indices=query_indices,
            top_k=limit,
            batch_size=batch_size,
        )


def dense_top_indices_for_queries_torch(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_indices: np.ndarray,
    top_k: int,
    batch_size: int,
) -> dict[int, np.ndarray]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    doc_tensor = torch.as_tensor(doc_matrix, dtype=torch.float32, device=device)
    results: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(query_indices), batch_size):
            batch_indices = query_indices[start:start + batch_size]
            query_tensor = torch.as_tensor(
                query_matrix[batch_indices],
                dtype=torch.float32,
                device=device,
            )
            scores = query_tensor @ doc_tensor.T
            values, indices = torch.topk(
                scores,
                k=min(int(top_k), scores.shape[1]),
                dim=1,
                sorted=True,
            )
            indices = indices.cpu().numpy()
            for row, query_index in enumerate(batch_indices.tolist()):
                results[int(query_index)] = indices[row].astype(np.int64)
            del scores, values, indices
    return results


def dense_top_indices_for_queries_numpy(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_indices: np.ndarray,
    top_k: int,
    batch_size: int,
) -> dict[int, np.ndarray]:
    doc_t = np.ascontiguousarray(doc_matrix.T)
    results: dict[int, np.ndarray] = {}
    for start in range(0, len(query_indices), batch_size):
        batch_indices = query_indices[start:start + batch_size]
        scores = np.asarray(query_matrix[batch_indices] @ doc_t)
        if int(top_k) >= scores.shape[1]:
            selected = np.tile(
                np.arange(scores.shape[1], dtype=np.int64),
                (scores.shape[0], 1),
            )
        else:
            selected = np.argpartition(-scores, int(top_k) - 1, axis=1)
            selected = selected[:, :int(top_k)]
        for row, query_index in enumerate(batch_indices.tolist()):
            row_scores = scores[row]
            ordered = sorted(
                (int(index) for index in selected[row].tolist()),
                key=lambda index: (-float(row_scores[index]), index),
            )
            results[int(query_index)] = np.asarray(ordered, dtype=np.int64)
    return results


def evaluate_exact_dense(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    top_k: int,
) -> dict[str, Any]:
    rankings = {}
    ranked_by_query = dense_top_indices_for_queries(
        doc_matrix=doc_matrix,
        query_matrix=query_matrix,
        query_indices=np.asarray(
            [
                int(query_index)
                for query_index in eval_queries.tolist()
                if query_ids[int(query_index)] in qrels
            ],
            dtype=np.int64,
        ),
        top_k=top_k,
        batch_size=32,
    )
    for query_index in eval_queries.tolist():
        query_id = query_ids[int(query_index)]
        if query_id not in qrels:
            continue
        indices = ranked_by_query[int(query_index)]
        scores = doc_matrix[indices] @ query_matrix[int(query_index)]
        rankings[query_id] = rows_from_scores(
            doc_ids=doc_ids,
            doc_indices=indices,
            scores=scores,
            top_k=top_k,
        )
    scored = score_source(rankings=rankings, qrels=qrels)
    scored['fanout'] = {
        'mean_touched_docs': float(len(doc_ids)),
        'mean_touched_ratio': 1.0,
    }
    scored['teacher_overlap'] = {'overlap_at_100': 1.0}
    return scored


def average_float(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return round(float(sum(values) / len(values)), 5)


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'load {task}')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_query_ids = {queries.ids[int(index)] for index in eval_queries.tolist()}
    eval_qrels = {
        query_id: rels
        for query_id, rels in qrels.items()
        if query_id in eval_query_ids
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    pairs = collect_training_pairs(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        teacher_top_k=args.teacher_top_k,
        random_negatives=args.random_negatives,
        max_train_pairs=args.max_train_pairs,
        seed=args.seed + len(task),
    )
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    log(f'{task}: pca baseline')
    rotation = pca_rotation(documents.matrix)
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    pca_sources, _rankings = evaluate_posting_source(
        source='m397_pca_doc_coord',
        doc_ids=documents.ids,
        query_ids=queries.ids,
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        doc_postings=documents.matrix @ rotation,
        query_postings=queries.matrix @ rotation,
        eval_queries=eval_queries,
        qrels=eval_qrels,
        args=args,
        bm25=bm25,
        query_texts=queries.texts,
    )
    sources.update(pca_sources)
    training = {}
    for variant in parse_csv(args.variants):
        log(f'{task}: train {variant}')
        model, train_payload = train_encoder(
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            pairs=pairs,
            variant=variant,
            args=args,
        )
        training[variant] = train_payload
        log(f'{task}: evaluate {variant}')
        doc_postings = project_matrix(
            model,
            documents.matrix,
            kind='doc',
            batch_size=args.batch_size,
        )
        query_postings = project_matrix(
            model,
            queries.matrix,
            kind='query',
            batch_size=args.batch_size,
        )
        learned_sources, _rankings = evaluate_posting_source(
            source=f'm397_{variant}_dense_distilled_posting',
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            doc_postings=doc_postings,
            query_postings=query_postings,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            args=args,
            bm25=bm25,
            query_texts=queries.texts,
        )
        sources.update(learned_sources)
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': training,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M397 Dense-Distilled Posting Encoder Canary',
        '',
        'This is a qrels-free training canary. Qrels are used only for final ',
        'evaluation on held-out queries.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Posting dims: `{payload['config']['posting_dims']}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Budget: `{payload['config']['budget']}`",
        f"- BM25 alphas: `{', '.join(map(str, payload['config']['bm25_alphas']))}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} |",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_names = parse_csv(args.tasks)
    units = [
        run_task(args.shared_root / task, args=args)
        for task in task_names
    ]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get('teacher_overlap', {})
                    break
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'bm25_alphas': parse_float_csv(args.bm25_alphas),
            'budget': args.budget,
            'posting_dims': args.posting_dims,
            'shared_root': str(args.shared_root),
            'tasks': task_names,
            'variants': parse_csv(args.variants),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    output_json = args.output_root / args.json_name
    output_md = args.output_root / args.report_name
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
