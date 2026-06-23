#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterable, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    resolve_torch_device,
    sparse_df_counter,
)


SCORERS = ('sparse_dot', 'latent_bm25', 'm310_latent_plus_sparse_dot')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Q3 SAE-only channel autopsy over full-corpus postings.',
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-label', default='')
    parser.add_argument('--dataset', default='')
    parser.add_argument('--profile-name', default='')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=64)
    parser.add_argument('--encode-doc-feature-k', type=int, default=0)
    parser.add_argument('--encode-query-feature-k', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-docs', type=int, default=0)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument(
        '--scorer',
        action='append',
        choices=SCORERS,
        default=[],
        help='Scorer to run. Defaults to all Q3 autopsy scorers.',
    )
    parser.add_argument('--latent-bm25-k1', type=float, default=1.2)
    parser.add_argument('--latent-bm25-b', type=float, default=0.0)
    parser.add_argument('--latent-bm25-idf-gamma', type=float, default=1.0)
    parser.add_argument(
        '--latent-bm25-tf-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='binary',
    )
    parser.add_argument(
        '--latent-bm25-query-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='raw',
    )
    parser.add_argument(
        '--latent-bm25-length-mode',
        choices=['sum', 'l0'],
        default='l0',
    )
    parser.add_argument('--m310-latent-score-weight', type=float, default=1.0)
    parser.add_argument('--m310-sparse-dot-weight', type=float, default=0.1)
    parser.add_argument('--high-df-ratio', type=float, default=0.12)
    parser.add_argument('--score-sample-size', type=int, default=100000)
    parser.add_argument('--write-per-query', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[q3_autopsy] {message}', flush=True)


def transform_value(value: float, *, transform: str) -> float:
    value = max(0.0, float(value))
    if transform == 'raw':
        return value
    if transform == 'sqrt':
        if value <= 0.0:
            return 0.0
        eps = 1.0e-6
        return max(0.0, (max(value, eps) ** 0.5) - eps**0.5)
    if transform == 'log1p':
        return math.log1p(value)
    if transform == 'binary':
        return 1.0 if value > 0.0 else 0.0
    raise ValueError(f'unsupported transform: {transform}')


def quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {'min': 0.0, 'p50': 0.0, 'p90': 0.0, 'p95': 0.0, 'p99': 0.0, 'max': 0.0}
    ordered = sorted(float(value) for value in values)

    def pick(frac: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round(frac * (len(ordered) - 1)))))
        return float(ordered[index])

    return {
        'min': float(ordered[0]),
        'p50': pick(0.50),
        'p90': pick(0.90),
        'p95': pick(0.95),
        'p99': pick(0.99),
        'max': float(ordered[-1]),
    }


def numeric_summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        out = quantiles([])
        out.update({'count': 0.0, 'mean': 0.0})
        return out
    vals = [float(value) for value in values]
    out = quantiles(vals)
    out.update({'count': float(len(vals)), 'mean': float(sum(vals) / len(vals))})
    return out


class ScoreSampler:
    def __init__(self, *, limit: int, seed: int) -> None:
        self.limit = max(0, int(limit))
        self.rng = random.Random(seed)
        self.count = 0
        self.total = 0.0
        self.min_value = float('inf')
        self.max_value = float('-inf')
        self.sample: list[float] = []

    def add(self, value: float) -> None:
        value = float(value)
        self.count += 1
        self.total += value
        self.min_value = min(self.min_value, value)
        self.max_value = max(self.max_value, value)
        if self.limit <= 0:
            return
        if len(self.sample) < self.limit:
            self.sample.append(value)
            return
        index = self.rng.randrange(self.count)
        if index < self.limit:
            self.sample[index] = value

    def add_many(self, values: Iterable[float]) -> None:
        for value in values:
            self.add(float(value))

    def summary(self) -> dict[str, float]:
        if self.count <= 0:
            out = quantiles([])
            out.update({'count': 0.0, 'mean': 0.0, 'sample_count': 0.0})
            return out
        out = quantiles(self.sample)
        out.update(
            {
                'count': float(self.count),
                'mean': float(self.total / self.count),
                'min': float(self.min_value),
                'max': float(self.max_value),
                'sample_count': float(len(self.sample)),
            },
        )
        return out


@dataclass
class LatentIndex:
    postings: dict[int, list[tuple[int, float]]]
    df: Counter[int]
    doc_len: list[float]
    avgdl: float
    doc_count: int
    k1: float
    b: float
    idf_gamma: float

    def idf(self, atom: int) -> float:
        df = float(self.df.get(int(atom), 0))
        raw = math.log1p((self.doc_count - df + 0.5) / max(1.0e-9, df + 0.5))
        if self.idf_gamma != 1.0:
            raw = max(0.0, raw) ** self.idf_gamma
        return float(raw)


def vector_items(vector: Any) -> list[tuple[int, float]]:
    return [
        (int(index), float(value))
        for index, value in zip(vector.indices.tolist(), vector.values.tolist())
        if float(value) != 0.0
    ]


def vector_atom_set(vector: Any) -> set[int]:
    return {atom for atom, _value in vector_items(vector)}


def build_sparse_postings(vectors: Sequence[Any]) -> dict[int, list[tuple[int, float]]]:
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for doc_index, vector in enumerate(vectors):
        for atom, value in vector_items(vector):
            postings[atom].append((doc_index, value))
    return dict(postings)


def build_latent_index(
    vectors: Sequence[Any],
    *,
    tf_transform: str,
    length_mode: str,
    k1: float,
    b: float,
    idf_gamma: float,
) -> LatentIndex:
    if k1 <= 0.0:
        raise ValueError('--latent-bm25-k1 must be positive')
    if not 0.0 <= b <= 1.0:
        raise ValueError('--latent-bm25-b must be in [0, 1]')
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    df: Counter[int] = Counter()
    doc_len: list[float] = []
    for doc_index, vector in enumerate(vectors):
        active = set()
        transformed: list[tuple[int, float]] = []
        for atom, raw_value in vector_items(vector):
            tf = transform_value(raw_value, transform=tf_transform)
            if tf <= 0.0:
                continue
            transformed.append((atom, tf))
            active.add(atom)
        if length_mode == 'sum':
            doc_len.append(float(sum(tf for _atom, tf in transformed)))
        elif length_mode == 'l0':
            doc_len.append(float(len(transformed)))
        else:
            raise ValueError(f'unsupported length mode: {length_mode}')
        for atom, tf in transformed:
            postings[atom].append((doc_index, tf))
        df.update(active)
    avgdl = sum(doc_len) / max(1, len(doc_len))
    if avgdl <= 0.0:
        avgdl = 1.0
    return LatentIndex(
        postings=dict(postings),
        df=df,
        doc_len=doc_len,
        avgdl=float(avgdl),
        doc_count=len(vectors),
        k1=float(k1),
        b=float(b),
        idf_gamma=float(idf_gamma),
    )


def score_sparse_dot(
    query_vector: Any,
    postings: dict[int, list[tuple[int, float]]],
    *,
    high_df_atoms: set[int],
) -> tuple[dict[int, float], dict[str, float]]:
    scores: dict[int, float] = defaultdict(float)
    postings_touched = 0
    high_df_abs = 0.0
    total_abs = 0.0
    for atom, query_value in vector_items(query_vector):
        rows = postings.get(atom, ())
        postings_touched += len(rows)
        for doc_index, doc_value in rows:
            contribution = float(query_value) * float(doc_value)
            scores[doc_index] += contribution
            abs_contribution = abs(contribution)
            total_abs += abs_contribution
            if atom in high_df_atoms:
                high_df_abs += abs_contribution
    return dict(scores), {
        'postings_touched': float(postings_touched),
        'candidate_docs_opened_proxy': float(len(scores)),
        'high_df_contribution_ratio': (
            float(high_df_abs / total_abs) if total_abs > 0.0 else 0.0
        ),
    }


def score_latent_bm25(
    query_vector: Any,
    index: LatentIndex,
    *,
    query_transform: str,
    high_df_atoms: set[int],
) -> tuple[dict[int, float], dict[str, float]]:
    scores: dict[int, float] = defaultdict(float)
    postings_touched = 0
    high_df_abs = 0.0
    total_abs = 0.0
    for atom, raw_query_value in vector_items(query_vector):
        query_weight = transform_value(raw_query_value, transform=query_transform)
        if query_weight <= 0.0:
            continue
        rows = index.postings.get(atom, ())
        if not rows:
            continue
        idf = index.idf(atom)
        postings_touched += len(rows)
        for doc_index, tf in rows:
            norm = index.k1 * (
                1.0 - index.b
                + index.b * index.doc_len[doc_index] / max(1.0e-9, index.avgdl)
            )
            saturated = (tf * (index.k1 + 1.0)) / max(1.0e-9, tf + norm)
            contribution = float(query_weight) * idf * saturated
            scores[doc_index] += contribution
            abs_contribution = abs(contribution)
            total_abs += abs_contribution
            if atom in high_df_atoms:
                high_df_abs += abs_contribution
    return dict(scores), {
        'postings_touched': float(postings_touched),
        'candidate_docs_opened_proxy': float(len(scores)),
        'high_df_contribution_ratio': (
            float(high_df_abs / total_abs) if total_abs > 0.0 else 0.0
        ),
    }


def row_minmax(values: dict[int, float], keys: set[int]) -> dict[int, float]:
    if not keys:
        return {}
    raw = [float(values.get(key, 0.0)) for key in keys]
    low = min(raw)
    high = max(raw)
    span = high - low
    if span <= 1.0e-12:
        return {key: 0.0 for key in keys}
    return {key: (float(values.get(key, 0.0)) - low) / span for key in keys}


def score_m310_plus_sparse(
    latent_scores: dict[int, float],
    sparse_scores: dict[int, float],
    latent_stats: dict[str, float],
    sparse_stats: dict[str, float],
    *,
    latent_weight: float,
    sparse_weight: float,
) -> tuple[dict[int, float], dict[str, float]]:
    keys = set(latent_scores) | set(sparse_scores)
    latent_norm = row_minmax(latent_scores, keys)
    sparse_norm = row_minmax(sparse_scores, keys)
    scores = {
        key: float(latent_weight) * latent_norm.get(key, 0.0)
        + float(sparse_weight) * sparse_norm.get(key, 0.0)
        for key in keys
    }
    total_touched = (
        float(latent_stats.get('postings_touched', 0.0))
        + float(sparse_stats.get('postings_touched', 0.0))
    )
    high_df = (
        float(latent_weight)
        * float(latent_stats.get('high_df_contribution_ratio', 0.0))
        + float(sparse_weight)
        * float(sparse_stats.get('high_df_contribution_ratio', 0.0))
    ) / max(1.0e-9, float(latent_weight) + float(sparse_weight))
    return scores, {
        'postings_touched': total_touched,
        'candidate_docs_opened_proxy': float(len(keys)),
        'high_df_contribution_ratio': float(high_df),
    }


def rank_scores(
    scores: dict[int, float],
    *,
    doc_ids: Sequence[str],
    top_k: int,
) -> list[tuple[int, float]]:
    return sorted(
        scores.items(),
        key=lambda item: (-float(item[1]), str(doc_ids[int(item[0])])),
    )[:top_k]


def first_positive_rank(
    scores: dict[int, float],
    relevant_doc_indices: set[int],
    *,
    doc_ids: Sequence[str],
) -> int | None:
    if not relevant_doc_indices or not (set(scores) & relevant_doc_indices):
        return None
    for rank, (doc_index, _score) in enumerate(
        sorted(
            scores.items(),
            key=lambda item: (-float(item[1]), str(doc_ids[int(item[0])])),
        ),
        start=1,
    ):
        if int(doc_index) in relevant_doc_indices:
            return rank
    return None


def metric_from_first_ranks(ranks: Sequence[int | None], relevant_counts: Sequence[int]) -> dict[str, float]:
    rows = max(1, len(ranks))
    top20 = sum(1 for rank in ranks if rank is not None and rank <= 20)
    top100 = sum(1 for rank in ranks if rank is not None and rank <= 100)
    rr20 = [
        1.0 / float(rank)
        if rank is not None and rank <= 20
        else 0.0
        for rank in ranks
    ]
    recall100 = [
        1.0 / max(1.0, float(rel_count))
        if rank is not None and rank <= 100
        else 0.0
        for rank, rel_count in zip(ranks, relevant_counts)
    ]
    return {
        'first_positive_top20': float(top20 / rows),
        'first_positive_top100': float(top100 / rows),
        'mrr@20_proxy': float(sum(rr20) / rows),
        'recall@100_proxy': float(sum(recall100) / rows),
    }


def read_data(args: argparse.Namespace) -> tuple[
    list[str],
    list[str],
    torch.Tensor,
    list[str],
    list[str],
    torch.Tensor,
    list[set[str]],
]:
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    if args.max_docs > 0:
        doc_rows = doc_rows[: int(args.max_docs)]
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    doc_ids, doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embedded_docs = set(doc_ids)
    keep = [
        index for index, rel in enumerate(relevant)
        if rel & embedded_docs
    ]
    if args.max_queries > 0:
        keep = keep[: int(args.max_queries)]
    query_ids = [query_ids[index] for index in keep]
    query_texts = [query_texts[index] for index in keep]
    query_embeddings = query_embeddings[keep]
    relevant = [relevant[index] & embedded_docs for index in keep]
    return (
        doc_ids,
        doc_texts,
        doc_embeddings,
        query_ids,
        query_texts,
        query_embeddings,
        relevant,
    )


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = str(args.dataset or args.corpus_root.name)
    checkpoint_label = str(args.checkpoint_label or args.checkpoint.parent.name)
    profile_name = str(
        args.profile_name
        or f'q{int(args.query_active_k)}_d{int(args.doc_active_k)}',
    )
    scorers = tuple(args.scorer or SCORERS)
    device = resolve_torch_device(str(args.device))

    log(f'loading data dataset={dataset} root={args.corpus_root}')
    (
        doc_ids,
        _doc_texts,
        doc_embeddings,
        query_ids,
        _query_texts,
        query_embeddings,
        relevant,
    ) = read_data(args)
    doc_id_to_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    relevant_indices = [
        {doc_id_to_index[doc_id] for doc_id in rel if doc_id in doc_id_to_index}
        for rel in relevant
    ]
    relevant_counts = [len(row) for row in relevant_indices]

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(
        args.checkpoint,
        device=device,
        query_feature_k_override=int(args.encode_query_feature_k) or None,
        doc_feature_k_override=int(args.encode_doc_feature_k) or None,
    )
    scoring = SparseDotConfig(normalize=False, score_scale=1.0)

    log(f'encoding documents n={len(doc_ids)}')
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=int(args.doc_batch_size),
        device=device,
    )
    if args.doc_active_k > 0:
        doc_vectors = clip_sparse_vectors(
            doc_vectors,
            active_k=int(args.doc_active_k),
        )
    log(f'encoding queries n={len(query_ids)}')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=int(args.query_batch_size),
        device=device,
    )
    if args.query_active_k > 0:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=int(args.query_active_k),
        )

    doc_active_counts = [len(vector_items(vector)) for vector in doc_vectors]
    query_active_counts = [len(vector_items(vector)) for vector in query_vectors]
    doc_df = sparse_df_counter(doc_vectors)
    high_df_cutoff = int(float(args.high_df_ratio) * max(1, len(doc_vectors)))
    high_df_atoms = {
        int(atom) for atom, count in doc_df.items()
        if int(count) >= high_df_cutoff
    }
    top_atom_df = [
        {
            'atom': int(atom),
            'df': int(count),
            'df_ratio': float(count / max(1, len(doc_vectors))),
        }
        for atom, count in doc_df.most_common(32)
    ]

    log('building postings')
    sparse_postings = build_sparse_postings(doc_vectors)
    latent_index = build_latent_index(
        doc_vectors,
        tf_transform=str(args.latent_bm25_tf_transform),
        length_mode=str(args.latent_bm25_length_mode),
        k1=float(args.latent_bm25_k1),
        b=float(args.latent_bm25_b),
        idf_gamma=float(args.latent_bm25_idf_gamma),
    )

    positive_pair_overlaps: list[float] = []
    query_any_positive_overlap = 0
    per_query_rows: list[dict[str, Any]] = []
    doc_atom_sets = [vector_atom_set(vector) for vector in doc_vectors]
    query_atom_sets = [vector_atom_set(vector) for vector in query_vectors]
    for query_index, query_atoms in enumerate(query_atom_sets):
        overlaps = []
        for doc_index in relevant_indices[query_index]:
            overlap = len(query_atoms & doc_atom_sets[doc_index])
            positive_pair_overlaps.append(float(overlap))
            overlaps.append(overlap)
        if any(value > 0 for value in overlaps):
            query_any_positive_overlap += 1

    scorer_rows: dict[str, dict[str, Any]] = {}
    scorer_runtime_rows: list[dict[str, Any]] = []
    score_samplers = {
        scorer: ScoreSampler(limit=int(args.score_sample_size), seed=131 + index)
        for index, scorer in enumerate(scorers)
    }
    positive_score_samplers = {
        scorer: ScoreSampler(limit=int(args.score_sample_size), seed=919 + index)
        for index, scorer in enumerate(scorers)
    }
    first_ranks: dict[str, list[int | None]] = {scorer: [] for scorer in scorers}
    posting_touched: dict[str, list[float]] = {scorer: [] for scorer in scorers}
    opened_docs: dict[str, list[float]] = {scorer: [] for scorer in scorers}
    high_df_contrib: dict[str, list[float]] = {scorer: [] for scorer in scorers}
    inclusion: dict[str, list[float]] = {scorer: [] for scorer in scorers}
    top20_hits: dict[str, list[float]] = {scorer: [] for scorer in scorers}
    top100_hits: dict[str, list[float]] = {scorer: [] for scorer in scorers}

    for query_index, query_vector in enumerate(query_vectors):
        if (query_index + 1) % 100 == 0:
            log(f'scoring query {query_index + 1}/{len(query_vectors)}')
        sparse_scores, sparse_stats = score_sparse_dot(
            query_vector,
            sparse_postings,
            high_df_atoms=high_df_atoms,
        )
        latent_scores, latent_stats = score_latent_bm25(
            query_vector,
            latent_index,
            query_transform=str(args.latent_bm25_query_transform),
            high_df_atoms=high_df_atoms,
        )
        m310_scores, m310_stats = score_m310_plus_sparse(
            latent_scores,
            sparse_scores,
            latent_stats,
            sparse_stats,
            latent_weight=float(args.m310_latent_score_weight),
            sparse_weight=float(args.m310_sparse_dot_weight),
        )
        score_bundle = {
            'sparse_dot': (sparse_scores, sparse_stats),
            'latent_bm25': (latent_scores, latent_stats),
            'm310_latent_plus_sparse_dot': (m310_scores, m310_stats),
        }
        query_report: dict[str, Any] = {
            'query_id': query_ids[query_index],
            'query_active_atom_count': int(query_active_counts[query_index]),
            'relevant_count': int(relevant_counts[query_index]),
            'positive_overlap_max': max(
                [
                    len(query_atom_sets[query_index] & doc_atom_sets[doc_index])
                    for doc_index in relevant_indices[query_index]
                ],
                default=0,
            ),
            'scorers': {},
        }
        rel_indices = relevant_indices[query_index]
        for scorer in scorers:
            scores, stats = score_bundle[scorer]
            score_samplers[scorer].add_many(scores.values())
            for doc_index in rel_indices:
                positive_score_samplers[scorer].add(scores.get(doc_index, 0.0))
            rank = first_positive_rank(scores, rel_indices, doc_ids=doc_ids)
            first_ranks[scorer].append(rank)
            included = bool(set(scores) & rel_indices)
            ranking = rank_scores(scores, doc_ids=doc_ids, top_k=int(args.top_k))
            top_docs = {doc_index for doc_index, _score in ranking}
            top20_docs = {doc_index for doc_index, _score in ranking[:20]}
            top20_hit = bool(top20_docs & rel_indices)
            top100_hit = bool(top_docs & rel_indices)
            posting_touched[scorer].append(float(stats['postings_touched']))
            opened_docs[scorer].append(float(stats['candidate_docs_opened_proxy']))
            high_df_contrib[scorer].append(float(stats['high_df_contribution_ratio']))
            inclusion[scorer].append(1.0 if included else 0.0)
            top20_hits[scorer].append(1.0 if top20_hit else 0.0)
            top100_hits[scorer].append(1.0 if top100_hit else 0.0)
            query_report['scorers'][scorer] = {
                'candidate_docs_opened_proxy': int(stats['candidate_docs_opened_proxy']),
                'first_positive_rank': rank,
                'first_positive_top20': top20_hit,
                'first_positive_top100': top100_hit,
                'positive_candidate_inclusion': included,
                'postings_touched': int(stats['postings_touched']),
            }
        if args.write_per_query:
            per_query_rows.append(query_report)

    positive_zero_pairs = sum(1 for value in positive_pair_overlaps if value <= 0.0)
    overlap_summary = numeric_summary(positive_pair_overlaps)
    query_count = max(1, len(query_ids))
    base_summary = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_label': checkpoint_label,
        'dataset': dataset,
        'profile_name': profile_name,
        'query_active_k': int(args.query_active_k),
        'doc_active_k': int(args.doc_active_k),
        'encode_query_feature_k': int(args.encode_query_feature_k) or None,
        'encode_doc_feature_k': int(args.encode_doc_feature_k) or None,
        'documents': int(len(doc_ids)),
        'queries': int(len(query_ids)),
        'query_active_atom_count': numeric_summary(query_active_counts),
        'doc_active_atom_count': numeric_summary(doc_active_counts),
        'qrel_positive_overlap': overlap_summary,
        'positive_overlap_zero_rate': (
            float(positive_zero_pairs / max(1, len(positive_pair_overlaps)))
        ),
        'query_any_positive_overlap_rate': float(query_any_positive_overlap / query_count),
        'high_df': {
            'cutoff': int(high_df_cutoff),
            'ratio': float(args.high_df_ratio),
            'atom_count': int(len(high_df_atoms)),
            'top_atom_df': top_atom_df,
        },
        'latent_bm25': {
            'b': float(args.latent_bm25_b),
            'idf_gamma': float(args.latent_bm25_idf_gamma),
            'k1': float(args.latent_bm25_k1),
            'length_mode': str(args.latent_bm25_length_mode),
            'query_transform': str(args.latent_bm25_query_transform),
            'tf_transform': str(args.latent_bm25_tf_transform),
        },
    }

    for scorer in scorers:
        rank_values = [float(rank) for rank in first_ranks[scorer] if rank is not None]
        scorer_summary = {
            **base_summary,
            'scorer': scorer,
            'first_positive_rank': numeric_summary(rank_values),
            **metric_from_first_ranks(first_ranks[scorer], relevant_counts),
            'positive_candidate_inclusion_rate': float(
                sum(inclusion[scorer]) / max(1, len(inclusion[scorer])),
            ),
            'positive_first_top20_rate': float(
                sum(top20_hits[scorer]) / max(1, len(top20_hits[scorer])),
            ),
            'positive_first_top100_rate': float(
                sum(top100_hits[scorer]) / max(1, len(top100_hits[scorer])),
            ),
            'score_distribution': score_samplers[scorer].summary(),
            'positive_score_distribution': positive_score_samplers[scorer].summary(),
            'postings_touched': numeric_summary(posting_touched[scorer]),
            'candidate_docs_opened_proxy': numeric_summary(opened_docs[scorer]),
            'high_df_contribution': numeric_summary(high_df_contrib[scorer]),
        }
        scorer_rows[scorer] = scorer_summary
        scorer_runtime_rows.append(scorer_summary)

    payload = {
        'base': base_summary,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'elapsed_seconds': time.perf_counter() - started,
        'scorers': scorer_rows,
    }
    json_path = args.output_dir / 'q3_sae_channel_autopsy.json'
    tsv_path = args.output_dir / 'q3_sae_channel_autopsy.tsv'
    write_json(json_path, payload)
    tsv_columns = [
        'checkpoint_label',
        'dataset',
        'profile_name',
        'scorer',
        'queries',
        'documents',
        'query_active_mean',
        'doc_active_mean',
        'positive_overlap_mean',
        'positive_overlap_zero_rate',
        'query_any_positive_overlap_rate',
        'positive_candidate_inclusion_rate',
        'first_positive_rank_mean',
        'first_positive_top20',
        'first_positive_top100',
        'recall@100_proxy',
        'mrr@20_proxy',
        'postings_touched_mean',
        'candidate_docs_opened_proxy_mean',
        'high_df_contribution_mean',
    ]
    with tsv_path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(tsv_columns) + '\n')
        for row in scorer_runtime_rows:
            values = {
                'checkpoint_label': row['checkpoint_label'],
                'dataset': row['dataset'],
                'profile_name': row['profile_name'],
                'scorer': row['scorer'],
                'queries': row['queries'],
                'documents': row['documents'],
                'query_active_mean': row['query_active_atom_count']['mean'],
                'doc_active_mean': row['doc_active_atom_count']['mean'],
                'positive_overlap_mean': row['qrel_positive_overlap']['mean'],
                'positive_overlap_zero_rate': row['positive_overlap_zero_rate'],
                'query_any_positive_overlap_rate': row['query_any_positive_overlap_rate'],
                'positive_candidate_inclusion_rate': row['positive_candidate_inclusion_rate'],
                'first_positive_rank_mean': row['first_positive_rank']['mean'],
                'first_positive_top20': row['first_positive_top20'],
                'first_positive_top100': row['first_positive_top100'],
                'recall@100_proxy': row['recall@100_proxy'],
                'mrr@20_proxy': row['mrr@20_proxy'],
                'postings_touched_mean': row['postings_touched']['mean'],
                'candidate_docs_opened_proxy_mean': row['candidate_docs_opened_proxy']['mean'],
                'high_df_contribution_mean': row['high_df_contribution']['mean'],
            }
            handle.write('\t'.join(str(values[column]) for column in tsv_columns) + '\n')
    if args.write_per_query:
        per_query_path = args.output_dir / 'q3_sae_channel_autopsy_per_query.jsonl'
        with per_query_path.open('w', encoding='utf-8') as handle:
            for row in per_query_rows:
                handle.write(json.dumps(row, sort_keys=True) + '\n')
    log(f'wrote {json_path}')
    log(f'wrote {tsv_path}')
    print(json.dumps({'output_json': str(json_path), 'output_tsv': str(tsv_path)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
