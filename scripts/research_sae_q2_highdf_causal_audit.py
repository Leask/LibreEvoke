#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    average_metrics,
    build_sparse_index,
    clip_sparse_vectors,
    evaluate_rankings,
    load_embeddings,
    load_or_build_bm25,
    load_queries,
    load_retriever,
    minmax_score_fusion,
    read_jsonl,
    resolve_torch_device,
    search_sparse_index,
    sparse_df_counter,
    stable_doc_score_topk,
)
from research_sae_m311_full_corpus_latent_bm25_eval import (
    LatentBM25Index,
    build_latent_bm25_index,
    search_latent_bm25,
    transform_value,
)
from research_sae_m313_rlt_geometry_audit import gini, top_fraction_share


B10_MODES = (
    'query_mask',
    'doc_mask',
    'both_mask',
    'latent_only_mask',
    'sparse_only_mask',
    'final_all_mask',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Q2 Stage-B high-DF no-update causal audit.',
    )
    parser.add_argument('--corpus-root', type=Path, action='append', required=True)
    parser.add_argument(
        '--checkpoint-spec',
        action='append',
        required=True,
        help='label,path,bm25_weight. bm25_weight defaults to --default-bm25-weight.',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, default=None)
    parser.add_argument('--bm25-cache-root', type=Path, default=None)
    parser.add_argument('--default-bm25-weight', type=float, default=0.75)
    parser.add_argument(
        '--atom-set',
        action='append',
        default=[],
        help='Named atom set, for example H2:3271,13090.',
    )
    parser.add_argument(
        '--dynamic-threshold',
        type=float,
        action='append',
        default=[],
        help='Add dynamic atom set where full doc DF ratio exceeds threshold.',
    )
    parser.add_argument(
        '--single-atom',
        type=int,
        action='append',
        default=[],
        help='Add one-at-a-time B12 atom ablation.',
    )
    parser.add_argument(
        '--run-b11-label',
        action='append',
        default=[],
        help='Checkpoint labels for B11 candidate-gen/rerank audit.',
    )
    parser.add_argument('--b11-atom-set', default='H4')
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--metric-top-k', type=int, default=100)
    parser.add_argument('--rerank-candidate-k', type=int, default=1000)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=64)
    parser.add_argument('--encode-doc-feature-k', type=int, default=96)
    parser.add_argument('--encode-query-feature-k', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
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
    parser.add_argument('--m310-latent-weight', type=float, default=1.0)
    parser.add_argument('--m310-sparse-weight', type=float, default=1.0)
    parser.add_argument(
        '--bm25-latent-fusion-mode',
        choices=['additive', 'residual', 'excess'],
        default='additive',
    )
    parser.add_argument('--skip-sparse', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[q2_highdf_audit] {message}', flush=True)


def parse_checkpoint_specs(
    values: Sequence[str],
    *,
    default_bm25_weight: float,
) -> list[tuple[str, Path, float]]:
    specs = []
    for value in values:
        parts = value.split(',')
        if len(parts) not in (2, 3):
            raise ValueError(f'bad checkpoint spec: {value}')
        label = parts[0].strip()
        path = Path(parts[1].strip())
        weight = float(parts[2]) if len(parts) == 3 else float(default_bm25_weight)
        if not label:
            raise ValueError(f'checkpoint spec has empty label: {value}')
        specs.append((label, path, weight))
    return specs


def parse_atom_sets(values: Sequence[str]) -> dict[str, set[int]]:
    output: dict[str, set[int]] = {}
    for value in values:
        name, sep, raw_atoms = value.partition(':')
        if not sep or not name:
            raise ValueError(f'bad atom set: {value}')
        atoms = {
            int(item)
            for item in raw_atoms.replace(';', ',').split(',')
            if item.strip()
        }
        output[name] = atoms
    return output


def sparse_vector_filter(
    vector: Any,
    *,
    blocked: set[int],
    active_k: int = 0,
) -> Any:
    from diffsae.index import SparseVector

    indices = vector.indices.cpu()
    values = vector.values.cpu()
    if blocked:
        keep = torch.tensor(
            [int(index) not in blocked for index in indices.tolist()],
            dtype=torch.bool,
        )
        indices = indices[keep]
        values = values[keep]
    if active_k > 0 and indices.numel() > active_k:
        order = values.abs().argsort(descending=True)[:active_k]
        indices = indices[order]
        values = values[order]
    return SparseVector(indices=indices, values=values)


def mask_sparse_vectors(
    vectors: Sequence[Any],
    *,
    blocked: set[int],
    active_k: int = 0,
) -> list[Any]:
    return [
        sparse_vector_filter(vector, blocked=blocked, active_k=active_k)
        for vector in vectors
    ]


def load_dataset(corpus_root: Path) -> dict[str, Any]:
    qrels = json.loads((corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(corpus_root / 'queries.jsonl')
    doc_ids, doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, query_texts, query_embeddings, relevant = load_queries(
        query_rows,
        qrels,
    )
    embedded_docs = set(doc_ids)
    usable = [
        index for index, rel in enumerate(relevant)
        if rel & embedded_docs
    ]
    return {
        'doc_ids': doc_ids,
        'doc_texts': doc_texts,
        'doc_embeddings': doc_embeddings,
        'query_ids': [query_ids[index] for index in usable],
        'query_texts': [query_texts[index] for index in usable],
        'query_embeddings': query_embeddings[usable],
        'relevant': [relevant[index] & embedded_docs for index in usable],
    }


def doc_df_stats(doc_df: Counter[int], *, doc_count: int) -> dict[str, Any]:
    values = list(doc_df.values())
    all_values = values if values else [0]
    total_postings = sum(values)
    return {
        'atoms': len(doc_df),
        'doc_count': int(doc_count),
        'max_df': max(values) if values else 0,
        'max_df_ratio': (max(values) / max(1, doc_count)) if values else 0.0,
        'postings': int(total_postings),
        'top1pct_live_postings_share': top_fraction_share(all_values, 0.01),
        'doc_df_gini_live': gini(all_values),
    }


def head_posting_share(doc_df: Counter[int], atoms: set[int]) -> float:
    total = sum(doc_df.values())
    if total <= 0:
        return 0.0
    return float(sum(doc_df.get(atom, 0) for atom in atoms) / total)


def mean_stats(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return average_metrics(rows)


def truncate_rankings(
    rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    return [list(row[:top_k]) for row in rankings]


def fuse_latent_sparse(
    latent_rankings: Sequence[Sequence[tuple[str, float]]],
    sparse_rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    latent_weight: float,
    sparse_weight: float,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    return [
        minmax_score_fusion(
            latent,
            sparse,
            weight_a=latent_weight,
            weight_b=sparse_weight,
            top_k=top_k,
        )
        for latent, sparse in zip(latent_rankings, sparse_rankings)
    ]


def bm25_semantic_fusion(
    semantic_rankings: Sequence[Sequence[tuple[str, float]]],
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    bm25_weight: float,
    mode: str,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    from research_sae_m110_full_corpus_index_eval import minmax_bm25_sae_fusion

    return [
        minmax_bm25_sae_fusion(
            semantic,
            bm25,
            weight_sae=1.0,
            weight_bm25=bm25_weight,
            mode=mode,
            top_k=top_k,
        )
        for semantic, bm25 in zip(semantic_rankings, bm25_rankings)
    ]


def sparse_dot_score(query_vector: Any, doc_vector: Any) -> float:
    q = {
        int(index): float(value)
        for index, value in zip(query_vector.indices.tolist(), query_vector.values.tolist())
    }
    d = {
        int(index): float(value)
        for index, value in zip(doc_vector.indices.tolist(), doc_vector.values.tolist())
    }
    if not q or not d:
        return 0.0
    dot = sum(value * d.get(atom, 0.0) for atom, value in q.items())
    q_norm = math.sqrt(sum(value * value for value in q.values()))
    d_norm = math.sqrt(sum(value * value for value in d.values()))
    if q_norm <= 0.0 or d_norm <= 0.0:
        return 0.0
    return float(20.0 * dot / (q_norm * d_norm))


def latent_score_for_doc(
    index: LatentBM25Index,
    query_vector: Any,
    doc_vector: Any,
    *,
    doc_index: int,
    query_transform: str,
    tf_transform: str,
) -> float:
    doc_terms = {
        int(atom): transform_value(float(value), transform=tf_transform)
        for atom, value in zip(doc_vector.indices.tolist(), doc_vector.values.tolist())
    }
    query_terms = {
        int(atom): transform_value(float(value), transform=query_transform)
        for atom, value in zip(query_vector.indices.tolist(), query_vector.values.tolist())
    }
    norm = index.k1 * (
        1.0 - index.b
        + index.b * index.doc_len[doc_index] / max(1.0e-9, index.avgdl)
    )
    score = 0.0
    for atom, query_weight in query_terms.items():
        if query_weight <= 0.0:
            continue
        tf = doc_terms.get(atom, 0.0)
        if tf <= 0.0:
            continue
        saturated = (tf * (index.k1 + 1.0)) / max(1.0e-9, tf + norm)
        score += query_weight * index.idf(atom) * saturated
    return float(score)


def candidate_restricted_fusion(
    semantic_scores: dict[str, float],
    bm25_ranking: Sequence[tuple[str, float]],
    *,
    bm25_weight: float,
    top_k: int,
) -> list[tuple[str, float]]:
    candidates = set(semantic_scores)
    bm25_map = {doc_id: float(score) for doc_id, score in bm25_ranking if doc_id in candidates}

    def normalized(scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}
        values = list(scores.values())
        lo = min(values)
        hi = max(values)
        if abs(hi - lo) < 1.0e-8:
            return {key: 1.0 for key in scores}
        return {key: (value - lo) / (hi - lo) for key, value in scores.items()}

    semantic = normalized(semantic_scores)
    bm25 = normalized({doc_id: bm25_map.get(doc_id, 0.0) for doc_id in candidates})
    fused = {
        doc_id: semantic.get(doc_id, 0.0) + float(bm25_weight) * bm25.get(doc_id, 0.0)
        for doc_id in candidates
    }
    return stable_doc_score_topk(fused, top_k=top_k)


def exact_rerank(
    *,
    candidate_rankings: Sequence[Sequence[tuple[str, float]]],
    rerank_latent_index: LatentBM25Index,
    rerank_doc_vectors: Sequence[Any],
    rerank_query_vectors: Sequence[Any],
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    doc_id_to_index: dict[str, int],
    sparse_doc_vectors: Sequence[Any],
    sparse_query_vectors: Sequence[Any],
    query_transform: str,
    tf_transform: str,
    latent_weight: float,
    sparse_weight: float,
    bm25_weight: float,
    top_k: int,
    candidate_k: int,
) -> list[list[tuple[str, float]]]:
    rankings: list[list[tuple[str, float]]] = []
    for q_index, ranking in enumerate(candidate_rankings):
        candidate_ids = [doc_id for doc_id, _score in ranking[:candidate_k]]
        semantic_scores: dict[str, float] = {}
        latent_scores: dict[str, float] = {}
        sparse_scores: dict[str, float] = {}
        for doc_id in candidate_ids:
            doc_index = doc_id_to_index.get(doc_id)
            if doc_index is None:
                continue
            latent_scores[doc_id] = latent_score_for_doc(
                rerank_latent_index,
                rerank_query_vectors[q_index],
                rerank_doc_vectors[doc_index],
                doc_index=doc_index,
                query_transform=query_transform,
                tf_transform=tf_transform,
            )
            sparse_scores[doc_id] = sparse_dot_score(
                sparse_query_vectors[q_index],
                sparse_doc_vectors[doc_index],
            )
        latent_norm = {
            doc_id: score
            for doc_id, score in minmax_dict(latent_scores).items()
        }
        sparse_norm = {
            doc_id: score
            for doc_id, score in minmax_dict(sparse_scores).items()
        }
        for doc_id in candidate_ids:
            semantic_scores[doc_id] = (
                float(latent_weight) * latent_norm.get(doc_id, 0.0)
                + float(sparse_weight) * sparse_norm.get(doc_id, 0.0)
            )
        rankings.append(
            candidate_restricted_fusion(
                semantic_scores,
                bm25_rankings[q_index],
                bm25_weight=bm25_weight,
                top_k=top_k,
            ),
        )
    return rankings


def minmax_dict(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    raw = list(values.values())
    lo = min(raw)
    hi = max(raw)
    if abs(hi - lo) < 1.0e-8:
        return {key: 1.0 for key in values}
    return {key: (value - lo) / (hi - lo) for key, value in values.items()}


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(jsonable(item) for item in value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return value


def chunk_path_for(
    *,
    output_json: Path,
    checkpoint_label: str,
    corpus_root: Path,
) -> Path:
    safe_label = ''.join(
        char if char.isalnum() or char in {'-', '_'} else '_'
        for char in checkpoint_label
    )
    safe_dataset = ''.join(
        char if char.isalnum() or char in {'-', '_'} else '_'
        for char in corpus_root.name
    )
    return output_json.parent / '_partial_rows' / f'{safe_label}__{safe_dataset}.json'


def evaluate_mode(
    *,
    label: str,
    dataset_name: str,
    mode: str,
    atom_set_name: str,
    atoms: set[int],
    doc_ids: Sequence[str],
    relevant: Sequence[set[str]],
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    bm25_weight: float,
    full_doc_vectors: Sequence[Any],
    full_query_vectors: Sequence[Any],
    sparse_full_doc_vectors: Sequence[Any],
    sparse_full_query_vectors: Sequence[Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    from diffsae import SparseDotConfig

    mask_latent_query = mode in {'query_mask', 'both_mask', 'latent_only_mask', 'final_all_mask'}
    mask_latent_doc = mode in {'doc_mask', 'both_mask', 'latent_only_mask', 'final_all_mask'}
    mask_sparse_query = mode in {'query_mask', 'both_mask', 'sparse_only_mask', 'final_all_mask'}
    mask_sparse_doc = mode in {'doc_mask', 'both_mask', 'sparse_only_mask', 'final_all_mask'}

    doc_vectors = (
        mask_sparse_vectors(full_doc_vectors, blocked=atoms, active_k=args.doc_active_k)
        if mask_latent_doc else list(full_doc_vectors)
    )
    query_vectors = (
        mask_sparse_vectors(full_query_vectors, blocked=atoms, active_k=args.query_active_k)
        if mask_latent_query else list(full_query_vectors)
    )
    latent_index = build_latent_bm25_index(
        doc_vectors,
        doc_ids=doc_ids,
        tf_transform=args.latent_bm25_tf_transform,
        length_mode=args.latent_bm25_length_mode,
        k1=args.latent_bm25_k1,
        b=args.latent_bm25_b,
        idf_gamma=args.latent_bm25_idf_gamma,
    )
    latent_rankings, latent_stats = search_latent_bm25(
        latent_index,
        query_vectors,
        top_k=args.top_k,
        query_transform=args.latent_bm25_query_transform,
    )

    sparse_rankings: list[list[tuple[str, float]]] = [[] for _ in query_vectors]
    sparse_stats: list[dict[str, float]] = []
    if not args.skip_sparse:
        sparse_doc_vectors = (
            mask_sparse_vectors(sparse_full_doc_vectors, blocked=atoms, active_k=args.doc_active_k)
            if mask_sparse_doc else list(sparse_full_doc_vectors)
        )
        sparse_query_vectors = (
            mask_sparse_vectors(sparse_full_query_vectors, blocked=atoms, active_k=args.query_active_k)
            if mask_sparse_query else list(sparse_full_query_vectors)
        )
        sparse_index, backend = build_sparse_index(
            backend='auto',
            vectors=sparse_doc_vectors,
            scoring=SparseDotConfig(normalize=True, score_scale=20.0),
            doc_ids=doc_ids,
        )
        sparse_rankings, sparse_stats = search_sparse_index(
            sparse_index=sparse_index,
            backend_name=backend,
            query_vectors=sparse_query_vectors,
            top_k=args.top_k,
            batch_size=args.sparse_search_batch_size,
        )

    semantic_rankings = (
        fuse_latent_sparse(
            latent_rankings,
            sparse_rankings,
            latent_weight=args.m310_latent_weight,
            sparse_weight=args.m310_sparse_weight,
            top_k=args.top_k,
        )
        if not args.skip_sparse else latent_rankings
    )
    fused_latent = bm25_semantic_fusion(
        latent_rankings,
        bm25_rankings,
        bm25_weight=bm25_weight,
        mode=args.bm25_latent_fusion_mode,
        top_k=args.top_k,
    )
    fused_m310 = bm25_semantic_fusion(
        semantic_rankings,
        bm25_rankings,
        bm25_weight=bm25_weight,
        mode=args.bm25_latent_fusion_mode,
        top_k=args.top_k,
    )
    metrics = {
        'latent_bm25': evaluate_rankings(
            truncate_rankings(latent_rankings, top_k=args.metric_top_k),
            relevant,
        ),
        'bm25_latent_bm25_score_fusion': evaluate_rankings(
            truncate_rankings(fused_latent, top_k=args.metric_top_k),
            relevant,
        ),
        'm310_semantic': evaluate_rankings(
            truncate_rankings(semantic_rankings, top_k=args.metric_top_k),
            relevant,
        ),
        'bm25_m310_semantic_score_fusion': evaluate_rankings(
            truncate_rankings(fused_m310, top_k=args.metric_top_k),
            relevant,
        ),
    }
    if not args.skip_sparse:
        metrics['sparse_dot'] = evaluate_rankings(
            truncate_rankings(sparse_rankings, top_k=args.metric_top_k),
            relevant,
        )

    doc_df = sparse_df_counter(doc_vectors)
    return {
        'checkpoint_label': label,
        'dataset': dataset_name,
        'audit': 'B10/B12',
        'mode': mode,
        'atom_set': atom_set_name,
        'atoms': sorted(atoms),
        'atom_count': len(atoms),
        'bm25_weight': float(bm25_weight),
        'metrics': metrics,
        'cost': {
            'latent': mean_stats(latent_stats),
            'sparse': mean_stats(sparse_stats),
            'head_posting_share_full_doc_df': None,
            'masked_doc_df': doc_df_stats(doc_df, doc_count=len(doc_ids)),
        },
    }


def evaluate_b11(
    *,
    label: str,
    dataset_name: str,
    atom_set_name: str,
    atoms: set[int],
    doc_ids: Sequence[str],
    relevant: Sequence[set[str]],
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    bm25_weight: float,
    full_latent_index: LatentBM25Index,
    nonhead_latent_index: LatentBM25Index,
    full_latent_rankings: Sequence[Sequence[tuple[str, float]]],
    nonhead_latent_rankings: Sequence[Sequence[tuple[str, float]]],
    full_doc_vectors: Sequence[Any],
    full_query_vectors: Sequence[Any],
    nonhead_doc_vectors: Sequence[Any],
    nonhead_query_vectors: Sequence[Any],
    sparse_full_doc_vectors: Sequence[Any],
    sparse_full_query_vectors: Sequence[Any],
    sparse_nonhead_doc_vectors: Sequence[Any],
    sparse_nonhead_query_vectors: Sequence[Any],
    doc_id_to_index: dict[str, int],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    configs = [
        (
            'candidate_gen_full_rerank_full',
            full_latent_rankings,
            full_latent_index,
            full_doc_vectors,
            full_query_vectors,
            sparse_full_doc_vectors,
            sparse_full_query_vectors,
        ),
        (
            'candidate_gen_nonhead_rerank_full',
            nonhead_latent_rankings,
            full_latent_index,
            full_doc_vectors,
            full_query_vectors,
            sparse_full_doc_vectors,
            sparse_full_query_vectors,
        ),
        (
            'candidate_gen_full_rerank_nonhead',
            full_latent_rankings,
            nonhead_latent_index,
            nonhead_doc_vectors,
            nonhead_query_vectors,
            sparse_nonhead_doc_vectors,
            sparse_nonhead_query_vectors,
        ),
        (
            'candidate_gen_nonhead_rerank_nonhead',
            nonhead_latent_rankings,
            nonhead_latent_index,
            nonhead_doc_vectors,
            nonhead_query_vectors,
            sparse_nonhead_doc_vectors,
            sparse_nonhead_query_vectors,
        ),
    ]
    rows = []
    for mode, candidate_rankings, rerank_index, rerank_docs, rerank_queries, sparse_docs, sparse_queries in configs:
        rankings = exact_rerank(
            candidate_rankings=candidate_rankings,
            rerank_latent_index=rerank_index,
            rerank_doc_vectors=rerank_docs,
            rerank_query_vectors=rerank_queries,
            bm25_rankings=bm25_rankings,
            doc_id_to_index=doc_id_to_index,
            sparse_doc_vectors=sparse_docs,
            sparse_query_vectors=sparse_queries,
            query_transform=args.latent_bm25_query_transform,
            tf_transform=args.latent_bm25_tf_transform,
            latent_weight=args.m310_latent_weight,
            sparse_weight=args.m310_sparse_weight,
            bm25_weight=bm25_weight,
            top_k=args.top_k,
            candidate_k=args.rerank_candidate_k,
        )
        rows.append({
            'checkpoint_label': label,
            'dataset': dataset_name,
            'audit': 'B11',
            'mode': mode,
            'atom_set': atom_set_name,
            'atoms': sorted(atoms),
            'atom_count': len(atoms),
            'bm25_weight': float(bm25_weight),
            'metrics': {
                'candidate_restricted_bm25_m310_rerank': evaluate_rankings(
                    truncate_rankings(rankings, top_k=args.metric_top_k),
                    relevant,
                ),
            },
            'cost': {
                'candidate_k': int(args.rerank_candidate_k),
                'candidate_source': (
                    'full' if 'gen_full' in mode else 'nonhead'
                ),
                'rerank_source': (
                    'full' if 'rerank_full' in mode else 'nonhead'
                ),
            },
        })
    return rows


def add_deltas(rows: list[dict[str, Any]]) -> None:
    baselines: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        if row.get('audit') == 'B10/B12' and row.get('mode') == 'none':
            baselines[(row['checkpoint_label'], row['dataset'], 'B10/B12')] = row
        if row.get('audit') == 'B11' and row.get('mode') == 'candidate_gen_full_rerank_full':
            baselines[(row['checkpoint_label'], row['dataset'], 'B11')] = row

    for row in rows:
        baseline = baselines.get((row['checkpoint_label'], row['dataset'], row['audit']))
        if baseline is None:
            continue
        deltas: dict[str, dict[str, dict[str, float]]] = {}
        for scorer, metrics in (row.get('metrics') or {}).items():
            base_metrics = (baseline.get('metrics') or {}).get(scorer) or {}
            scorer_delta: dict[str, float] = {}
            for metric, value in metrics.items():
                if isinstance(value, (int, float)) and metric in base_metrics:
                    scorer_delta[metric] = float(value) - float(base_metrics[metric])
            if scorer_delta:
                deltas[scorer] = scorer_delta
        row['delta_vs_baseline'] = deltas


def macro_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row['checkpoint_label'],
                row['audit'],
                row['atom_set'],
                row['mode'],
                str(row.get('bm25_weight')),
            )
        ].append(row)
    output = []
    for (label, audit, atom_set, mode, bm25_weight), group in sorted(grouped.items()):
        scorers = sorted({key for row in group for key in (row.get('metrics') or {})})
        macro_metrics: dict[str, Any] = {}
        macro_delta: dict[str, Any] = {}
        for scorer in scorers:
            metric_names = sorted({
                metric
                for row in group
                for metric in ((row.get('metrics') or {}).get(scorer) or {})
            })
            macro_metrics[scorer] = {}
            macro_delta[scorer] = {}
            for metric in metric_names:
                values = [
                    ((row.get('metrics') or {}).get(scorer) or {}).get(metric)
                    for row in group
                ]
                numeric = [float(value) for value in values if isinstance(value, (int, float))]
                if numeric:
                    macro_metrics[scorer][metric] = sum(numeric) / len(numeric)
                delta_values = [
                    ((row.get('delta_vs_baseline') or {}).get(scorer) or {}).get(metric)
                    for row in group
                ]
                numeric_delta = [
                    float(value) for value in delta_values if isinstance(value, (int, float))
                ]
                if numeric_delta:
                    macro_delta[scorer][metric] = sum(numeric_delta) / len(numeric_delta)
        output.append({
            'checkpoint_label': label,
            'audit': audit,
            'atom_set': atom_set,
            'mode': mode,
            'bm25_weight': float(bm25_weight),
            'dataset_count': len(group),
            'metrics': macro_metrics,
            'delta_vs_baseline': macro_delta,
        })
    return output


def render_markdown(payload: dict[str, Any]) -> str:
    metric = 'bm25_m310_semantic_score_fusion'
    b11_metric = 'candidate_restricted_bm25_m310_rerank'
    fields = ('mrr@20', 'ndcg@10', 'recall@100', 'map@100')

    def fmt(value: Any) -> str:
        if value is None:
            return ''
        if isinstance(value, float):
            return f'{value:.6f}'
        return str(value)

    lines = [
        '# Q2 Stage-B High-DF Causal Audit',
        '',
        '## Macro',
        '',
        '| checkpoint | audit | atom_set | mode | scorer | '
        + ' | '.join(fields)
        + ' | delta_mrr20 | delta_map100 |',
        '| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['macro']:
        scorer = b11_metric if row['audit'] == 'B11' else metric
        metrics = (row.get('metrics') or {}).get(scorer) or {}
        deltas = (row.get('delta_vs_baseline') or {}).get(scorer) or {}
        lines.append(
            '| '
            + ' | '.join(
                [
                    row['checkpoint_label'],
                    row['audit'],
                    row['atom_set'],
                    row['mode'],
                    scorer,
                    *[fmt(metrics.get(field)) for field in fields],
                    fmt(deltas.get('mrr@20')),
                    fmt(deltas.get('map@100')),
                ]
            )
            + ' |'
        )
    lines.append('')
    return '\n'.join(lines)


def run_checkpoint_dataset(
    *,
    checkpoint_label: str,
    checkpoint: Path,
    bm25_weight: float,
    corpus_root: Path,
    atom_sets: dict[str, set[int]],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, Any]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    dataset_name = corpus_root.name
    started = time.perf_counter()
    log(f'loading {dataset_name} for {checkpoint_label}')
    dataset = load_dataset(corpus_root)
    doc_ids = dataset['doc_ids']
    doc_texts = dataset['doc_texts']
    doc_embeddings = dataset['doc_embeddings']
    query_texts = dataset['query_texts']
    query_embeddings = dataset['query_embeddings']
    relevant = dataset['relevant']

    bm25_cache = None
    if args.bm25_cache_root is not None:
        bm25_cache = args.bm25_cache_root / dataset_name / 'bm25_index_cache.pkl'
    bm25 = load_or_build_bm25(
        cache_path=bm25_cache,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    bm25_rankings = []
    for index, text in enumerate(query_texts, start=1):
        if index % 100 == 0:
            log(f'bm25 {dataset_name} queries={index}/{len(query_texts)}')
        ranking, _stats = bm25.search(text, top_k=args.top_k)
        bm25_rankings.append(ranking)

    log(f'loading checkpoint {checkpoint}')
    retriever = load_retriever(
        checkpoint,
        device=device,
        query_feature_k_override=args.encode_query_feature_k,
        doc_feature_k_override=args.encode_doc_feature_k,
    )

    log('encoding latent vectors')
    latent_scoring = SparseDotConfig(normalize=False, score_scale=1.0)
    raw_doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=latent_scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    raw_query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=latent_scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    full_doc_vectors = clip_sparse_vectors(raw_doc_vectors, active_k=args.doc_active_k)
    full_query_vectors = clip_sparse_vectors(raw_query_vectors, active_k=args.query_active_k)

    log('encoding sparse-dot vectors')
    sparse_scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    sparse_raw_doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=sparse_scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    sparse_raw_query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=sparse_scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    sparse_full_doc_vectors = clip_sparse_vectors(
        sparse_raw_doc_vectors,
        active_k=args.doc_active_k,
    )
    sparse_full_query_vectors = clip_sparse_vectors(
        sparse_raw_query_vectors,
        active_k=args.query_active_k,
    )

    full_doc_df = sparse_df_counter(full_doc_vectors)
    local_atom_sets = dict(atom_sets)
    for threshold in args.dynamic_threshold:
        local_atom_sets[f'dynamic_df_gt_{threshold:g}'] = {
            atom for atom, count in full_doc_df.items()
            if count / max(1, len(doc_ids)) > float(threshold)
        }
    for atom in args.single_atom:
        local_atom_sets[f'atom_{atom}'] = {int(atom)}

    rows = []
    baseline = evaluate_mode(
        label=checkpoint_label,
        dataset_name=dataset_name,
        mode='none',
        atom_set_name='none',
        atoms=set(),
        doc_ids=doc_ids,
        relevant=relevant,
        bm25_rankings=bm25_rankings,
        bm25_weight=bm25_weight,
        full_doc_vectors=full_doc_vectors,
        full_query_vectors=full_query_vectors,
        sparse_full_doc_vectors=sparse_full_doc_vectors,
        sparse_full_query_vectors=sparse_full_query_vectors,
        args=args,
    )
    baseline['cost']['full_doc_df'] = doc_df_stats(full_doc_df, doc_count=len(doc_ids))
    rows.append(baseline)

    for atom_set_name, atoms in local_atom_sets.items():
        for mode in B10_MODES:
            row = evaluate_mode(
                label=checkpoint_label,
                dataset_name=dataset_name,
                mode=mode,
                atom_set_name=atom_set_name,
                atoms=atoms,
                doc_ids=doc_ids,
                relevant=relevant,
                bm25_rankings=bm25_rankings,
                bm25_weight=bm25_weight,
                full_doc_vectors=full_doc_vectors,
                full_query_vectors=full_query_vectors,
                sparse_full_doc_vectors=sparse_full_doc_vectors,
                sparse_full_query_vectors=sparse_full_query_vectors,
                args=args,
            )
            row['cost']['head_posting_share_full_doc_df'] = head_posting_share(full_doc_df, atoms)
            rows.append(row)

    if checkpoint_label in set(args.run_b11_label):
        b11_atoms = local_atom_sets.get(args.b11_atom_set)
        if b11_atoms is None:
            raise ValueError(f'unknown --b11-atom-set: {args.b11_atom_set}')
        full_latent_index = build_latent_bm25_index(
            full_doc_vectors,
            doc_ids=doc_ids,
            tf_transform=args.latent_bm25_tf_transform,
            length_mode=args.latent_bm25_length_mode,
            k1=args.latent_bm25_k1,
            b=args.latent_bm25_b,
            idf_gamma=args.latent_bm25_idf_gamma,
        )
        full_latent_rankings, _full_stats = search_latent_bm25(
            full_latent_index,
            full_query_vectors,
            top_k=args.top_k,
            query_transform=args.latent_bm25_query_transform,
        )
        nonhead_doc_vectors = mask_sparse_vectors(
            full_doc_vectors,
            blocked=b11_atoms,
            active_k=args.doc_active_k,
        )
        nonhead_query_vectors = mask_sparse_vectors(
            full_query_vectors,
            blocked=b11_atoms,
            active_k=args.query_active_k,
        )
        nonhead_latent_index = build_latent_bm25_index(
            nonhead_doc_vectors,
            doc_ids=doc_ids,
            tf_transform=args.latent_bm25_tf_transform,
            length_mode=args.latent_bm25_length_mode,
            k1=args.latent_bm25_k1,
            b=args.latent_bm25_b,
            idf_gamma=args.latent_bm25_idf_gamma,
        )
        nonhead_latent_rankings, _nonhead_stats = search_latent_bm25(
            nonhead_latent_index,
            nonhead_query_vectors,
            top_k=args.top_k,
            query_transform=args.latent_bm25_query_transform,
        )
        sparse_nonhead_doc_vectors = mask_sparse_vectors(
            sparse_full_doc_vectors,
            blocked=b11_atoms,
            active_k=args.doc_active_k,
        )
        sparse_nonhead_query_vectors = mask_sparse_vectors(
            sparse_full_query_vectors,
            blocked=b11_atoms,
            active_k=args.query_active_k,
        )
        rows.extend(
            evaluate_b11(
                label=checkpoint_label,
                dataset_name=dataset_name,
                atom_set_name=args.b11_atom_set,
                atoms=b11_atoms,
                doc_ids=doc_ids,
                relevant=relevant,
                bm25_rankings=bm25_rankings,
                bm25_weight=bm25_weight,
                full_latent_index=full_latent_index,
                nonhead_latent_index=nonhead_latent_index,
                full_latent_rankings=full_latent_rankings,
                nonhead_latent_rankings=nonhead_latent_rankings,
                full_doc_vectors=full_doc_vectors,
                full_query_vectors=full_query_vectors,
                nonhead_doc_vectors=nonhead_doc_vectors,
                nonhead_query_vectors=nonhead_query_vectors,
                sparse_full_doc_vectors=sparse_full_doc_vectors,
                sparse_full_query_vectors=sparse_full_query_vectors,
                sparse_nonhead_doc_vectors=sparse_nonhead_doc_vectors,
                sparse_nonhead_query_vectors=sparse_nonhead_query_vectors,
                doc_id_to_index={doc_id: index for index, doc_id in enumerate(doc_ids)},
                args=args,
            )
        )
    log(f'done {checkpoint_label}/{dataset_name} in {time.perf_counter() - started:.1f}s')
    return rows


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = resolve_torch_device(args.device)
    checkpoint_specs = parse_checkpoint_specs(
        args.checkpoint_spec,
        default_bm25_weight=args.default_bm25_weight,
    )
    atom_sets = parse_atom_sets(args.atom_set)

    rows: list[dict[str, Any]] = []
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    for checkpoint_label, checkpoint, bm25_weight in checkpoint_specs:
        if not checkpoint.exists():
            raise FileNotFoundError(f'missing checkpoint: {checkpoint}')
        for corpus_root in args.corpus_root:
            chunk_path = chunk_path_for(
                output_json=args.output_json,
                checkpoint_label=checkpoint_label,
                corpus_root=corpus_root,
            )
            if chunk_path.exists():
                log(f'loading existing partial rows {chunk_path}')
                chunk_payload = json.loads(chunk_path.read_text(encoding='utf-8'))
                rows.extend(chunk_payload['rows'])
                continue
            chunk_rows = run_checkpoint_dataset(
                    checkpoint_label=checkpoint_label,
                    checkpoint=checkpoint,
                    bm25_weight=bm25_weight,
                    corpus_root=corpus_root,
                    atom_sets=atom_sets,
                    args=args,
                    device=device,
                )
            chunk_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(
                chunk_path,
                {
                    'checkpoint_label': checkpoint_label,
                    'checkpoint': str(checkpoint),
                    'dataset': corpus_root.name,
                    'corpus_root': str(corpus_root),
                    'rows': jsonable(chunk_rows),
                },
            )
            rows.extend(chunk_rows)

    add_deltas(rows)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': jsonable(vars(args)),
        'notes': [
            'No-update high-DF causal audit.',
            'B10/B12 rows compare mask modes against mode=none per checkpoint/dataset.',
            'B11 reranks only candidate docs generated by full or nonhead latent BM25.',
            'B11 BM25 contribution is restricted to candidate docs and uses cached top-k BM25 scores.',
        ],
        'rows': jsonable(rows),
        'macro': jsonable(macro_rows(rows)),
    }
    write_json(args.output_json, payload)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps({
        'output_json': str(args.output_json),
        'output_md': str(args.output_md) if args.output_md else None,
        'rows': len(rows),
        'macro_rows': len(payload['macro']),
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
