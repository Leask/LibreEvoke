#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    build_sparse_index,
    clip_sparse_vectors,
    evaluate_rankings,
    load_embeddings,
    load_queries,
    load_retriever,
    minmax_bm25_sae_fusion,
    read_jsonl,
    search_sparse_index,
    sparse_df_counter,
)
from research_sae_m160_latent_bm25_audit import (
    DEFAULT_BASELINE_EVAL,
    DEFAULT_BASELINE_RANKINGS,
    DEFAULT_CHECKPOINT,
    DEFAULT_CORPUS_ROOT,
    activation_values,
    average_stats,
    feature_count_from_checkpoint,
    feature_count_from_vectors,
    filtered_indices_values,
    high_df_allowed,
    idf_tensor,
    load_bm25_rankings,
    load_json,
)


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-m160a-latent-bm25-component-ablation-v1',
)
METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M160 latent-BM25 component controls and posthoc TopK.',
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--baseline-eval-json', type=Path, default=DEFAULT_BASELINE_EVAL)
    parser.add_argument('--baseline-rankings', type=Path, default=DEFAULT_BASELINE_RANKINGS)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--score-scale', type=float, default=20.0)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument(
        '--bm25-length-mode',
        choices=['l0', 'sum'],
        default='sum',
    )
    parser.add_argument('--head-prune-fracs', nargs='+', type=float, default=[0.001, 0.01])
    parser.add_argument('--random-seed', type=int, default=1601)
    parser.add_argument('--score-fusion-latent-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=0.45)
    parser.add_argument(
        '--fusion-mode',
        choices=['additive', 'residual', 'excess'],
        default='additive',
    )
    parser.add_argument('--include-idf-topk', action='store_true')
    parser.add_argument('--idf-topk-alphas', nargs='+', type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument('--idf-topk-head-quotas', nargs='+', type=int, default=[0, 8, 12])
    parser.add_argument('--idf-topk-head-df-ratio', type=float, default=0.10)
    parser.add_argument('--write-rankings', action='store_true')
    parser.add_argument('--write-taxonomy', action='store_true')
    parser.add_argument('--taxonomy-policy', default='S7_full_bm25_head_prune_0p01')
    parser.add_argument('--taxonomy-top-cases', type=int, default=20)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m160_component_ablation] {message}', flush=True)


def label_float(value: float) -> str:
    return f'{value:g}'.replace('.', 'p').replace('-', 'm')


def metric_row(metrics: dict[str, float]) -> dict[str, float]:
    return {name: float(metrics.get(name, 0.0)) for name in METRICS}


def metric_deltas(
    metrics: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(metrics.get(metric, 0.0)) - float(baseline.get(metric, 0.0))
        for metric in METRICS
    }


def gini(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    total = sum(sorted_values)
    if total <= 0.0:
        return 0.0
    weighted = sum((index + 1) * value for index, value in enumerate(sorted_values))
    n = len(sorted_values)
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def zipf_summary(df: Counter[int]) -> dict[str, float]:
    counts = [count for _atom, count in df.most_common() if count > 0]
    if len(counts) < 3:
        return {'zipf_slope': 0.0, 'zipf_r2': 0.0}
    xs = [math.log(rank) for rank in range(1, len(counts) + 1)]
    ys = [math.log(float(count)) for count in counts]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    var_x = sum((value - mean_x) ** 2 for value in xs)
    var_y = sum((value - mean_y) ** 2 for value in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return {'zipf_slope': 0.0, 'zipf_r2': 0.0}
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = cov / var_x
    intercept = mean_y - slope * mean_x
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - residual / var_y
    return {'zipf_slope': slope, 'zipf_r2': r2}


def df_readiness(df: Counter[int], *, doc_count: int) -> dict[str, Any]:
    counts = list(df.values())
    total = sum(counts)

    def share(frac: float) -> float:
        if not counts or total <= 0:
            return 0.0
        keep = max(1, int(math.ceil(len(counts) * frac)))
        return sum(sorted(counts, reverse=True)[:keep]) / total

    payload = {
        'doc_count': doc_count,
        'live_atoms': len(df),
        'dead_atom_ratio': None,
        'total_postings': total,
        'df_gini': gini(counts),
        'top_0p1pct_postings_share': share(0.001),
        'top_1pct_postings_share': share(0.01),
        'max_df': max(counts) if counts else 0,
        'max_df_ratio': (max(counts) / doc_count) if counts else 0.0,
    }
    payload.update(zipf_summary(df))
    return payload


def dense_idf(
    *,
    df: Counter[int],
    doc_count: int,
    feature_count: int,
) -> torch.Tensor:
    return idf_tensor(df=df, doc_count=doc_count, feature_count=feature_count)


def shuffled_idf_tensor(
    idf: torch.Tensor,
    *,
    live_atoms: Sequence[int],
    seed: int,
) -> torch.Tensor:
    values = idf.clone()
    rng = random.Random(seed)
    atoms = [atom for atom in live_atoms if 0 <= atom < int(idf.numel())]
    shuffled = atoms[:]
    rng.shuffle(shuffled)
    for src, dst in zip(atoms, shuffled):
        values[src] = idf[dst]
    return values


def filtered_vector(
    vector: Any,
    *,
    allowed: set[int] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return filtered_indices_values(vector, allowed=allowed)


def vector_length(
    values: torch.Tensor,
    *,
    activation_transform: str,
    mode: str,
    binary: bool = False,
) -> float:
    if mode == 'l0' or binary:
        return float(values.numel())
    if mode == 'sum':
        return float(activation_values(values, activation_transform).sum().item())
    raise ValueError(f'unsupported length mode: {mode}')


def doc_lengths(
    vectors: Sequence[Any],
    *,
    allowed: set[int] | None,
    activation_transform: str,
    mode: str,
    binary: bool = False,
) -> list[float]:
    lengths: list[float] = []
    for vector in vectors:
        _indices, values = filtered_vector(vector, allowed=allowed)
        lengths.append(
            vector_length(
                values,
                activation_transform=activation_transform,
                mode=mode,
                binary=binary,
            ),
        )
    return lengths


def transform_doc_vectors(
    vectors: Sequence[Any],
    *,
    idf: torch.Tensor | None,
    mode: str,
    allowed: set[int] | None,
    activation_transform: str,
    bm25_k1: float,
    bm25_b: float,
    length_mode: str,
    shuffled_lengths: bool,
    seed: int,
) -> list[Any]:
    from diffsae.index import SparseVector

    needs_lengths = mode in {
        'saturation_only',
        'idf_saturation',
        'length_norm_only',
        'idf_length_norm',
        'full_bm25',
        'binary_bm25',
    }
    lengths: list[float] | None = None
    avgdl = 1.0
    binary = mode == 'binary_bm25'
    if needs_lengths:
        lengths = doc_lengths(
            vectors,
            allowed=allowed,
            activation_transform=activation_transform,
            mode=length_mode,
            binary=binary,
        )
        if shuffled_lengths:
            rng = random.Random(seed)
            lengths = lengths[:]
            rng.shuffle(lengths)
        avgdl = sum(lengths) / max(1, len(lengths))

    out: list[Any] = []
    for offset, vector in enumerate(vectors):
        indices, values = filtered_vector(vector, allowed=allowed)
        if indices.numel() == 0:
            out.append(SparseVector(indices=indices, values=values))
            continue

        tf = torch.ones_like(values) if binary else activation_values(values, activation_transform)
        if mode == 'sparse_dot':
            new_values = values
        elif mode == 'idf_only':
            if idf is None:
                raise ValueError('idf is required')
            new_values = values * idf[indices]
        elif mode == 'saturation_only':
            norm = bm25_k1
            new_values = (tf * (bm25_k1 + 1.0)) / (tf + norm).clamp_min(1.0e-8)
        elif mode == 'idf_saturation':
            if idf is None:
                raise ValueError('idf is required')
            norm = bm25_k1
            saturated = (tf * (bm25_k1 + 1.0)) / (tf + norm).clamp_min(1.0e-8)
            new_values = saturated * idf[indices]
        elif mode == 'length_norm_only':
            if lengths is None:
                raise ValueError('lengths are required')
            length_norm = 1.0 - bm25_b + bm25_b * lengths[offset] / max(avgdl, 1.0e-8)
            new_values = tf / max(length_norm, 1.0e-8)
        elif mode == 'idf_length_norm':
            if idf is None or lengths is None:
                raise ValueError('idf and lengths are required')
            length_norm = 1.0 - bm25_b + bm25_b * lengths[offset] / max(avgdl, 1.0e-8)
            new_values = idf[indices] * tf / max(length_norm, 1.0e-8)
        elif mode in {'full_bm25', 'binary_bm25'}:
            if idf is None or lengths is None:
                raise ValueError('idf and lengths are required')
            norm = bm25_k1 * (
                1.0 - bm25_b + bm25_b * lengths[offset] / max(avgdl, 1.0e-8)
            )
            saturated = (tf * (bm25_k1 + 1.0)) / (tf + norm).clamp_min(1.0e-8)
            new_values = saturated * idf[indices]
        else:
            raise ValueError(f'unsupported mode: {mode}')

        out.append(
            SparseVector(
                indices=indices.contiguous().cpu(),
                values=new_values.to(torch.float32).contiguous().cpu(),
            ),
        )
    return out


def filter_query_vectors(
    vectors: Sequence[Any],
    *,
    allowed: set[int] | None,
) -> list[Any]:
    if allowed is None:
        return list(vectors)
    return clip_sparse_vectors(vectors, active_k=0, allowed=allowed)


def idf_topk_vector(
    vector: Any,
    *,
    idf: torch.Tensor,
    alpha: float,
    active_k: int,
    allowed: set[int] | None,
    head_atoms: set[int],
    max_head_atoms: int,
) -> Any:
    from diffsae.index import SparseVector

    indices, values = filtered_vector(vector, allowed=allowed)
    if active_k <= 0 or indices.numel() <= active_k:
        limit = int(indices.numel())
    else:
        limit = active_k
    if limit <= 0 or indices.numel() == 0:
        return SparseVector(indices=indices.cpu(), values=values.cpu())

    scores = values.abs() * idf[indices].clamp_min(0.0).pow(alpha)
    order = scores.argsort(descending=True)
    if max_head_atoms <= 0:
        keep = order[:limit]
    else:
        keep_items: list[int] = []
        head_kept = 0
        for item in order.tolist():
            atom = int(indices[item])
            is_head = atom in head_atoms
            if is_head and head_kept >= max_head_atoms:
                continue
            keep_items.append(item)
            head_kept += int(is_head)
            if len(keep_items) >= limit:
                break
        keep = torch.tensor(keep_items, dtype=torch.long)
    return SparseVector(
        indices=indices[keep].contiguous().cpu(),
        values=values[keep].contiguous().cpu(),
    )


def idf_topk_vectors(
    vectors: Sequence[Any],
    *,
    idf: torch.Tensor,
    alpha: float,
    active_k: int,
    allowed: set[int] | None,
    head_atoms: set[int],
    max_head_atoms: int,
) -> list[Any]:
    return [
        idf_topk_vector(
            vector,
            idf=idf,
            alpha=alpha,
            active_k=active_k,
            allowed=allowed,
            head_atoms=head_atoms,
            max_head_atoms=max_head_atoms,
        )
        for vector in vectors
    ]


def run_variant(
    *,
    name: str,
    mode: str,
    doc_vectors: Sequence[Any],
    query_vectors: Sequence[Any],
    doc_ids: Sequence[str],
    relevant: Sequence[set[str]],
    args: argparse.Namespace,
    idf: torch.Tensor | None,
    doc_allowed: set[int] | None,
    query_allowed: set[int] | None,
    activation_transform: str = 'raw',
    shuffled_lengths: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    from diffsae import SparseDotConfig

    started = time.perf_counter()
    log(f'variant {name}: transform docs')
    transformed_docs = transform_doc_vectors(
        doc_vectors,
        idf=idf,
        mode=mode,
        allowed=doc_allowed,
        activation_transform=activation_transform,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        length_mode=args.bm25_length_mode,
        shuffled_lengths=shuffled_lengths,
        seed=seed,
    )
    transformed_queries = filter_query_vectors(query_vectors, allowed=query_allowed)
    scoring = SparseDotConfig(normalize=False, score_scale=args.score_scale)
    log(f'variant {name}: build index')
    sparse_index, backend_name = build_sparse_index(
        backend=args.sparse_index_backend,
        vectors=transformed_docs,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    log(f'variant {name}: search backend={backend_name}')
    rankings, stats = search_sparse_index(
        sparse_index=sparse_index,
        backend_name=backend_name,
        query_vectors=transformed_queries,
        top_k=args.top_k,
        batch_size=args.sparse_search_batch_size,
    )
    metrics = evaluate_rankings(rankings, relevant)
    elapsed = time.perf_counter() - started
    del sparse_index
    del transformed_docs
    gc.collect()
    return {
        'name': name,
        'mode': mode,
        'activation_transform': activation_transform,
        'doc_allowed_atoms': len(doc_allowed) if doc_allowed is not None else None,
        'query_allowed_atoms': len(query_allowed) if query_allowed is not None else None,
        'shuffled_lengths': shuffled_lengths,
        'backend': backend_name,
        'elapsed_seconds': elapsed,
        'metrics': metrics,
        'rankings': rankings,
        'stats': average_stats(stats),
    }


def rank_position(ranking: Sequence[tuple[str, float]], relevant: set[str]) -> tuple[int | None, str | None]:
    for index, (doc_id, _score) in enumerate(ranking, start=1):
        if doc_id in relevant:
            return index, doc_id
    return None, None


def vector_map(vector: Any, *, allowed: set[int] | None = None) -> dict[int, float]:
    indices, values = filtered_vector(vector, allowed=allowed)
    return {
        int(index): float(value)
        for index, value in zip(indices.tolist(), values.tolist())
    }


def doc_weight_map(
    vector: Any,
    *,
    idf: torch.Tensor,
    df: Counter[int],
    doc_count: int,
    allowed: set[int] | None,
    mode: str,
    args: argparse.Namespace,
) -> dict[int, float]:
    indices, values = filtered_vector(vector, allowed=allowed)
    if indices.numel() == 0:
        return {}
    length = vector_length(
        values,
        activation_transform='raw',
        mode=args.bm25_length_mode,
        binary=mode == 'binary_bm25',
    )
    avgdl = 1.0
    if mode in {'full_bm25', 'binary_bm25'}:
        # Taxonomy only needs local contribution explanations; using the
        # current document length as avgdl keeps atom ordering deterministic.
        avgdl = max(length, 1.0e-8)
    weights: dict[int, float] = {}
    tf = torch.ones_like(values) if mode == 'binary_bm25' else activation_values(values, 'raw')
    for offset, atom in enumerate(indices.tolist()):
        atom = int(atom)
        if mode == 'sparse_dot':
            weight = float(values[offset])
        else:
            norm = args.bm25_k1 * (
                1.0 - args.bm25_b + args.bm25_b * length / max(avgdl, 1.0e-8)
            )
            saturated = float(
                (tf[offset] * (args.bm25_k1 + 1.0) / (tf[offset] + norm).clamp_min(1.0e-8)).item(),
            )
            weight = saturated * float(idf[atom])
        weights[atom] = weight
    return weights


def top_contributions(
    *,
    query_vector: Any,
    doc_vector: Any,
    idf: torch.Tensor,
    df: Counter[int],
    doc_count: int,
    allowed: set[int] | None,
    mode: str,
    args: argparse.Namespace,
    limit: int = 12,
) -> list[dict[str, Any]]:
    q_values = vector_map(query_vector, allowed=allowed)
    d_raw = vector_map(doc_vector, allowed=allowed)
    d_values = doc_weight_map(
        doc_vector,
        idf=idf,
        df=df,
        doc_count=doc_count,
        allowed=allowed,
        mode=mode,
        args=args,
    )
    rows = []
    for atom in sorted(set(q_values) & set(d_values)):
        count = int(df.get(atom, 0))
        rows.append(
            {
                'atom': atom,
                'contribution': q_values[atom] * d_values[atom],
                'df': count,
                'df_ratio': count / max(1, doc_count),
                'idf': float(idf[atom]) if 0 <= atom < int(idf.numel()) else 0.0,
                'query_value': q_values[atom],
                'doc_raw_value': d_raw.get(atom, 0.0),
                'doc_weight': d_values[atom],
            },
        )
    rows.sort(key=lambda row: abs(float(row['contribution'])), reverse=True)
    return rows[:limit]


def classify_case(
    *,
    positive_sparse_atoms: Sequence[dict[str, Any]],
    intruder_sparse_atoms: Sequence[dict[str, Any]],
    positive_policy_atoms: Sequence[dict[str, Any]],
    positive_length: float,
    intruder_length: float,
) -> str:
    if intruder_sparse_atoms:
        top = intruder_sparse_atoms[0]
        if float(top['df_ratio']) >= 0.20:
            return 'HEAD_DF_STOP_ATOM'
        if float(top['df_ratio']) >= 0.10:
            return 'BROAD_TOPICAL_ATOM'
    if intruder_length > positive_length * 1.5:
        return 'DOC_LENGTH_BIAS'
    if positive_policy_atoms and float(positive_policy_atoms[0]['df_ratio']) < 0.01:
        return 'NARROW_SEMANTIC_MATCH'
    if intruder_sparse_atoms and positive_sparse_atoms:
        intruder_value = abs(float(intruder_sparse_atoms[0]['doc_raw_value']))
        positive_value = abs(float(positive_sparse_atoms[0]['doc_raw_value']))
        if intruder_value > positive_value * 2.0:
            return 'VALUE_SCALE_ERROR'
    return 'UNKNOWN'


def build_taxonomy(
    *,
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    relevant: Sequence[set[str]],
    doc_vectors: Sequence[Any],
    query_vectors: Sequence[Any],
    df: Counter[int],
    idf: torch.Tensor,
    rankings_by_name: dict[str, list[list[tuple[str, float]]]],
    policy_name: str,
    policy_allowed: set[int] | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if 'S0_sparse_dot' not in rankings_by_name or policy_name not in rankings_by_name:
        return {
            'status': 'missing_rankings',
            'policy': policy_name,
            'available': sorted(rankings_by_name),
        }
    doc_index = {doc_id: offset for offset, doc_id in enumerate(doc_ids)}
    baseline = rankings_by_name['S0_sparse_dot']
    policy = rankings_by_name[policy_name]
    cases: list[dict[str, Any]] = []
    doc_count = len(doc_vectors)
    for offset, query_id in enumerate(query_ids):
        base_rank, base_doc = rank_position(baseline[offset], relevant[offset])
        policy_rank, policy_doc = rank_position(policy[offset], relevant[offset])
        base_value = base_rank if base_rank is not None else args.top_k + 1
        policy_value = policy_rank if policy_rank is not None else args.top_k + 1
        delta = base_value - policy_value
        if delta == 0:
            continue
        direction = 'gain' if delta > 0 else 'loss'
        positive_doc = policy_doc if direction == 'gain' else base_doc
        if positive_doc is None:
            continue
        other_ranking = baseline[offset] if direction == 'gain' else policy[offset]
        intruder_doc = next((doc_id for doc_id, _score in other_ranking if doc_id not in relevant[offset]), None)
        if intruder_doc is None or positive_doc not in doc_index or intruder_doc not in doc_index:
            continue
        positive_vector = doc_vectors[doc_index[positive_doc]]
        intruder_vector = doc_vectors[doc_index[intruder_doc]]
        query_vector = query_vectors[offset]
        positive_sparse_atoms = top_contributions(
            query_vector=query_vector,
            doc_vector=positive_vector,
            idf=idf,
            df=df,
            doc_count=doc_count,
            allowed=None,
            mode='sparse_dot',
            args=args,
        )
        intruder_sparse_atoms = top_contributions(
            query_vector=query_vector,
            doc_vector=intruder_vector,
            idf=idf,
            df=df,
            doc_count=doc_count,
            allowed=None,
            mode='sparse_dot',
            args=args,
        )
        positive_policy_atoms = top_contributions(
            query_vector=query_vector,
            doc_vector=positive_vector,
            idf=idf,
            df=df,
            doc_count=doc_count,
            allowed=policy_allowed,
            mode='full_bm25',
            args=args,
        )
        intruder_policy_atoms = top_contributions(
            query_vector=query_vector,
            doc_vector=intruder_vector,
            idf=idf,
            df=df,
            doc_count=doc_count,
            allowed=policy_allowed,
            mode='full_bm25',
            args=args,
        )
        positive_length = vector_length(
            filtered_vector(positive_vector, allowed=None)[1],
            activation_transform='raw',
            mode=args.bm25_length_mode,
        )
        intruder_length = vector_length(
            filtered_vector(intruder_vector, allowed=None)[1],
            activation_transform='raw',
            mode=args.bm25_length_mode,
        )
        cases.append(
            {
                'query_id': query_id,
                'direction': direction,
                'delta_rank': delta,
                'baseline_first_positive_rank': base_rank,
                'policy_first_positive_rank': policy_rank,
                'positive_doc': positive_doc,
                'intruder_doc': intruder_doc,
                'positive_length': positive_length,
                'intruder_length': intruder_length,
                'crossing_reason': classify_case(
                    positive_sparse_atoms=positive_sparse_atoms,
                    intruder_sparse_atoms=intruder_sparse_atoms,
                    positive_policy_atoms=positive_policy_atoms,
                    positive_length=positive_length,
                    intruder_length=intruder_length,
                ),
                'positive_sparse_atoms': positive_sparse_atoms,
                'intruder_sparse_atoms': intruder_sparse_atoms,
                'positive_policy_atoms': positive_policy_atoms,
                'intruder_policy_atoms': intruder_policy_atoms,
            },
        )
    cases.sort(key=lambda row: (row['direction'] != 'gain', -abs(int(row['delta_rank']))))
    selected = cases[:args.taxonomy_top_cases]
    reason_counts = Counter(str(row['crossing_reason']) for row in cases)
    return {
        'status': 'ok',
        'policy': policy_name,
        'total_crossing_cases': len(cases),
        'reason_counts': dict(sorted(reason_counts.items())),
        'selected_cases': selected,
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    baseline = payload.get('baseline_metrics') or {}
    sae_baseline = baseline.get('sae', {})
    lines = [
        '# M160 Latent BM25 Component Ablation',
        '',
        f"- `checkpoint`: `{payload['config']['checkpoint']}`",
        f"- `corpus_root`: `{payload['config']['corpus_root']}`",
        f"- `doc_active_k`: `{payload['config']['doc_active_k']}`",
        f"- `query_active_k`: `{payload['config']['query_active_k']}`",
        '',
        '## Quality',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Delta NDCG vs SAE | Delta MAP vs SAE |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in ['bm25', 'dense', 'bm25_dense_score_fusion', 'sae', 'bm25_sae_score_fusion']:
        if name not in baseline:
            continue
        metrics = metric_row(baseline[name])
        delta = metric_deltas(metrics, sae_baseline) if sae_baseline else {}
        lines.append(
            f"| `baseline:{name}` | {metrics['recall@100']:.6f} | "
            f"{metrics['mrr@20']:.6f} | {metrics['ndcg@10']:.6f} | "
            f"{metrics['map@100']:.6f} | {delta.get('ndcg@10', 0.0):+.6f} | "
            f"{delta.get('map@100', 0.0):+.6f} |"
        )
    for name, result in payload['variants'].items():
        metrics = metric_row(result['metrics'])
        delta = metric_deltas(metrics, sae_baseline) if sae_baseline else {}
        lines.append(
            f"| `{name}` | {metrics['recall@100']:.6f} | "
            f"{metrics['mrr@20']:.6f} | {metrics['ndcg@10']:.6f} | "
            f"{metrics['map@100']:.6f} | {delta.get('ndcg@10', 0.0):+.6f} | "
            f"{delta.get('map@100', 0.0):+.6f} |"
        )
    lines.extend([
        '',
        '## Readiness',
        '',
        '```json',
        json.dumps(payload['readiness'], indent=2, sort_keys=True),
        '```',
    ])
    taxonomy = payload.get('taxonomy')
    if taxonomy:
        lines.extend([
            '',
            '## Taxonomy',
            '',
            f"- `policy`: `{taxonomy.get('policy')}`",
            f"- `status`: `{taxonomy.get('status')}`",
            f"- `total_crossing_cases`: `{taxonomy.get('total_crossing_cases', 0)}`",
            '',
            '```json',
            json.dumps(taxonomy.get('reason_counts', {}), indent=2, sort_keys=True),
            '```',
        ])
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    log(f'using device={device}')

    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, _query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    valid = [index for index, rel in enumerate(relevant) if rel & embed_doc_set]
    query_ids = [query_ids[index] for index in valid]
    query_embeddings = query_embeddings[valid]
    relevant = [relevant[index] & embed_doc_set for index in valid]

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=args.score_scale)
    feature_count = feature_count_from_checkpoint(args.checkpoint)

    log('encoding document sparse vectors')
    doc_vectors = encode_sparse_vectors(
        retriever.query_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    if args.doc_active_k > 0:
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k)
    if feature_count is None:
        feature_count = feature_count_from_vectors(doc_vectors)

    doc_df = sparse_df_counter(doc_vectors)
    idf = dense_idf(df=doc_df, doc_count=len(doc_vectors), feature_count=feature_count)
    live_atoms = sorted(doc_df)
    query_allowed = None
    if args.max_df_ratio < 1.0:
        max_df = int(args.max_df_ratio * max(1, len(doc_vectors)))
        query_allowed = {atom for atom, count in doc_df.items() if count <= max_df}
        log(f'query DF allow-list atoms={len(query_allowed)}')

    log('encoding query sparse vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    if args.query_active_k > 0:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=args.query_active_k,
            allowed=query_allowed,
        )
    elif query_allowed is not None:
        query_vectors = clip_sparse_vectors(query_vectors, active_k=0, allowed=query_allowed)

    baseline_payload = load_json(args.baseline_eval_json) or {}
    baseline_metrics = baseline_payload.get('metrics') or {}
    bm25_rankings = load_bm25_rankings(args.baseline_rankings, query_ids=query_ids)

    variant_specs: list[dict[str, Any]] = [
        {'name': 'S0_sparse_dot', 'mode': 'sparse_dot', 'idf': None},
        {'name': 'S1_idf_only', 'mode': 'idf_only', 'idf': idf},
        {'name': 'S2_saturation_only_b0_idf1', 'mode': 'saturation_only', 'idf': None},
        {'name': 'S3_idf_saturation_b0', 'mode': 'idf_saturation', 'idf': idf},
        {'name': 'S4_length_norm_only_idf1', 'mode': 'length_norm_only', 'idf': None},
        {'name': 'S5_idf_length_norm_no_saturation', 'mode': 'idf_length_norm', 'idf': idf},
        {'name': 'S6_full_bm25', 'mode': 'full_bm25', 'idf': idf},
        {'name': 'S9_full_bm25_shuffled_idf', 'mode': 'full_bm25', 'idf': shuffled_idf_tensor(idf, live_atoms=live_atoms, seed=args.random_seed)},
        {'name': 'S10_full_bm25_shuffled_doc_length', 'mode': 'full_bm25', 'idf': idf, 'shuffled_lengths': True},
        {'name': 'S11_binary_full_bm25', 'mode': 'binary_bm25', 'idf': idf},
    ]
    head_prune_details: dict[str, Any] = {}
    taxonomy_allowed: set[int] | None = None
    for frac in args.head_prune_fracs:
        allowed, head_atoms = high_df_allowed(
            df=doc_df,
            feature_count=feature_count,
            prune_frac=frac,
        )
        random_removed = set(random.Random(args.random_seed + int(frac * 1_000_000)).sample(live_atoms, len(head_atoms)))
        random_allowed = set(range(feature_count)) - random_removed
        label = label_float(frac)
        head_name = f'S7_full_bm25_head_prune_{label}'
        random_name = f'S8_full_bm25_random_prune_{label}'
        if head_name == args.taxonomy_policy:
            taxonomy_allowed = allowed
        head_prune_details[head_name] = {
            'prune_frac': frac,
            'removed_atom_count': len(head_atoms),
            'removed_atoms_top20': head_atoms[:20],
            'random_removed_atoms_top20': sorted(random_removed)[:20],
        }
        variant_specs.append({
            'name': head_name,
            'mode': 'full_bm25',
            'idf': idf,
            'doc_allowed': allowed,
            'query_allowed': allowed,
        })
        variant_specs.append({
            'name': random_name,
            'mode': 'full_bm25',
            'idf': idf,
            'doc_allowed': random_allowed,
            'query_allowed': random_allowed,
        })

    if args.include_idf_topk:
        head_atoms = {
            atom for atom, count in doc_df.items()
            if count / max(1, len(doc_vectors)) >= args.idf_topk_head_df_ratio
        }
        for alpha in args.idf_topk_alphas:
            for quota in args.idf_topk_head_quotas:
                docs = idf_topk_vectors(
                    doc_vectors,
                    idf=idf,
                    alpha=alpha,
                    active_k=args.doc_active_k,
                    allowed=None,
                    head_atoms=head_atoms,
                    max_head_atoms=quota,
                )
                queries = idf_topk_vectors(
                    query_vectors,
                    idf=idf,
                    alpha=alpha,
                    active_k=args.query_active_k,
                    allowed=query_allowed,
                    head_atoms=head_atoms,
                    max_head_atoms=quota,
                )
                variant_specs.append({
                    'name': f'E3_idf_topk_a{label_float(alpha)}_headq{quota}',
                    'mode': 'full_bm25',
                    'idf': idf,
                    'doc_vectors_override': docs,
                    'query_vectors_override': queries,
                    'experiment': 'idf_aware_retrieval_topk',
                    'idf_topk_alpha': alpha,
                    'idf_topk_head_quota': quota,
                })

    variants: dict[str, Any] = {}
    fusion_metrics: dict[str, dict[str, float]] = {}
    rankings_for_output: dict[str, Any] = {}
    rankings_by_name: dict[str, list[list[tuple[str, float]]]] = {}
    for spec in variant_specs:
        name = str(spec['name'])
        result = run_variant(
            name=name,
            mode=str(spec['mode']),
            doc_vectors=spec.get('doc_vectors_override') or doc_vectors,
            query_vectors=spec.get('query_vectors_override') or query_vectors,
            doc_ids=doc_ids,
            relevant=relevant,
            args=args,
            idf=spec.get('idf'),
            doc_allowed=spec.get('doc_allowed'),
            query_allowed=spec.get('query_allowed'),
            activation_transform=str(spec.get('activation_transform', 'raw')),
            shuffled_lengths=bool(spec.get('shuffled_lengths', False)),
            seed=args.random_seed + len(variants),
        )
        rankings = result.pop('rankings')
        rankings_by_name[name] = rankings
        variants[name] = {
            **result,
            **{
                key: value for key, value in spec.items()
                if key in {'experiment', 'idf_topk_alpha', 'idf_topk_head_quota'}
            },
        }
        if bm25_rankings is not None:
            fused_rankings = [
                minmax_bm25_sae_fusion(
                    latent_ranking,
                    bm25_ranking,
                    weight_sae=args.score_fusion_latent_weight,
                    weight_bm25=args.score_fusion_bm25_weight,
                    mode=args.fusion_mode,
                    top_k=args.top_k,
                )
                for bm25_ranking, latent_ranking in zip(bm25_rankings, rankings)
            ]
            fusion_metrics[f'bm25_{name}_score_fusion'] = evaluate_rankings(
                fused_rankings,
                relevant,
            )
            if args.write_rankings:
                rankings_for_output[f'bm25_{name}_score_fusion'] = fused_rankings
        if args.write_rankings:
            rankings_for_output[name] = rankings

    sparse_metrics = variants['S0_sparse_dot']['metrics']
    full_metrics = variants['S6_full_bm25']['metrics']
    idf_metrics = variants['S1_idf_only']['metrics']
    binary_metrics = variants['S11_binary_full_bm25']['metrics']
    readiness = {
        'atom_df': df_readiness(doc_df, doc_count=len(doc_vectors)),
        'bm25_vs_dot_gap': metric_deltas(full_metrics, sparse_metrics),
        'idf_only_vs_dot_gap': metric_deltas(idf_metrics, sparse_metrics),
        'binary_vs_value_gap': metric_deltas(binary_metrics, full_metrics),
    }
    for frac in args.head_prune_fracs:
        label = label_float(frac)
        head_name = f'S7_full_bm25_head_prune_{label}'
        random_name = f'S8_full_bm25_random_prune_{label}'
        if head_name in variants and random_name in variants:
            readiness[f'head_prune_vs_random_{label}'] = metric_deltas(
                variants[head_name]['metrics'],
                variants[random_name]['metrics'],
            )

    taxonomy = None
    if args.write_taxonomy:
        taxonomy = build_taxonomy(
            query_ids=query_ids,
            doc_ids=doc_ids,
            relevant=relevant,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            df=doc_df,
            idf=idf,
            rankings_by_name=rankings_by_name,
            policy_name=args.taxonomy_policy,
            policy_allowed=taxonomy_allowed,
            args=args,
        )

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents_with_embeddings': len(doc_ids),
            'queries_with_embedding_and_relevance': len(query_ids),
            'top_k': args.top_k,
            'feature_count': feature_count,
        },
        'baseline_metrics': baseline_metrics,
        'head_prune_details': head_prune_details,
        'variants': variants,
        'fusion_metrics': fusion_metrics,
        'readiness': readiness,
        'taxonomy': taxonomy,
    }
    write_json(args.output_dir / 'm160_latent_bm25_component_ablation.json', payload)
    render_markdown(payload, args.output_dir / 'm160_latent_bm25_component_ablation.md')
    if args.write_rankings:
        path = args.output_dir / 'm160_latent_bm25_component_rankings.jsonl'
        log(f'writing rankings {path}')
        with path.open('w', encoding='utf-8') as handle:
            for index, query_id in enumerate(query_ids):
                row = {'query_id': query_id, 'relevant': sorted(relevant[index])}
                for name, rankings in rankings_for_output.items():
                    row[name] = rankings[index]
                handle.write(json.dumps(row, sort_keys=True) + '\n')
    if taxonomy is not None:
        write_json(args.output_dir / 'm160_atom_failure_taxonomy.json', taxonomy)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
