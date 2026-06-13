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
    build_sparse_index,
    clip_sparse_vectors,
    evaluate_rankings,
    load_bm25_rankings_cache,
    load_checkpoint_fusion_mode,
    load_queries,
    load_retriever,
    minmax_bm25_sae_fusion,
    read_jsonl,
    search_sparse_index,
)


DEFAULT_CORPUS_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-m160a-stage-d1-m150-subset-q500-eval-corpus-v1',
)
DEFAULT_REFERENCE_RANKINGS = Path(
    '/home/huoju/leask/runs/m200/'
    'm160a-stagea-v1beststep129k-origschedule-bf16-compile-fused-v2-eval/'
    'fixed_eval/m200_v2_latest/m110_full_corpus_rankings.jsonl',
)
DEFAULT_BASELINE_EVAL = Path(
    '/home/huoju/leask/runs/m200/'
    'm160a-stagea-v1beststep129k-origschedule-bf16-compile-fused-v2-eval/'
    'fixed_eval/m200_v2_latest/m110_full_corpus_index_eval.json',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m200/m200-stage2-posthoc-sweep-v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run M200 stage2 post-hoc diagnostics: DF cap, IDF score '
            'downweight, query high-DF pruning, and iso-cost selection.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--reference-rankings', type=Path, default=DEFAULT_REFERENCE_RANKINGS)
    parser.add_argument('--baseline-eval', type=Path, default=DEFAULT_BASELINE_EVAL)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--checkpoint',
        action='append',
        required=True,
        metavar='NAME=PATH',
        help='Checkpoint spec. May be repeated.',
    )
    parser.add_argument('--baseline-name', default='m200_v2_latest')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--sae-search-top-k', type=int, default=1000)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--preload-retrievers',
        action='store_true',
        help=(
            'Load all retrievers onto the selected device before loading the '
            'eval corpus. This can avoid late CUDA allocation failures on '
            'unified-memory systems.'
        ),
    )
    parser.add_argument('--score-fusion-sae-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=0.45)
    parser.add_argument('--max-df-ratios', default='0.12,0.10,0.08,0.06,0.04,0.03')
    parser.add_argument('--idf-prune-base-max-df-ratio', type=float, default=0.12)
    parser.add_argument('--idf-alphas', default='0.00,0.25,0.50,0.75,1.00')
    parser.add_argument('--query-high-df-prune-fracs', default='0.00,0.05,0.10,0.20')
    parser.add_argument('--margin-candidate-k', type=int, default=100)
    parser.add_argument('--skip-margin', action='store_true')
    return parser.parse_args()


def parse_floats(value: str) -> list[float]:
    output = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not output:
        raise ValueError('expected at least one float')
    return output


def checkpoint_specs(values: Sequence[str]) -> list[tuple[str, Path]]:
    output = []
    for value in values:
        if '=' not in value:
            raise ValueError(f'checkpoint spec must be NAME=PATH: {value}')
        name, path = value.split('=', 1)
        if not name:
            raise ValueError(f'empty checkpoint name: {value}')
        output.append((name, Path(path)))
    return output


def log(message: str) -> None:
    print(f'[m200_stage2_sweep] {message}', flush=True)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def safe_rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def gini(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(max(0.0, float(value)) for value in values)
    total = sum(sorted_values)
    if total <= 0.0:
        return 0.0
    n = len(sorted_values)
    weighted = sum((index + 1) * value for index, value in enumerate(sorted_values))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n


def sparse_df_counter(vectors: Sequence[Any]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for vector in vectors:
        counts.update(int(index) for index in set(vector.indices.cpu().tolist()))
    return counts


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(
            vector.indices.detach().cpu().tolist(),
            vector.values.detach().cpu().tolist(),
        )
    }


def load_embeddings(rows: Sequence[dict[str, Any]]) -> tuple[list[str], torch.Tensor]:
    ids = []
    vectors = []
    for row in rows:
        embedding = row.get('embedding')
        if isinstance(embedding, list):
            ids.append(str(row['id']))
            vectors.append(torch.tensor(embedding, dtype=torch.float32))
    if not vectors:
        raise ValueError('no embeddings found')
    return ids, torch.stack(vectors)


def load_reference_rankings(
    path: Path,
    *,
    query_ids: Sequence[str],
) -> dict[str, list[list[tuple[str, float]]]]:
    by_query: dict[str, dict[str, list[tuple[str, float]]]] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            query_id = str(row['query_id'])
            by_query[query_id] = {
                key: [
                    (str(doc_id), float(score))
                    for doc_id, score in row.get(key, [])
                ]
                for key in ('bm25', 'dense', 'bm25_dense_score_fusion')
            }
    missing = [query_id for query_id in query_ids if query_id not in by_query]
    if missing:
        raise ValueError(
            f'reference rankings missing {len(missing)} query ids; '
            f'first={missing[0]}',
        )
    return {
        key: [by_query[query_id][key] for query_id in query_ids]
        for key in ('bm25', 'dense', 'bm25_dense_score_fusion')
    }


def allowed_atoms_from_df(
    doc_df: Counter[int],
    *,
    total_docs: int,
    max_df_ratio: float,
) -> set[int] | None:
    if max_df_ratio >= 1.0:
        return None
    max_df = int(max_df_ratio * max(1, total_docs))
    return {atom for atom, count in doc_df.items() if count <= max_df}


def prune_query_high_df(
    vectors: Sequence[Any],
    *,
    doc_df: Counter[int],
    fraction: float,
) -> list[Any]:
    from diffsae.index import SparseVector

    if fraction <= 0.0:
        return list(vectors)
    output = []
    for vector in vectors:
        indices = vector.indices.detach().cpu()
        values = vector.values.detach().cpu()
        count = int(indices.numel())
        remove_n = int(math.ceil(count * fraction))
        if remove_n <= 0 or remove_n >= count:
            output.append(vector)
            continue
        order = sorted(
            range(count),
            key=lambda offset: doc_df.get(int(indices[offset].item()), 0),
            reverse=True,
        )
        drop = set(order[:remove_n])
        keep = [offset for offset in range(count) if offset not in drop]
        output.append(SparseVector(indices=indices[keep], values=values[keep]))
    return output


def apply_idf_alpha(
    vectors: Sequence[Any],
    *,
    doc_df: Counter[int],
    total_docs: int,
    alpha: float,
) -> list[Any]:
    from diffsae.index import SparseVector

    if abs(alpha) <= 1.0e-12:
        return list(vectors)
    output = []
    for vector in vectors:
        indices = vector.indices.detach().cpu()
        values = vector.values.detach().cpu().clone()
        for offset, atom_tensor in enumerate(indices):
            atom = int(atom_tensor.item())
            df = max(0, int(doc_df.get(atom, 0)))
            idf = math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
            values[offset] *= float(idf ** alpha)
        output.append(SparseVector(indices=indices, values=values))
    return output


def search_rankings(
    *,
    sparse_index: Any,
    backend_name: str,
    query_vectors: Sequence[Any],
    top_k: int,
    batch_size: int,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    rankings, stats = search_sparse_index(
        sparse_index=sparse_index,
        backend_name=backend_name,
        query_vectors=query_vectors,
        top_k=top_k,
        batch_size=batch_size,
    )
    return rankings, {
        key: mean([float(row[key]) for row in stats])
        for key in ('accumulator_entries', 'elapsed_sec', 'postings_touched')
    }


def ranking_ids(ranking: Sequence[tuple[str, float]], *, top_k: int) -> list[str]:
    return [str(doc_id) for doc_id, _score in ranking[:top_k]]


def first_hit_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return index
    return None


def recall_at(ranking: Sequence[tuple[str, float]], relevant: set[str], *, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranking_ids(ranking, top_k=k)) & relevant) / len(relevant)


def deep_sae_metrics(
    sae_rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
) -> dict[str, float]:
    recalls = []
    hits = []
    first_ranks = []
    for ranking, rel in zip(sae_rankings, relevant):
        ranked = ranking_ids(ranking, top_k=1000)
        recall = len(set(ranked) & rel) / max(1, len(rel))
        rank = first_hit_rank(ranked, rel)
        recalls.append(recall)
        hits.append(1.0 if rank is not None else 0.0)
        if rank is not None:
            first_ranks.append(float(rank))
    return {
        'first_positive_rank_mean': mean(first_ranks),
        'query_hit@1000': mean(hits),
        'recall@1000': mean(recalls),
    }


def dense_preservation_metrics(
    *,
    dense_rankings: Sequence[Sequence[tuple[str, float]]],
    bm25_sae_rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
    top_k: int,
) -> dict[str, float]:
    dense_hits = 0
    preserved = 0
    dense_hit_queries = 0
    dense_hit_bm25_sae_miss = 0
    jaccards = []
    for dense, fused, rel in zip(dense_rankings, bm25_sae_rankings, relevant):
        dense_set = set(ranking_ids(dense, top_k=top_k))
        fused_set = set(ranking_ids(fused, top_k=top_k))
        dense_rel = dense_set & rel
        dense_hits += len(dense_rel)
        preserved += len(dense_rel & fused_set)
        dense_hit = bool(dense_rel)
        fused_hit = bool(fused_set & rel)
        dense_hit_queries += int(dense_hit)
        dense_hit_bm25_sae_miss += int(dense_hit and not fused_hit)
        union = dense_set | fused_set
        jaccards.append(len(dense_set & fused_set) / max(1, len(union)))
    return {
        'dense_bm25_sae_jaccard': mean(jaccards),
        'dense_hit_bm25_sae_miss_rate': safe_rate(
            dense_hit_bm25_sae_miss,
            len(relevant),
        ),
        'dense_positive_preservation_by_bm25_sae': safe_rate(
            preserved,
            dense_hits,
        ),
        'dense_query_hit_rate': safe_rate(dense_hit_queries, len(relevant)),
    }


def contribution_margin(
    *,
    query_ids: Sequence[str],
    query_vectors: Sequence[Any],
    doc_vector_by_id: dict[str, Any],
    bm25_sae_rankings: Sequence[Sequence[tuple[str, float]]],
    relevant_by_query: dict[str, set[str]],
    candidate_k: int,
) -> dict[str, float]:
    query_atom_cache = {
        query_id: sparse_to_dict(vector)
        for query_id, vector in zip(query_ids, query_vectors)
    }
    doc_atom_cache: dict[str, dict[int, float]] = {}

    def doc_atoms(doc_id: str) -> dict[int, float] | None:
        vector = doc_vector_by_id.get(doc_id)
        if vector is None:
            return None
        cached = doc_atom_cache.get(doc_id)
        if cached is None:
            cached = sparse_to_dict(vector)
            doc_atom_cache[doc_id] = cached
        return cached

    pos_contribs = []
    neg_contribs = []
    pos_shared = []
    neg_shared = []
    positive_queries = 0
    for query_id, ranking in zip(query_ids, bm25_sae_rankings):
        q_atoms = query_atom_cache[query_id]
        relevant = relevant_by_query[query_id]
        query_positive_pairs = 0
        for doc_id, _score in ranking[:candidate_k]:
            d_atoms = doc_atoms(str(doc_id))
            if d_atoms is None:
                continue
            if len(q_atoms) < len(d_atoms):
                shared = [(atom, value, d_atoms.get(atom, 0.0)) for atom, value in q_atoms.items()]
            else:
                shared = [(atom, q_atoms.get(atom, 0.0), value) for atom, value in d_atoms.items()]
            positive_total = sum(q_value * d_value for _atom, q_value, d_value in shared if d_value)
            shared_count = sum(1 for _atom, _q_value, d_value in shared if d_value)
            if positive_total <= 0.0:
                continue
            if str(doc_id) in relevant:
                pos_contribs.append(float(positive_total))
                pos_shared.append(float(shared_count))
                query_positive_pairs += 1
            else:
                neg_contribs.append(float(positive_total))
                neg_shared.append(float(shared_count))
        positive_queries += int(query_positive_pairs > 0)

    pos_mean = mean(pos_contribs)
    neg_mean = mean(neg_contribs)
    return {
        'negative_mean_pair_contribution': neg_mean,
        'negative_mean_shared_atoms': mean(neg_shared),
        'negative_pairs': float(len(neg_contribs)),
        'positive_mean_pair_contribution': pos_mean,
        'positive_mean_shared_atoms': mean(pos_shared),
        'positive_pairs': float(len(pos_contribs)),
        'positive_query_hit_rate': safe_rate(positive_queries, len(query_ids)),
        'positive_vs_negative_contribution_margin': pos_mean - neg_mean,
    }


def doc_utilization(
    *,
    doc_vectors: Sequence[Any],
    doc_df: Counter[int],
    n_features: int,
) -> dict[str, float]:
    counts = [float(value) for value in doc_df.values()]
    live = len(counts)
    total_postings = sum(counts)
    top_n = max(1, int(math.ceil(max(1, live) * 0.01)))
    return {
        'dead_doc_atom_ratio': 1.0 - safe_rate(live, n_features),
        'doc_atom_df_gini': gini(counts),
        'doc_live_atoms': float(live),
        'mean_doc_active_atoms': mean([float(vector.indices.numel()) for vector in doc_vectors]),
        'top_1pct_doc_atoms_postings_share': safe_rate(
            sum(sorted(counts, reverse=True)[:top_n]),
            total_postings,
        ),
        'total_doc_postings': total_postings,
    }


def query_utilization(query_vectors: Sequence[Any], *, n_features: int) -> dict[str, float]:
    counts: Counter[int] = Counter()
    active = []
    for vector in query_vectors:
        active.append(float(vector.indices.numel()))
        counts.update(int(index) for index in set(vector.indices.cpu().tolist()))
    live = len(counts)
    return {
        'dead_query_atom_ratio': 1.0 - safe_rate(live, n_features),
        'mean_query_active_atoms': mean(active),
        'query_atom_gini': gini([float(value) for value in counts.values()]),
        'query_live_atoms': float(live),
    }


def get_n_features(retriever: Any) -> int:
    sae = retriever.query_sae
    return int(
        getattr(sae, 'n_features', 0)
        or getattr(sae, 'num_features', 0)
        or getattr(sae, 'features', 0)
        or 16384
    )


def run_row(
    *,
    checkpoint_name: str,
    sweep_type: str,
    row_config: dict[str, Any],
    sparse_index: Any,
    backend_name: str,
    base_query_vectors: Sequence[Any],
    doc_df: Counter[int],
    doc_vector_by_id: dict[str, Any],
    total_docs: int,
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    dense_rankings: Sequence[Sequence[tuple[str, float]]],
    query_ids: Sequence[str],
    relevant: Sequence[set[str]],
    relevant_by_query: dict[str, set[str]],
    fusion_mode: str,
    args: argparse.Namespace,
    n_features: int,
) -> dict[str, Any]:
    allowed = allowed_atoms_from_df(
        doc_df,
        total_docs=total_docs,
        max_df_ratio=float(row_config['max_df_ratio']),
    )
    query_vectors = clip_sparse_vectors(
        base_query_vectors,
        active_k=0,
        allowed=allowed,
    )
    query_vectors = prune_query_high_df(
        query_vectors,
        doc_df=doc_df,
        fraction=float(row_config['query_high_df_prune_frac']),
    )
    query_vectors = apply_idf_alpha(
        query_vectors,
        doc_df=doc_df,
        total_docs=total_docs,
        alpha=float(row_config['idf_alpha']),
    )
    sae_rankings, sae_diag = search_rankings(
        sparse_index=sparse_index,
        backend_name=backend_name,
        query_vectors=query_vectors,
        top_k=args.sae_search_top_k,
        batch_size=args.sparse_search_batch_size,
    )
    bm25_sae_rankings = [
        minmax_bm25_sae_fusion(
            sae_ranking[:args.top_k],
            bm25_ranking,
            weight_sae=args.score_fusion_sae_weight,
            weight_bm25=args.score_fusion_bm25_weight,
            mode=fusion_mode,
            top_k=args.top_k,
        )
        for bm25_ranking, sae_ranking in zip(bm25_rankings, sae_rankings)
    ]
    metrics = {
        'bm25_sae_score_fusion': evaluate_rankings(bm25_sae_rankings, relevant),
        'sae': evaluate_rankings(
            [ranking[:args.top_k] for ranking in sae_rankings],
            relevant,
        ),
        'sae_deep': deep_sae_metrics(sae_rankings, relevant),
    }
    pae = dense_preservation_metrics(
        dense_rankings=dense_rankings,
        bm25_sae_rankings=bm25_sae_rankings,
        relevant=relevant,
        top_k=args.top_k,
    )
    margin = None
    if not args.skip_margin:
        margin = contribution_margin(
            query_ids=query_ids,
            query_vectors=query_vectors,
            doc_vector_by_id=doc_vector_by_id,
            bm25_sae_rankings=bm25_sae_rankings,
            relevant_by_query=relevant_by_query,
            candidate_k=args.margin_candidate_k,
        )

    return {
        'checkpoint': checkpoint_name,
        'config': row_config,
        'diagnostics': {
            'sae': sae_diag,
            'query_utilization': query_utilization(query_vectors, n_features=n_features),
        },
        'margin': margin,
        'metrics': metrics,
        'pae': pae,
        'sweep_type': sweep_type,
    }


def flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    bm25_sae = row['metrics']['bm25_sae_score_fusion']
    sae = row['metrics']['sae']
    deep = row['metrics']['sae_deep']
    diag = row['diagnostics']['sae']
    margin = row.get('margin') or {}
    pae = row.get('pae') or {}
    return {
        'checkpoint': row['checkpoint'],
        'sweep_type': row['sweep_type'],
        'max_df_ratio': row['config']['max_df_ratio'],
        'idf_alpha': row['config']['idf_alpha'],
        'query_high_df_prune_frac': row['config']['query_high_df_prune_frac'],
        'bm25_sae_mrr@20': bm25_sae.get('mrr@20', 0.0),
        'bm25_sae_map@100': bm25_sae.get('map@100', 0.0),
        'bm25_sae_r@100': bm25_sae.get('recall@100', 0.0),
        'sae_mrr@20': sae.get('mrr@20', 0.0),
        'sae_r@100': sae.get('recall@100', 0.0),
        'sae_query_hit@1000': deep.get('query_hit@1000', 0.0),
        'sae_r@1000': deep.get('recall@1000', 0.0),
        'postings_touched': diag.get('postings_touched', 0.0),
        'accumulator_entries': diag.get('accumulator_entries', 0.0),
        'dense_positive_preserved': pae.get('dense_positive_preservation_by_bm25_sae', 0.0),
        'dense_hit_bm25_sae_miss_rate': pae.get('dense_hit_bm25_sae_miss_rate', 0.0),
        'positive_vs_negative_margin': margin.get('positive_vs_negative_contribution_margin'),
    }


def hard_gate(
    flat: dict[str, Any],
    *,
    baseline_flat: dict[str, Any],
    doc_util: dict[str, float],
    baseline_doc_util: dict[str, float],
) -> dict[str, bool]:
    margin = flat.get('positive_vs_negative_margin')
    baseline_margin = baseline_flat.get('positive_vs_negative_margin')
    margin_pass = (
        True
        if margin is None or baseline_margin is None
        else float(margin) >= float(baseline_margin) - 0.005
    )
    return {
        'accumulator_le_1.10x': (
            float(flat['accumulator_entries'])
            <= float(baseline_flat['accumulator_entries']) * 1.10
        ),
        'doc_df_gini_le_base_plus_0.05': (
            doc_util['doc_atom_df_gini']
            <= baseline_doc_util['doc_atom_df_gini'] + 0.05
        ),
        'margin_ge_base_minus_0.005': margin_pass,
        'postings_le_1.10x': (
            float(flat['postings_touched'])
            <= float(baseline_flat['postings_touched']) * 1.10
        ),
        'top1_share_le_base_plus_0.02': (
            doc_util['top_1pct_doc_atoms_postings_share']
            <= baseline_doc_util['top_1pct_doc_atoms_postings_share'] + 0.02
        ),
    }


def build_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M200 Stage2 Post-hoc Sweep',
        '',
        f"Generated at: `{payload['generated_at']}`",
        '',
        '## Iso-cost Rows',
        '',
        (
            '| checkpoint | sweep | df | idf | prune | MRR@20 | R@100 | '
            'SAE hit@1000 | postings | accum | dense preserved | margin | hard gate |'
        ),
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['summary']['iso_cost_rows']:
        gate = row.get('hard_gate', {})
        gate_text = 'pass' if gate and all(gate.values()) else 'fail'
        flat = row['flat']
        margin = flat.get('positive_vs_negative_margin')
        lines.append(
            '| `{checkpoint}` | `{sweep_type}` | {df:.2f} | {idf:.2f} | {prune:.2f} | '
            '{mrr:.4f} | {recall:.4f} | {hit1000:.4f} | {postings:.0f} | '
            '{accum:.0f} | {dense:.4f} | {margin} | {gate} |'.format(
                checkpoint=flat['checkpoint'],
                sweep_type=flat['sweep_type'],
                df=float(flat['max_df_ratio']),
                idf=float(flat['idf_alpha']),
                prune=float(flat['query_high_df_prune_frac']),
                mrr=float(flat['bm25_sae_mrr@20']),
                recall=float(flat['bm25_sae_r@100']),
                hit1000=float(flat['sae_query_hit@1000']),
                postings=float(flat['postings_touched']),
                accum=float(flat['accumulator_entries']),
                dense=float(flat['dense_positive_preserved']),
                margin='n/a' if margin is None else f'{float(margin):.4f}',
                gate=gate_text,
            )
        )
    lines.extend(['', '## Best Retrieval Rows', ''])
    lines.extend([
        '| checkpoint | sweep | df | idf | prune | MRR@20 | R@100 | postings | hard gate |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in payload['summary']['best_retrieval_rows']:
        flat = row['flat']
        gate = row.get('hard_gate', {})
        gate_text = 'pass' if gate and all(gate.values()) else 'fail'
        lines.append(
            '| `{checkpoint}` | `{sweep_type}` | {df:.2f} | {idf:.2f} | {prune:.2f} | '
            '{mrr:.4f} | {recall:.4f} | {postings:.0f} | {gate} |'.format(
                checkpoint=flat['checkpoint'],
                sweep_type=flat['sweep_type'],
                df=float(flat['max_df_ratio']),
                idf=float(flat['idf_alpha']),
                prune=float(flat['query_high_df_prune_frac']),
                mrr=float(flat['bm25_sae_mrr@20']),
                recall=float(flat['bm25_sae_r@100']),
                postings=float(flat['postings_touched']),
                gate=gate_text,
            )
        )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    max_df_ratios = parse_floats(args.max_df_ratios)
    idf_alphas = parse_floats(args.idf_alphas)
    prune_fracs = parse_floats(args.query_high_df_prune_fracs)
    specs = checkpoint_specs(args.checkpoint)

    preloaded_retrievers: dict[str, tuple[Any, int, str]] = {}
    if args.preload_retrievers:
        for checkpoint_name, checkpoint_path in specs:
            if checkpoint_name in preloaded_retrievers:
                raise ValueError(f'duplicate checkpoint name: {checkpoint_name}')
            log(f'checkpoint {checkpoint_name}: preloading {checkpoint_path}')
            retriever = load_retriever(checkpoint_path, device=device)
            n_features = get_n_features(retriever)
            fusion_mode = load_checkpoint_fusion_mode(checkpoint_path)
            preloaded_retrievers[checkpoint_name] = (
                retriever,
                n_features,
                fusion_mode,
            )
            log(f'checkpoint {checkpoint_name}: preloaded fusion_mode={fusion_mode}')

    log(f'loading corpus {args.corpus_root}')
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    doc_ids, doc_embeddings = load_embeddings(doc_rows)
    all_query_ids, _query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    keep = [index for index, rel in enumerate(relevant) if rel & embed_doc_set]
    query_ids = [all_query_ids[index] for index in keep]
    query_embeddings = query_embeddings[keep]
    relevant = [relevant[index] & embed_doc_set for index in keep]
    relevant_by_query = dict(zip(query_ids, relevant))
    log(f'loaded docs={len(doc_ids)} queries={len(query_ids)}')

    bm25_rankings, _bm25_diagnostics = load_bm25_rankings_cache(
        args.reference_rankings,
        query_ids=query_ids,
    )
    controls = load_reference_rankings(args.reference_rankings, query_ids=query_ids)
    dense_rankings = controls['dense']

    baseline_eval = json.loads(args.baseline_eval.read_text(encoding='utf-8'))
    baseline_eval_diag = (baseline_eval.get('diagnostics') or {}).get('sae') or {}

    all_rows = []
    per_checkpoint_doc_util: dict[str, dict[str, float]] = {}
    for checkpoint_name, checkpoint_path in specs:
        if checkpoint_name in preloaded_retrievers:
            retriever, n_features, fusion_mode = preloaded_retrievers.pop(checkpoint_name)
            log(f'checkpoint {checkpoint_name}: using preloaded retriever')
        else:
            log(f'checkpoint {checkpoint_name}: loading {checkpoint_path}')
            retriever = load_retriever(checkpoint_path, device=device)
            n_features = get_n_features(retriever)
            fusion_mode = load_checkpoint_fusion_mode(checkpoint_path)
        log(f'checkpoint {checkpoint_name}: fusion_mode={fusion_mode}')
        from diffsae import SparseDotConfig
        from diffsae.index import encode_sparse_vectors

        scoring = SparseDotConfig(normalize=True, score_scale=20.0)
        doc_sae = retriever.doc_sae or retriever.query_sae
        log(f'checkpoint {checkpoint_name}: encoding docs')
        doc_vectors = encode_sparse_vectors(
            doc_sae,
            doc_embeddings,
            scoring=scoring,
            mode='hard',
            batch_size=args.doc_batch_size,
            device=device,
        )
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k)
        doc_df = sparse_df_counter(doc_vectors)
        doc_vector_by_id = dict(zip(doc_ids, doc_vectors))
        doc_util = doc_utilization(
            doc_vectors=doc_vectors,
            doc_df=doc_df,
            n_features=n_features,
        )
        per_checkpoint_doc_util[checkpoint_name] = doc_util
        log(f'checkpoint {checkpoint_name}: building sparse index')
        sparse_index, backend_name = build_sparse_index(
            backend=args.sparse_index_backend,
            vectors=doc_vectors,
            scoring=scoring,
            doc_ids=doc_ids,
        )
        log(f'checkpoint {checkpoint_name}: backend={backend_name}')
        log(f'checkpoint {checkpoint_name}: encoding queries')
        base_query_vectors = encode_sparse_vectors(
            retriever.query_sae,
            query_embeddings,
            scoring=scoring,
            mode='hard',
            batch_size=args.query_batch_size,
            device=device,
        )
        base_query_vectors = clip_sparse_vectors(
            base_query_vectors,
            active_k=args.query_active_k,
        )

        row_configs = []
        for max_df_ratio in max_df_ratios:
            row_configs.append((
                'df_cap',
                {
                    'idf_alpha': 0.0,
                    'max_df_ratio': max_df_ratio,
                    'query_high_df_prune_frac': 0.0,
                },
            ))
        for alpha in idf_alphas:
            for prune_frac in prune_fracs:
                row_configs.append((
                    'idf_prune',
                    {
                        'idf_alpha': alpha,
                        'max_df_ratio': args.idf_prune_base_max_df_ratio,
                        'query_high_df_prune_frac': prune_frac,
                    },
                ))

        seen = set()
        for sweep_type, row_config in row_configs:
            key = (
                sweep_type,
                round(float(row_config['max_df_ratio']), 6),
                round(float(row_config['idf_alpha']), 6),
                round(float(row_config['query_high_df_prune_frac']), 6),
            )
            if key in seen:
                continue
            seen.add(key)
            log(f'checkpoint {checkpoint_name}: running {key}')
            row = run_row(
                checkpoint_name=checkpoint_name,
                sweep_type=sweep_type,
                row_config=row_config,
                sparse_index=sparse_index,
                backend_name=backend_name,
                base_query_vectors=base_query_vectors,
                doc_df=doc_df,
                doc_vector_by_id=doc_vector_by_id,
                total_docs=len(doc_ids),
                bm25_rankings=bm25_rankings,
                dense_rankings=dense_rankings,
                query_ids=query_ids,
                relevant=relevant,
                relevant_by_query=relevant_by_query,
                fusion_mode=fusion_mode,
                args=args,
                n_features=n_features,
            )
            all_rows.append(row)
            write_json(
                args.output_dir / 'm200_stage2_posthoc_sweep_partial.json',
                {
                    'elapsed_seconds': time.perf_counter() - started,
                    'rows': all_rows,
                },
            )

    flat_rows = [flatten_row(row) for row in all_rows]
    baseline_candidates = [
        row for row in flat_rows
        if row['checkpoint'] == args.baseline_name
        and row['sweep_type'] == 'df_cap'
        and abs(float(row['max_df_ratio']) - 0.12) < 1.0e-8
    ]
    if baseline_candidates:
        baseline_flat = baseline_candidates[0]
    else:
        baseline_flat = {
            'accumulator_entries': baseline_eval_diag.get('accumulator_entries', 0.0),
            'postings_touched': baseline_eval_diag.get('postings_touched', 0.0),
            'positive_vs_negative_margin': None,
        }
    baseline_doc_util = per_checkpoint_doc_util.get(args.baseline_name) or {}

    iso_cost_rows = []
    best_retrieval_rows = []
    for checkpoint_name, _checkpoint_path in specs:
        rows = [row for row in flat_rows if row['checkpoint'] == checkpoint_name]
        if not rows:
            continue
        target_postings = float(baseline_flat['postings_touched'])
        target_accum = float(baseline_flat['accumulator_entries'])
        iso = min(
            rows,
            key=lambda row: (
                abs(float(row['postings_touched']) - target_postings)
                / max(1.0, target_postings)
                + abs(float(row['accumulator_entries']) - target_accum)
                / max(1.0, target_accum)
            ),
        )
        best = max(
            rows,
            key=lambda row: (
                float(row['bm25_sae_mrr@20']),
                float(row['bm25_sae_r@100']),
                float(row['sae_query_hit@1000']),
            ),
        )
        doc_util = per_checkpoint_doc_util[checkpoint_name]
        iso_cost_rows.append({
            'flat': iso,
            'hard_gate': hard_gate(
                iso,
                baseline_flat=baseline_flat,
                doc_util=doc_util,
                baseline_doc_util=baseline_doc_util,
            ) if baseline_doc_util else {},
        })
        best_retrieval_rows.append({
            'flat': best,
            'hard_gate': hard_gate(
                best,
                baseline_flat=baseline_flat,
                doc_util=doc_util,
                baseline_doc_util=baseline_doc_util,
            ) if baseline_doc_util else {},
        })

    payload = {
        'baseline_eval_diagnostics': baseline_eval_diag,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'doc_utilization': per_checkpoint_doc_util,
        'elapsed_seconds': time.perf_counter() - started,
        'flat_rows': flat_rows,
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'rows': all_rows,
        'summary': {
            'baseline_flat': baseline_flat,
            'best_retrieval_rows': best_retrieval_rows,
            'iso_cost_rows': iso_cost_rows,
        },
    }
    write_json(args.output_dir / 'm200_stage2_posthoc_sweep.json', payload)
    (args.output_dir / 'm200_stage2_posthoc_sweep.md').write_text(
        build_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'output_dir': str(args.output_dir),
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
