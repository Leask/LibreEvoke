#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    sparse_df_counter,
)
from research_sae_m160_latent_bm25_audit import (
    DEFAULT_CHECKPOINT,
    feature_count_from_checkpoint,
    feature_count_from_vectors,
    high_df_allowed,
)
from research_sae_m160_latent_bm25_component_ablation import (
    dense_idf,
    filtered_vector,
    top_contributions,
    vector_length,
    vector_map,
)


DEFAULT_CORPUS_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1/'
    'all-test/trec-covid',
)
DEFAULT_RANKINGS = Path(
    '/home/huoju/leask/runs/bm25-latent-plan-experiments-v1/'
    'stage13_lt/b2_recall020_broad_step12000/trec-covid/'
    'm160_latent_bm25_rankings.jsonl',
)
DEFAULT_SURFACE = Path(
    '/home/huoju/leask/runs/_macro_reports/'
    'fixed_b2_trec_crossing_audit_20260617/'
    'fixed_b2_trec_crossing_surface.jsonl',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/_macro_reports/'
    'fixed_b2_trec_crossing_atom_features_20260617',
)

SUPPORT_SOURCES = (
    'baseline_bm25',
    'sparse_dot',
    'latent_bm25_raw_head_prune_0p01',
    'bm25_sparse_dot_score_fusion',
    'bm25_latent_bm25_raw_head_prune_0p01_score_fusion',
)
BASELINE_SOURCE = 'bm25_sparse_dot_score_fusion'
POLICY_SOURCE = 'bm25_latent_bm25_raw_head_prune_0p01_score_fusion'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Enrich fixed-b2 TREC-COVID crossing rows with sparse/latent atom '
            'contribution features for positive-anchor and crossing-veto rules.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--rankings', type=Path, default=DEFAULT_RANKINGS)
    parser.add_argument('--surface', type=Path, default=DEFAULT_SURFACE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--score-scale', type=float, default=20.0)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--head-prune-frac', type=float, default=0.01)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument(
        '--bm25-length-mode',
        choices=['l0', 'sum'],
        default='sum',
    )
    parser.add_argument('--top-atoms', type=int, default=8)
    parser.add_argument(
        '--max-surface-rows',
        type=int,
        default=0,
        help='Optional debug cap. 0 processes all rows.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m160_b2_crossing_atom_features] {message}', flush=True)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def load_surface(path: Path, *, max_rows: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


def load_rankings(path: Path) -> dict[str, dict[str, Any]]:
    by_query: dict[str, dict[str, Any]] = {}
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            by_query[str(row['query_id'])] = row
    return by_query


def rank_map(row: dict[str, Any], source: str) -> dict[str, int]:
    if source not in row:
        return {}
    return {
        str(doc_id): rank
        for rank, (doc_id, _score) in enumerate(row[source], start=1)
    }


def score_map(row: dict[str, Any], source: str) -> dict[str, float]:
    if source not in row:
        return {}
    return {str(doc_id): float(score) for doc_id, score in row[source]}


def df_rank_maps(df: Counter[int]) -> tuple[dict[int, int], dict[int, float]]:
    atoms = sorted(df, key=lambda atom: (-int(df[atom]), int(atom)))
    total = max(1, len(atoms))
    rank = {int(atom): index for index, atom in enumerate(atoms, start=1)}
    percentile = {atom: value / total for atom, value in rank.items()}
    return rank, percentile


def df_band(percentile: float | None) -> str:
    if percentile is None:
        return 'missing'
    if percentile <= 0.001:
        return 'head_0p1'
    if percentile <= 0.01:
        return 'head_1'
    if percentile <= 0.10:
        return 'mid_high'
    if percentile <= 0.50:
        return 'mid'
    return 'tail'


def entropy(weights: Sequence[float]) -> float:
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    value = 0.0
    for weight in weights:
        if weight <= 0.0:
            continue
        p = weight / total
        value -= p * math.log(max(p, 1.0e-12))
    return value


def annotate_atoms(
    rows: list[dict[str, Any]],
    *,
    df: Counter[int],
    idf: torch.Tensor,
    doc_count: int,
    df_rank: dict[int, int],
    df_percentile: dict[int, float],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        atom = int(row['atom'])
        percentile = df_percentile.get(atom)
        payload = dict(row)
        payload['df_rank'] = df_rank.get(atom)
        payload['df_percentile'] = percentile
        payload['df_band'] = df_band(percentile)
        payload['df_ratio'] = int(df.get(atom, 0)) / max(1, doc_count)
        payload['idf'] = float(idf[atom]) if 0 <= atom < int(idf.numel()) else 0.0
        out.append(payload)
    return out


def contribution_summary(
    rows: list[dict[str, Any]],
    *,
    df_percentile: dict[int, float],
    policy_allowed: set[int],
) -> dict[str, Any]:
    weights = [abs(float(row['contribution'])) for row in rows]
    total_abs = sum(weights)
    signed_total = sum(float(row['contribution']) for row in rows)
    band_abs: defaultdict[str, float] = defaultdict(float)
    pruned_abs = 0.0
    for row, weight in zip(rows, weights):
        atom = int(row['atom'])
        band_abs[df_band(df_percentile.get(atom))] += weight
        if atom not in policy_allowed:
            pruned_abs += weight

    sorted_weights = sorted(weights, reverse=True)
    top1 = sorted_weights[0] if sorted_weights else 0.0
    top3 = sum(sorted_weights[:3])
    return {
        'shared_atom_count': len(rows),
        'signed_contribution': signed_total,
        'abs_contribution': total_abs,
        'top1_abs_share': top1 / total_abs if total_abs > 0.0 else 0.0,
        'top3_abs_share': top3 / total_abs if total_abs > 0.0 else 0.0,
        'contribution_entropy': entropy(weights),
        'head_0p1_abs_share': band_abs['head_0p1'] / total_abs if total_abs > 0.0 else 0.0,
        'head_1_abs_share': (
            (band_abs['head_0p1'] + band_abs['head_1']) / total_abs
            if total_abs > 0.0
            else 0.0
        ),
        'mid_high_abs_share': band_abs['mid_high'] / total_abs if total_abs > 0.0 else 0.0,
        'mid_abs_share': band_abs['mid'] / total_abs if total_abs > 0.0 else 0.0,
        'tail_abs_share': band_abs['tail'] / total_abs if total_abs > 0.0 else 0.0,
        'pruned_abs_share': pruned_abs / total_abs if total_abs > 0.0 else 0.0,
    }


def vector_mass_summary(
    vector: Any,
    *,
    df_percentile: dict[int, float],
    policy_allowed: set[int],
) -> dict[str, Any]:
    values = vector_map(vector, allowed=None)
    weights = {atom: abs(value) for atom, value in values.items()}
    total_abs = sum(weights.values())
    band_abs: defaultdict[str, float] = defaultdict(float)
    pruned_abs = 0.0
    for atom, weight in weights.items():
        band_abs[df_band(df_percentile.get(atom))] += weight
        if atom not in policy_allowed:
            pruned_abs += weight
    return {
        'atom_count': len(weights),
        'abs_mass': total_abs,
        'head_0p1_mass_share': band_abs['head_0p1'] / total_abs if total_abs > 0.0 else 0.0,
        'head_1_mass_share': (
            (band_abs['head_0p1'] + band_abs['head_1']) / total_abs
            if total_abs > 0.0
            else 0.0
        ),
        'mid_high_mass_share': band_abs['mid_high'] / total_abs if total_abs > 0.0 else 0.0,
        'mid_mass_share': band_abs['mid'] / total_abs if total_abs > 0.0 else 0.0,
        'tail_mass_share': band_abs['tail'] / total_abs if total_abs > 0.0 else 0.0,
        'pruned_mass_share': pruned_abs / total_abs if total_abs > 0.0 else 0.0,
    }


def doc_atom_payload(
    *,
    query_vector: Any,
    doc_vector: Any,
    idf: torch.Tensor,
    df: Counter[int],
    doc_count: int,
    policy_allowed: set[int],
    df_rank: dict[int, int],
    df_percentile: dict[int, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    sparse_rows = top_contributions(
        query_vector=query_vector,
        doc_vector=doc_vector,
        idf=idf,
        df=df,
        doc_count=doc_count,
        allowed=None,
        mode='sparse_dot',
        args=args,
        limit=256,
    )
    latent_full_rows = top_contributions(
        query_vector=query_vector,
        doc_vector=doc_vector,
        idf=idf,
        df=df,
        doc_count=doc_count,
        allowed=None,
        mode='full_bm25',
        args=args,
        limit=256,
    )
    latent_headprune_rows = top_contributions(
        query_vector=query_vector,
        doc_vector=doc_vector,
        idf=idf,
        df=df,
        doc_count=doc_count,
        allowed=policy_allowed,
        mode='full_bm25',
        args=args,
        limit=256,
    )
    _indices, doc_values = filtered_vector(doc_vector, allowed=None)
    return {
        'doc_latent_length': vector_length(
            doc_values,
            activation_transform='raw',
            mode=args.bm25_length_mode,
        ),
        'doc_mass': vector_mass_summary(
            doc_vector,
            df_percentile=df_percentile,
            policy_allowed=policy_allowed,
        ),
        'sparse_dot': {
            'summary': contribution_summary(
                sparse_rows,
                df_percentile=df_percentile,
                policy_allowed=policy_allowed,
            ),
            'top_atoms': annotate_atoms(
                sparse_rows[: args.top_atoms],
                df=df,
                idf=idf,
                doc_count=doc_count,
                df_rank=df_rank,
                df_percentile=df_percentile,
            ),
        },
        'latent_full_bm25': {
            'summary': contribution_summary(
                latent_full_rows,
                df_percentile=df_percentile,
                policy_allowed=policy_allowed,
            ),
            'top_atoms': annotate_atoms(
                latent_full_rows[: args.top_atoms],
                df=df,
                idf=idf,
                doc_count=doc_count,
                df_rank=df_rank,
                df_percentile=df_percentile,
            ),
        },
        'latent_headprune_bm25': {
            'summary': contribution_summary(
                latent_headprune_rows,
                df_percentile=df_percentile,
                policy_allowed=policy_allowed,
            ),
            'top_atoms': annotate_atoms(
                latent_headprune_rows[: args.top_atoms],
                df=df,
                idf=idf,
                doc_count=doc_count,
                df_rank=df_rank,
                df_percentile=df_percentile,
            ),
        },
    }


def support_payload(row: dict[str, Any], doc_id: str) -> dict[str, Any]:
    ranks = {source: rank_map(row, source).get(doc_id) for source in SUPPORT_SOURCES}
    scores = {source: score_map(row, source).get(doc_id) for source in SUPPORT_SOURCES}
    return {
        'ranks': ranks,
        'scores': scores,
        'multi_source_top50_count': sum(
            1
            for source in ('baseline_bm25', 'sparse_dot', 'latent_bm25_raw_head_prune_0p01')
            if ranks.get(source) is not None and int(ranks[source]) <= 50
        ),
        'latent_only_top20': (
            ranks.get('latent_bm25_raw_head_prune_0p01') is not None
            and int(ranks['latent_bm25_raw_head_prune_0p01']) <= 20
            and (ranks.get('baseline_bm25') is None or int(ranks['baseline_bm25']) > 50)
            and (ranks.get('sparse_dot') is None or int(ranks['sparse_dot']) > 50)
        ),
    }


def qrel_grade(qrels: dict[str, dict[str, float]], query_id: str, doc_id: str) -> float | None:
    grade = qrels.get(query_id, {}).get(doc_id)
    if grade is None:
        return None
    return float(grade)


def qrel_status(grade: float | None) -> str:
    if grade is None:
        return 'unjudged'
    if grade <= 0.0:
        return 'judged_zero'
    if grade >= 2.0:
        return 'qrel_grade2'
    return 'qrel_grade1'


def ranked_ids(row: dict[str, Any], source: str) -> list[str]:
    if source not in row:
        return []
    return [str(doc_id) for doc_id, _score in row[source]]


def delta_summary(old_payload: dict[str, Any], new_payload: dict[str, Any]) -> dict[str, Any]:
    old_latent = old_payload['latent_headprune_bm25']['summary']
    new_latent = new_payload['latent_headprune_bm25']['summary']
    old_support = old_payload['support']['ranks']
    new_support = new_payload['support']['ranks']
    return {
        'new_minus_old_latent_abs_contribution': (
            new_latent['abs_contribution'] - old_latent['abs_contribution']
        ),
        'new_minus_old_latent_signed_contribution': (
            new_latent['signed_contribution'] - old_latent['signed_contribution']
        ),
        'new_minus_old_head_1_abs_share': (
            new_latent['head_1_abs_share'] - old_latent['head_1_abs_share']
        ),
        'new_minus_old_mid_abs_share': (
            new_latent['mid_abs_share'] - old_latent['mid_abs_share']
        ),
        'new_minus_old_tail_abs_share': (
            new_latent['tail_abs_share'] - old_latent['tail_abs_share']
        ),
        'new_minus_old_entropy': (
            new_latent['contribution_entropy'] - old_latent['contribution_entropy']
        ),
        'new_minus_old_multi_source_top50_count': (
            new_payload['support']['multi_source_top50_count']
            - old_payload['support']['multi_source_top50_count']
        ),
        'old_sparse_rank': old_support.get('sparse_dot'),
        'new_sparse_rank': new_support.get('sparse_dot'),
        'old_bm25_rank': old_support.get('baseline_bm25'),
        'new_bm25_rank': new_support.get('baseline_bm25'),
        'old_latent_rank': old_support.get('latent_bm25_raw_head_prune_0p01'),
        'new_latent_rank': new_support.get('latent_bm25_raw_head_prune_0p01'),
    }


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        '# Fixed-B2 TREC Crossing Atom Features',
        '',
        f"- `status`: `{payload['status']}`",
        f"- `processed_rows`: `{payload['processed_rows']}`",
        f"- `missing_query_rows`: `{payload['missing_query_rows']}`",
        f"- `missing_doc_rows`: `{payload['missing_doc_rows']}`",
        '',
        '## Config',
        '',
        '```json',
        json.dumps(payload['config'], indent=2, sort_keys=True),
        '```',
        '',
        '## DF Bands',
        '',
        '```json',
        json.dumps(payload['df_bands'], indent=2, sort_keys=True),
        '```',
    ]
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log('loading crossing surface')
    surface_rows = load_surface(args.surface, max_rows=args.max_surface_rows)
    log(f'loaded surface rows={len(surface_rows)}')

    log('loading ranking rows')
    rankings_by_query = load_rankings(args.rankings)

    log('loading corpus rows')
    docs = read_jsonl(args.corpus_root / 'documents.jsonl')
    queries = read_jsonl(args.corpus_root / 'queries.jsonl')
    qrels = load_json(args.corpus_root / 'quality_qrels.json')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(docs)
    query_ids, _query_texts, query_embeddings, _relevant = load_queries(queries, qrels)
    doc_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    query_index = {query_id: index for index, query_id in enumerate(query_ids)}

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    device = torch.device(args.device)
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
    df_rank, df_percentile = df_rank_maps(doc_df)
    policy_allowed, pruned_atoms = high_df_allowed(
        df=doc_df,
        feature_count=feature_count,
        prune_frac=args.head_prune_frac,
    )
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

    payload_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def payload_for(query_id: str, doc_id: str, ranking_row: dict[str, Any]) -> dict[str, Any] | None:
        cache_key = (query_id, doc_id)
        cached = payload_cache.get(cache_key)
        if cached is not None:
            return cached
        query_offset = query_index.get(query_id)
        doc_offset = doc_index.get(doc_id)
        if query_offset is None or doc_offset is None:
            return None
        payload = doc_atom_payload(
            query_vector=query_vectors[query_offset],
            doc_vector=doc_vectors[doc_offset],
            idf=idf,
            df=doc_df,
            doc_count=len(doc_vectors),
            policy_allowed=policy_allowed,
            df_rank=df_rank,
            df_percentile=df_percentile,
            args=args,
        )
        payload['support'] = support_payload(ranking_row, doc_id)
        payload_cache[cache_key] = payload
        return payload

    anchor_output_path = args.output_dir / 'fixed_b2_trec_anchor_candidate_atom_features.jsonl'
    anchor_rows = 0
    anchor_missing_doc_rows = 0
    with anchor_output_path.open('w', encoding='utf-8') as handle:
        for query_id, ranking_row in sorted(rankings_by_query.items()):
            baseline = ranked_ids(ranking_row, BASELINE_SOURCE)[:100]
            policy = ranked_ids(ranking_row, POLICY_SOURCE)[:100]
            candidates: list[str] = []
            seen: set[str] = set()
            for doc_id in baseline + policy:
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                candidates.append(doc_id)
            baseline_ranks = {doc_id: index for index, doc_id in enumerate(baseline, start=1)}
            policy_ranks = {doc_id: index for index, doc_id in enumerate(policy, start=1)}
            for doc_id in candidates:
                payload = payload_for(query_id, doc_id, ranking_row)
                if payload is None:
                    anchor_missing_doc_rows += 1
                    continue
                grade = qrel_grade(qrels, query_id, doc_id)
                row = {
                    'query_id': query_id,
                    'doc_id': doc_id,
                    'baseline_rank': baseline_ranks.get(doc_id),
                    'policy_rank': policy_ranks.get(doc_id),
                    'in_baseline_top100': doc_id in baseline_ranks,
                    'in_policy_top100': doc_id in policy_ranks,
                    'qrel_grade': grade,
                    'qrel_status': qrel_status(grade),
                    'is_qrel_positive': grade is not None and grade > 0.0,
                    'atom_features': payload,
                }
                handle.write(json.dumps(row, sort_keys=True) + '\n')
                anchor_rows += 1

    output_path = args.output_dir / 'fixed_b2_trec_crossing_surface_atom_features.jsonl'
    processed = 0
    missing_query_rows = 0
    missing_doc_rows = 0
    with output_path.open('w', encoding='utf-8') as handle:
        for row in surface_rows:
            query_id = str(row['query_id'])
            old_doc_id = str(row['old_doc_id'])
            new_doc_id = str(row['new_doc_id'])
            ranking_row = rankings_by_query.get(query_id)
            if ranking_row is None or query_id not in query_index:
                missing_query_rows += 1
                continue
            old_payload = payload_for(query_id, old_doc_id, ranking_row)
            new_payload = payload_for(query_id, new_doc_id, ranking_row)
            if old_payload is None or new_payload is None:
                missing_doc_rows += 1
                continue
            row['atom_features'] = {
                'status': 'ready',
                'query_mass': vector_mass_summary(
                    query_vectors[query_index[query_id]],
                    df_percentile=df_percentile,
                    policy_allowed=policy_allowed,
                ),
                'old_doc': old_payload,
                'new_doc': new_payload,
                'delta_new_minus_old': delta_summary(old_payload, new_payload),
            }
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            processed += 1
            if processed % 1000 == 0:
                log(f'processed rows={processed}')

    summary = {
        'version': 1,
        'status': 'ready',
        'processed_rows': processed,
        'missing_query_rows': missing_query_rows,
        'missing_doc_rows': missing_doc_rows,
        'anchor_candidate_rows': anchor_rows,
        'anchor_missing_doc_rows': anchor_missing_doc_rows,
        'config': {
            'corpus_root': str(args.corpus_root),
            'checkpoint': str(args.checkpoint),
            'rankings': str(args.rankings),
            'surface': str(args.surface),
            'output_path': str(output_path),
            'anchor_output_path': str(anchor_output_path),
            'doc_active_k': args.doc_active_k,
            'query_active_k': args.query_active_k,
            'max_df_ratio': args.max_df_ratio,
            'head_prune_frac': args.head_prune_frac,
            'top_atoms': args.top_atoms,
            'max_surface_rows': args.max_surface_rows,
        },
        'df_bands': {
            'live_atoms': len(doc_df),
            'doc_count': len(doc_vectors),
            'pruned_atom_count': len(pruned_atoms),
            'head_0p1_definition': 'df-rank percentile <= 0.001',
            'head_1_definition': '0.001 < df-rank percentile <= 0.01',
            'mid_high_definition': '0.01 < df-rank percentile <= 0.10',
            'mid_definition': '0.10 < df-rank percentile <= 0.50',
            'tail_definition': 'df-rank percentile > 0.50',
        },
    }
    json_path = args.output_dir / 'fixed_b2_trec_crossing_atom_features_summary.json'
    md_path = args.output_dir / 'fixed_b2_trec_crossing_atom_features_summary.md'
    write_json(json_path, summary)
    md_path.write_text(render_summary(summary), encoding='utf-8')
    log(str(output_path))
    log(str(anchor_output_path))
    log(str(json_path))
    log(str(md_path))


if __name__ == '__main__':
    main()
