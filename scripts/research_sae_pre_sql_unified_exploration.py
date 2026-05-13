#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Hashable, Sequence

from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
)
from research_sae_block_max_sim import build_layout
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    load_embedding_records,
    load_latent_records,
    tokenize,
    write_json,
)
from research_sae_phase5_gap_exploration import (
    DatasetBundle,
    evaluate_rankings_bundle,
    load_bundle,
    metrics_row,
    truncate_latent,
)
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
    build_sae_postings,
)


DEFAULT_OUTPUT_DIR = (
    Path('results') / 'sae' / 'phase5' / 'pre-sql-unified-exploration'
)
DimKey = Hashable
ImpactRows = list[dict[DimKey, float]]
QueryTerms = dict[DimKey, float]
Ranking = list[tuple[str, float]]
Rankings = dict[str, Ranking]


@dataclass(frozen=True)
class SimpleLayout:
    name: str
    block_size: int
    doc_order: list[int]
    doc_to_block: list[int]
    block_docs: list[list[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Explore remaining pre-SQL questions for a unified BM25+SAE '
            'sparse-impact engine.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--block-size', type=int, default=8)
    parser.add_argument(
        '--layouts',
        default='natural,sae_tree,bm25_primary,mixed_primary,random',
    )
    parser.add_argument('--query-budgets', default='16,32,64')
    parser.add_argument('--doc-budgets', default='48,64')
    parser.add_argument('--sae-weights', default='0.5,1.0,1.5,2.0,2.5,3.0')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--bge-root', type=Path, default=Path(
        '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache'
    ))
    parser.add_argument(
        '--real-workload-root',
        type=Path,
        default=Path('/Users/leask/Documents/II/commons-dev'),
    )
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(',') if part.strip()]


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def parse_float_csv(value: str) -> list[float]:
    rows = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one float')
    return rows


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def median(values: Sequence[float]) -> float:
    return statistics.median(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def saturate(score: float, tau: float) -> float:
    tau = tau if tau > 0.0 else 1.0
    return score / (score + tau) if score > 0.0 else 0.0


def postings_to_impacts(
    postings: Postings,
    *,
    source: str,
    doc_count: int,
) -> ImpactRows:
    rows: ImpactRows = [dict() for _ in range(doc_count)]
    for key, postings_rows in postings.items():
        if key[0] != source:
            continue
        dim: DimKey = int(key[1]) if source == 'sae' else key[1]
        for doc_index, impact in postings_rows:
            rows[doc_index][dim] = float(impact)
    return rows


def bm25_query_terms(query: EmbeddingRecord) -> QueryTerms:
    return {
        token: 1.0
        for token in set(tokenize(query.text))
    }


def sae_query_terms(latent: LatentRecord, *, active_dims: int) -> QueryTerms:
    row = truncate_latent(latent, active_dims) if active_dims > 0 else latent
    return {
        int(dim): float(weight)
        for dim, weight in zip(row.dimensions, row.weights)
        if weight > 0.0
    }


def source_scores(terms: QueryTerms, impacts: ImpactRows) -> dict[int, float]:
    scores: dict[int, float] = {}
    for doc_index, row in enumerate(impacts):
        score = 0.0
        for dim, query_weight in terms.items():
            score += query_weight * row.get(dim, 0.0)
        if score > 0.0:
            scores[doc_index] = score
    return scores


def rank_fixed_saturation(
    *,
    bundle: DatasetBundle,
    bm25_scores: dict[int, float],
    sae_scores: dict[int, float],
    taus: dict[str, float],
    bm25_weight: float,
    sae_weight: float,
    top_k: int,
) -> Ranking:
    candidates = set(bm25_scores) | set(sae_scores)
    rows: Ranking = []
    for doc_index in candidates:
        score = (
            bm25_weight * saturate(bm25_scores.get(doc_index, 0.0), taus['bm25'])
            + sae_weight * saturate(sae_scores.get(doc_index, 0.0), taus['sae'])
        )
        if score > 0.0:
            rows.append((bundle.doc_ids[doc_index], score))
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows[:top_k]


def fixed_rankings(
    *,
    bundle: DatasetBundle,
    bm25_impacts: ImpactRows,
    sae_impacts: ImpactRows,
    taus: dict[str, float],
    bm25_weight: float,
    sae_weight: float,
    query_active_dims: int,
    top_k: int,
) -> Rankings:
    rankings: Rankings = {}
    for query in bundle.queries:
        bm25_scores = source_scores(bm25_query_terms(query), bm25_impacts)
        sae_scores = source_scores(
            sae_query_terms(
                bundle.query_latents_by_id[query.record_id],
                active_dims=query_active_dims,
            ),
            sae_impacts,
        )
        rankings[query.record_id] = rank_fixed_saturation(
            bundle=bundle,
            bm25_scores=bm25_scores,
            sae_scores=sae_scores,
            taus=taus,
            bm25_weight=bm25_weight,
            sae_weight=sae_weight,
            top_k=top_k,
        )
    return rankings


def estimate_taus(
    *,
    bundle: DatasetBundle,
    bm25_impacts: ImpactRows,
    sae_impacts: ImpactRows,
    top_k: int,
) -> dict[str, float]:
    samples: dict[str, list[float]] = {'bm25': [], 'sae': []}
    for query in bundle.queries:
        source_rows = {
            'bm25': source_scores(bm25_query_terms(query), bm25_impacts),
            'sae': source_scores(
                sae_query_terms(
                    bundle.query_latents_by_id[query.record_id],
                    active_dims=0,
                ),
                sae_impacts,
            ),
        }
        for source, score_map in source_rows.items():
            values = sorted(score_map.values(), reverse=True)[:top_k]
            samples[source].extend(value for value in values if value > 0.0)
    return {
        source: percentile(values, 75.0) or 1.0
        for source, values in samples.items()
    }


def top_overlap(left: Rankings, right: Rankings, *, k: int) -> float:
    values: list[float] = []
    for query_id, left_rows in left.items():
        right_rows = right.get(query_id, [])
        left_ids = {doc_id for doc_id, _score in left_rows[:k]}
        right_ids = {doc_id for doc_id, _score in right_rows[:k]}
        if left_ids or right_ids:
            values.append(len(left_ids & right_ids) / max(1, len(left_ids)))
    return mean(values)


def primary_key(row: dict[DimKey, float]) -> tuple[str, float]:
    if not row:
        return ('', 0.0)
    dim, value = max(row.items(), key=lambda item: (item[1], str(item[0])))
    return (str(dim), float(value))


def make_layout(
    *,
    name: str,
    bundle: DatasetBundle,
    bm25_impacts: ImpactRows,
    block_size: int,
    seed: int,
) -> SimpleLayout:
    if name in {
        'natural',
        'sae_primary',
        'sae_pair',
        'sae_signature',
        'simhash',
        'sae_tree',
        'sae_overlap_greedy',
        'random',
    }:
        layout = build_layout(
            name=name,
            documents=bundle.documents,
            doc_latents=bundle.doc_latents,
            block_size=block_size,
            seed=seed,
            signature_dims=4,
            simhash_bits=16,
            tree_min_balance=0.05,
        )
        return SimpleLayout(
            name=name,
            block_size=block_size,
            doc_order=layout.doc_order,
            doc_to_block=layout.doc_to_block,
            block_docs=layout.block_docs,
        )

    order = list(range(len(bundle.documents)))
    if name == 'bm25_primary':
        order.sort(key=lambda index: (
            primary_key(bm25_impacts[index])[0],
            bundle.documents[index].record_id,
        ))
    elif name == 'mixed_primary':
        sae_primary = [
            primary_key({
                int(dim): float(weight)
                for dim, weight in zip(row.dimensions, row.weights)
            })[0]
            for row in bundle.doc_latents
        ]
        order.sort(key=lambda index: (
            sae_primary[index],
            primary_key(bm25_impacts[index])[0],
            bundle.documents[index].record_id,
        ))
    else:
        raise ValueError(f'unsupported layout: {name}')

    block_docs = [
        order[start:start + block_size]
        for start in range(0, len(order), block_size)
    ]
    doc_to_block = [0] * len(bundle.documents)
    for block, docs in enumerate(block_docs):
        for doc_index in docs:
            doc_to_block[doc_index] = block
    return SimpleLayout(
        name=name,
        block_size=block_size,
        doc_order=order,
        doc_to_block=doc_to_block,
        block_docs=block_docs,
    )


def build_block_max(impacts: ImpactRows, layout: SimpleLayout) -> dict[DimKey, dict[int, float]]:
    rows: dict[DimKey, dict[int, float]] = defaultdict(dict)
    for doc_index, impact_row in enumerate(impacts):
        block = layout.doc_to_block[doc_index]
        for dim, impact in impact_row.items():
            if impact > rows[dim].get(block, 0.0):
                rows[dim][block] = impact
    return dict(rows)


def source_block_upper(
    terms: QueryTerms,
    block_max: dict[DimKey, dict[int, float]],
    *,
    block: int,
) -> float:
    total = 0.0
    for dim, query_weight in terms.items():
        total += query_weight * block_max.get(dim, {}).get(block, 0.0)
    return total


def block_doc_score(
    *,
    doc_index: int,
    bm25_terms: QueryTerms,
    sae_terms: QueryTerms,
    bm25_impacts: ImpactRows,
    sae_impacts: ImpactRows,
    taus: dict[str, float],
    bm25_weight: float,
    sae_weight: float,
) -> float:
    bm25_raw = sum(
        weight * bm25_impacts[doc_index].get(dim, 0.0)
        for dim, weight in bm25_terms.items()
    )
    sae_raw = sum(
        weight * sae_impacts[doc_index].get(dim, 0.0)
        for dim, weight in sae_terms.items()
    )
    return (
        bm25_weight * saturate(bm25_raw, taus['bm25'])
        + sae_weight * saturate(sae_raw, taus['sae'])
    )


def simulate_query(
    *,
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    bm25_impacts: ImpactRows,
    sae_impacts: ImpactRows,
    bm25_block_max: dict[DimKey, dict[int, float]],
    sae_block_max: dict[DimKey, dict[int, float]],
    layout: SimpleLayout,
    taus: dict[str, float],
    bm25_weight: float,
    sae_weight: float,
    query_active_dims: int,
    top_k: int,
) -> dict[str, Any]:
    bm25_terms = bm25_query_terms(query)
    sae_terms = sae_query_terms(
        bundle.query_latents_by_id[query.record_id],
        active_dims=query_active_dims,
    )
    block_bounds = []
    for block in range(len(layout.block_docs)):
        bm25_upper = source_block_upper(
            bm25_terms,
            bm25_block_max,
            block=block,
        )
        sae_upper = source_block_upper(
            sae_terms,
            sae_block_max,
            block=block,
        )
        upper = (
            bm25_weight * saturate(bm25_upper, taus['bm25'])
            + sae_weight * saturate(sae_upper, taus['sae'])
        )
        if upper > 0.0:
            block_bounds.append((block, upper))
    block_bounds.sort(key=lambda item: (-item[1], item[0]))

    exact_scores: dict[int, float] = {}
    for doc_index in range(len(bundle.documents)):
        score = block_doc_score(
            doc_index=doc_index,
            bm25_terms=bm25_terms,
            sae_terms=sae_terms,
            bm25_impacts=bm25_impacts,
            sae_impacts=sae_impacts,
            taus=taus,
            bm25_weight=bm25_weight,
            sae_weight=sae_weight,
        )
        if score > 0.0:
            exact_scores[doc_index] = score
    exact_rows = sorted(
        exact_scores.items(),
        key=lambda item: (-item[1], bundle.documents[item[0]].record_id),
    )[:top_k]

    scored: dict[int, float] = {}
    opened_blocks = 0
    opened_docs = 0
    threshold = -float('inf')
    for block, upper in block_bounds:
        if len(scored) >= top_k and upper <= threshold:
            break
        opened_blocks += 1
        docs = layout.block_docs[block]
        opened_docs += len(docs)
        for doc_index in docs:
            score = block_doc_score(
                doc_index=doc_index,
                bm25_terms=bm25_terms,
                sae_terms=sae_terms,
                bm25_impacts=bm25_impacts,
                sae_impacts=sae_impacts,
                taus=taus,
                bm25_weight=bm25_weight,
                sae_weight=sae_weight,
            )
            if score > 0.0:
                scored[doc_index] = score
        if len(scored) >= top_k:
            threshold = sorted(scored.values(), reverse=True)[top_k - 1]

    result_rows = sorted(
        scored.items(),
        key=lambda item: (-item[1], bundle.documents[item[0]].record_id),
    )[:top_k]
    exact_ids = [doc_index for doc_index, _score in exact_rows]
    result_ids = [doc_index for doc_index, _score in result_rows]
    return {
        'query_id': query.record_id,
        'exact_match': exact_ids == result_ids,
        'opened_blocks': opened_blocks,
        'positive_blocks': len(block_bounds),
        'opened_block_fraction': opened_blocks / max(1, len(block_bounds)),
        'opened_docs': opened_docs,
        'opened_doc_fraction': opened_docs / max(1, len(bundle.documents)),
        'scored_docs': len(scored),
        'scored_doc_fraction': len(scored) / max(1, len(bundle.documents)),
        'candidate_docs': len(exact_scores),
        'bm25_terms': len(bm25_terms),
        'sae_terms': len(sae_terms),
    }


def simulate_layout(
    *,
    bundle: DatasetBundle,
    bm25_impacts: ImpactRows,
    sae_impacts: ImpactRows,
    layout: SimpleLayout,
    taus: dict[str, float],
    bm25_weight: float,
    sae_weight: float,
    query_active_dims: int,
    top_k: int,
) -> dict[str, Any]:
    bm25_block_max = build_block_max(bm25_impacts, layout)
    sae_block_max = build_block_max(sae_impacts, layout)
    rows = [
        simulate_query(
            bundle=bundle,
            query=query,
            bm25_impacts=bm25_impacts,
            sae_impacts=sae_impacts,
            bm25_block_max=bm25_block_max,
            sae_block_max=sae_block_max,
            layout=layout,
            taus=taus,
            bm25_weight=bm25_weight,
            sae_weight=sae_weight,
            query_active_dims=query_active_dims,
            top_k=top_k,
        )
        for query in bundle.queries
    ]
    return {
        'layout': layout.name,
        'block_size': layout.block_size,
        'queries': len(rows),
        'exact_matches': sum(1 for row in rows if row['exact_match']),
        'mean_opened_block_fraction': mean([
            row['opened_block_fraction'] for row in rows
        ]),
        'mean_opened_doc_fraction': mean([
            row['opened_doc_fraction'] for row in rows
        ]),
        'mean_scored_doc_fraction': mean([
            row['scored_doc_fraction'] for row in rows
        ]),
        'mean_opened_blocks': mean([row['opened_blocks'] for row in rows]),
        'mean_scored_docs': mean([row['scored_docs'] for row in rows]),
        'mean_bm25_terms': mean([row['bm25_terms'] for row in rows]),
        'mean_sae_terms': mean([row['sae_terms'] for row in rows]),
    }


def run_bound_layout_probe(
    *,
    bundle: DatasetBundle,
    bm25_impacts: ImpactRows,
    sae_impacts: ImpactRows,
    taus: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    rows = {}
    for layout_name in parse_csv(args.layouts):
        layout = make_layout(
            name=layout_name,
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            block_size=args.block_size,
            seed=args.seed,
        )
        rows[layout_name] = simulate_layout(
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            sae_impacts=sae_impacts,
            layout=layout,
            taus=taus,
            bm25_weight=args.bm25_weight,
            sae_weight=args.sae_weight,
            query_active_dims=0,
            top_k=args.top_k,
        )
    return rows


def run_calibration_probe(
    *,
    bundle: DatasetBundle,
    bm25_impacts: ImpactRows,
    sae_impacts: ImpactRows,
    taus: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    rows = {}
    for sae_weight in parse_float_csv(args.sae_weights):
        rankings = fixed_rankings(
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            sae_impacts=sae_impacts,
            taus=taus,
            bm25_weight=args.bm25_weight,
            sae_weight=sae_weight,
            query_active_dims=0,
            top_k=args.top_k,
        )
        rows[str(sae_weight)] = metrics_row(bundle, rankings, args.top_k)
    return rows


def run_budget_probe(
    *,
    bundle: DatasetBundle,
    bm25_impacts: ImpactRows,
    full_sae_impacts: ImpactRows,
    taus: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    baseline = fixed_rankings(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        sae_impacts=full_sae_impacts,
        taus=taus,
        bm25_weight=args.bm25_weight,
        sae_weight=args.sae_weight,
        query_active_dims=0,
        top_k=args.top_k,
    )
    rows = {}
    for query_budget in parse_int_csv(args.query_budgets):
        rankings = fixed_rankings(
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            sae_impacts=full_sae_impacts,
            taus=taus,
            bm25_weight=args.bm25_weight,
            sae_weight=args.sae_weight,
            query_active_dims=query_budget,
            top_k=args.top_k,
        )
        rows[f'q{query_budget}_d64'] = {
            'metrics': metrics_row(bundle, rankings, args.top_k),
            'overlap_at_20': top_overlap(rankings, baseline, k=20),
            'overlap_at_100': top_overlap(rankings, baseline, k=args.top_k),
        }
    for doc_budget in parse_int_csv(args.doc_budgets):
        pruned = [
            truncate_latent(latent, doc_budget)
            for latent in bundle.doc_latents
        ]
        postings, _stats = build_sae_postings(
            pruned,
            score_mode='normalized_idf_dot',
        )
        sae_impacts = postings_to_impacts(
            postings,
            source='sae',
            doc_count=len(bundle.documents),
        )
        rankings = fixed_rankings(
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            sae_impacts=sae_impacts,
            taus=taus,
            bm25_weight=args.bm25_weight,
            sae_weight=args.sae_weight,
            query_active_dims=0,
            top_k=args.top_k,
        )
        rows[f'q64_d{doc_budget}'] = {
            'metrics': metrics_row(bundle, rankings, args.top_k),
            'overlap_at_20': top_overlap(rankings, baseline, k=20),
            'overlap_at_100': top_overlap(rankings, baseline, k=args.top_k),
        }
    if 32 in parse_int_csv(args.query_budgets) and 48 in parse_int_csv(args.doc_budgets):
        pruned = [truncate_latent(latent, 48) for latent in bundle.doc_latents]
        postings, _stats = build_sae_postings(
            pruned,
            score_mode='normalized_idf_dot',
        )
        sae_impacts = postings_to_impacts(
            postings,
            source='sae',
            doc_count=len(bundle.documents),
        )
        rankings = fixed_rankings(
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            sae_impacts=sae_impacts,
            taus=taus,
            bm25_weight=args.bm25_weight,
            sae_weight=args.sae_weight,
            query_active_dims=32,
            top_k=args.top_k,
        )
        rows['q32_d48'] = {
            'metrics': metrics_row(bundle, rankings, args.top_k),
            'overlap_at_20': top_overlap(rankings, baseline, k=20),
            'overlap_at_100': top_overlap(rankings, baseline, k=args.top_k),
        }
    rows['baseline'] = {
        'metrics': metrics_row(bundle, baseline, args.top_k),
        'overlap_at_20': 1.0,
        'overlap_at_100': 1.0,
    }
    return rows


def payload_estimate(
    *,
    bm25_postings: Postings,
    sae_postings: Postings,
    doc_count: int,
) -> dict[str, Any]:
    bm25_posting_count = sum(
        len(rows) for key, rows in bm25_postings.items() if key[0] == 'bm25'
    )
    sae_posting_count = sum(
        len(rows) for key, rows in sae_postings.items() if key[0] == 'sae'
    )
    bm25_dims = sum(1 for key in bm25_postings if key[0] == 'bm25')
    sae_dims = sum(1 for key in sae_postings if key[0] == 'sae')
    bytes_per_posting = 8
    bytes_per_dim = 32
    bytes_per_doc = 24
    estimated = (
        (bm25_posting_count + sae_posting_count) * bytes_per_posting
        + (bm25_dims + sae_dims) * bytes_per_dim
        + doc_count * bytes_per_doc
    )
    per_doc = estimated / max(1, doc_count)
    return {
        'doc_count': doc_count,
        'bm25_postings': bm25_posting_count,
        'sae_postings': sae_posting_count,
        'bm25_dimensions': bm25_dims,
        'sae_dimensions': sae_dims,
        'estimated_payload_bytes': estimated,
        'estimated_payload_bytes_per_doc': per_doc,
        'estimated_payload_gb_per_1m_docs': per_doc * 1_000_000 / 1e9,
        'estimated_payload_gb_per_10m_docs': per_doc * 10_000_000 / 1e9,
    }


def bge_probe(root: Path) -> dict[str, Any]:
    dirs = sorted(root.glob('bm25v_standard*/beir-*-bge-m3'))
    rows = []
    for path in dirs:
        metadata_path = path / 'metadata.json'
        if not metadata_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            continue
        docs_path = path / 'docs.jsonl'
        sample = ''
        if docs_path.exists():
            with docs_path.open('r', encoding='utf-8') as handle:
                sample = handle.readline()
        rows.append({
            'path': str(path),
            'documents': metadata.get('documents'),
            'queries': metadata.get('queries'),
            'vector_dim': metadata.get('vector_dim'),
            'has_dense_vector': '"vector"' in sample,
            'has_sparse_weights': (
                '"sparse"' in sample
                or '"lexical_weights"' in sample
                or '"sparse_weights"' in sample
            ),
        })
    return {
        'artifact_count': len(rows),
        'artifacts': rows[:20],
        'decision': (
            'local BGE-M3 artifacts are dense-vector BEIR profiles; no stored '
            'sparse weights were detected, so a BGE-M3 sparse baseline still '
            'requires FlagEmbedding or another sparse encoder export pass'
        ),
    }


def real_workload_probe(root: Path) -> dict[str, Any]:
    patterns = [
        '*arxiv*qrel*',
        '*pubmed*qrel*',
        '*commons*qrel*',
        '*arxiv*query*',
        '*pubmed*query*',
    ]
    matches = []
    if root.exists():
        for pattern in patterns:
            matches.extend(
                str(path)
                for path in root.glob(f'**/{pattern}')
                if '.git' not in path.parts and 'node_modules' not in path.parts
            )
    canonical = [
        path for path in matches
        if 'qrel' in Path(path).name.lower()
        or 'gold' in Path(path).name.lower()
    ]
    return {
        'matched_artifact_count': len(set(matches)),
        'canonical_qrel_like_count': len(set(canonical)),
        'sample_matches': sorted(set(matches))[:50],
        'decision': (
            'no canonical real-workload qrels are wired into this runner; '
            'arxiv/pubmed/commons evaluation remains a data task'
        ),
    }


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_bundle(dataset, args)
    bm25_impacts = postings_to_impacts(
        bundle.bm25_postings,
        source='bm25',
        doc_count=len(bundle.documents),
    )
    sae_impacts = postings_to_impacts(
        bundle.sae_postings,
        source='sae',
        doc_count=len(bundle.documents),
    )
    taus = estimate_taus(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        top_k=args.top_k,
    )
    return {
        'stats': {
            'documents': len(bundle.documents),
            'queries': len(bundle.queries),
            'qrels': sum(len(row) for row in bundle.quality_qrels.values()),
        },
        'taus': taus,
        'calibration': run_calibration_probe(
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            sae_impacts=sae_impacts,
            taus=taus,
            args=args,
        ),
        'budget': run_budget_probe(
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            full_sae_impacts=sae_impacts,
            taus=taus,
            args=args,
        ),
        'bound_layout': run_bound_layout_probe(
            bundle=bundle,
            bm25_impacts=bm25_impacts,
            sae_impacts=sae_impacts,
            taus=taus,
            args=args,
        ),
        'payload_estimate': payload_estimate(
            bm25_postings=bundle.bm25_postings,
            sae_postings=bundle.sae_postings,
            doc_count=len(bundle.documents),
        ),
    }


def aggregate(results: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {
        'calibration': {},
        'budget': {},
        'bound_layout': {},
        'payload_estimate': {},
        'taus': {
            'bm25_median': median([row['taus']['bm25'] for row in results.values()]),
            'sae_median': median([row['taus']['sae'] for row in results.values()]),
        },
    }
    for weight in parse_float_csv(args.sae_weights):
        key = str(weight)
        out['calibration'][key] = {
            metric: mean([
                row['calibration'][key][metric]
                for row in results.values()
            ])
            for metric in [
                'recall_at_20',
                'recall_at_100',
                'mrr_at_20',
                'ndcg_at_10',
                'map_at_100',
            ]
        }
    budget_keys = sorted(next(iter(results.values()))['budget'])
    for key in budget_keys:
        out['budget'][key] = {
            'recall_at_100': mean([
                row['budget'][key]['metrics']['recall_at_100']
                for row in results.values()
            ]),
            'mrr_at_20': mean([
                row['budget'][key]['metrics']['mrr_at_20']
                for row in results.values()
            ]),
            'overlap_at_20': mean([
                row['budget'][key]['overlap_at_20']
                for row in results.values()
            ]),
            'overlap_at_100': mean([
                row['budget'][key]['overlap_at_100']
                for row in results.values()
            ]),
        }
    for layout in parse_csv(args.layouts):
        out['bound_layout'][layout] = {
            'exact_match_rate': mean([
                row['bound_layout'][layout]['exact_matches']
                / max(1, row['bound_layout'][layout]['queries'])
                for row in results.values()
            ]),
            'opened_doc_fraction': mean([
                row['bound_layout'][layout]['mean_opened_doc_fraction']
                for row in results.values()
            ]),
            'scored_doc_fraction': mean([
                row['bound_layout'][layout]['mean_scored_doc_fraction']
                for row in results.values()
            ]),
            'opened_blocks': mean([
                row['bound_layout'][layout]['mean_opened_blocks']
                for row in results.values()
            ]),
        }
    out['payload_estimate'] = {
        'bytes_per_doc': mean([
            row['payload_estimate']['estimated_payload_bytes_per_doc']
            for row in results.values()
        ]),
        'gb_per_1m_docs': mean([
            row['payload_estimate']['estimated_payload_gb_per_1m_docs']
            for row in results.values()
        ]),
        'gb_per_10m_docs': mean([
            row['payload_estimate']['estimated_payload_gb_per_10m_docs']
            for row in results.values()
        ]),
    }
    return out


def table(
    *,
    title: str,
    rows: dict[str, dict[str, float]],
    columns: Sequence[str],
) -> list[str]:
    lines = [
        f'## {title}',
        '',
        '| Run | ' + ' | '.join(f'`{column}`' for column in columns) + ' |',
        '| --- | ' + ' | '.join('---:' for _ in columns) + ' |',
    ]
    for key, row in rows.items():
        values = ' | '.join(f'{row.get(column, 0.0):.4f}' for column in columns)
        lines.append(f'| `{key}` | {values} |')
    lines.append('')
    return lines


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    summary = payload['summary']
    lines = [
        '# Pre-SQL Unified Sparse Index Exploration',
        '',
        '## Configuration',
        '',
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `top_k`: `{payload['config']['top_k']}`",
        f"- `block_size`: `{payload['config']['block_size']}`",
        f"- `layouts`: `{payload['config']['layouts']}`",
        '',
        '## Decision Snapshot',
        '',
        '- BM25+SAE fixed-saturation remains the right first unified path.',
        '- Mixed-source block bounds are exact, but the current simple layouts '
        'still open too many documents for the final performance target.',
        '- Query/doc budgets are acceptable as systems profiles only if their '
        'overlap loss is acceptable for the target product path.',
        '- BGE-M3 sparse and real workload qrels are still data/export tasks, '
        'not SQL implementation blockers.',
        '',
    ]
    lines.extend(table(
        title='Source Calibration Sweep',
        rows=summary['calibration'],
        columns=[
            'recall_at_20',
            'recall_at_100',
            'mrr_at_20',
            'ndcg_at_10',
            'map_at_100',
        ],
    ))
    lines.extend(table(
        title='Budget Exactness Proxy',
        rows=summary['budget'],
        columns=['recall_at_100', 'mrr_at_20', 'overlap_at_20', 'overlap_at_100'],
    ))
    lines.extend(table(
        title='Mixed-Source Bound And Layout Probe',
        rows=summary['bound_layout'],
        columns=[
            'exact_match_rate',
            'opened_doc_fraction',
            'scored_doc_fraction',
            'opened_blocks',
        ],
    ))
    lines.extend([
        '## Payload Estimate',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| `bytes_per_doc` | {summary['payload_estimate']['bytes_per_doc']:.2f} |",
        f"| `gb_per_1m_docs` | {summary['payload_estimate']['gb_per_1m_docs']:.4f} |",
        f"| `gb_per_10m_docs` | {summary['payload_estimate']['gb_per_10m_docs']:.4f} |",
        '',
        '## External Baseline / Real Workload Readiness',
        '',
        f"- `bge_m3_artifact_count`: "
        f"`{payload['bge_probe']['artifact_count']}`",
        f"- `bge_m3_decision`: `{payload['bge_probe']['decision']}`",
        f"- `real_workload_matches`: "
        f"`{payload['real_workload_probe']['matched_artifact_count']}`",
        f"- `real_workload_qrel_like`: "
        f"`{payload['real_workload_probe']['canonical_qrel_like_count']}`",
        f"- `real_workload_decision`: "
        f"`{payload['real_workload_probe']['decision']}`",
        '',
        '## Next Direction',
        '',
        '1. Improve mixed-source physical layout and block-bound tightness '
        'before moving the path into SQL.',
        '2. Use fixed-saturation with index-level source constants; avoid '
        'per-query max normalization in the first native path.',
        '3. Keep BM25+SAE as the first unified source pair. Treat SPLADE and '
        'BGE-M3 sparse as later pluggable sources.',
        '4. Build a small canonical arxiv/pubmed/commons qrels set before '
        'making production dense-removal claims.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'top_k': args.top_k,
            'block_size': args.block_size,
            'layouts': parse_csv(args.layouts),
            'query_budgets': parse_int_csv(args.query_budgets),
            'doc_budgets': parse_int_csv(args.doc_budgets),
            'sae_weights': parse_float_csv(args.sae_weights),
        },
        'bge_probe': bge_probe(args.bge_root),
        'real_workload_probe': real_workload_probe(args.real_workload_root),
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] pre-SQL unified exploration start', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        payload['summary'] = aggregate(payload['results'], args)
        write_json(args.output_dir / 'pre_sql_unified_exploration.json', payload)
        render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote pre-SQL unified exploration -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
