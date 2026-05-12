#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib.util
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_append_bm25_dense_matrix import bm25_score_map
from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    evaluate_source,
    load_quality_qrels,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    l2_normalize,
    load_embedding_records,
    load_latent_records,
    records_to_matrix,
    tokenize,
    write_json,
)
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
    build_sae_postings,
)


DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'phase5' / 'gap-exploration'
ScoreMap = dict[int, float]
Ranking = list[tuple[str, float]]
Rankings = dict[str, Ranking]


@dataclass
class DatasetBundle:
    name: str
    documents: list[EmbeddingRecord]
    queries: list[EmbeddingRecord]
    doc_latents: list[LatentRecord]
    query_latents: list[LatentRecord]
    quality_qrels: dict[str, dict[str, float]]
    doc_ids: list[str]
    doc_matrix: np.ndarray
    query_vectors: dict[str, np.ndarray]
    query_latents_by_id: dict[str, LatentRecord]
    bm25_postings: Postings
    sae_postings: Postings
    bm25_stats: dict[str, Any]
    sae_stats: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run Phase 5 gap explorations for BM25+SAE research.',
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
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--dense-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    parser.add_argument(
        '--query-dim-budgets',
        default='4,8,12,16,32,64',
    )
    parser.add_argument('--doc-dim-budgets', default='16,32,48,64')
    return parser.parse_args()


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows or any(row <= 0 for row in rows):
        raise ValueError(f'invalid positive integer list: {value}')
    return rows


def truncate_latent(latent: LatentRecord, active_dims: int) -> LatentRecord:
    pairs = sorted(
        zip(latent.dimensions, latent.weights),
        key=lambda item: (-item[1], item[0]),
    )[:active_dims]
    pairs.sort(key=lambda item: item[0])
    dims = [dim for dim, _ in pairs]
    weights = [weight for _, weight in pairs]
    norm = math.sqrt(sum(weight * weight for weight in weights))
    return LatentRecord(
        record_id=latent.record_id,
        dimensions=dims,
        weights=weights,
        norm=norm,
        metadata=latent.metadata,
    )


def import_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def load_bundle(dataset: str, args: argparse.Namespace) -> DatasetBundle:
    dataset_dir = args.data_root / dataset
    run_dir = dataset_dir / args.run_name
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(run_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(run_dir / 'query_latents.jsonl')
    quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    doc_matrix = l2_normalize(records_to_matrix(documents))
    query_matrix = l2_normalize(records_to_matrix(queries))
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    return DatasetBundle(
        name=dataset,
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        quality_qrels=quality_qrels,
        doc_ids=[record.record_id for record in documents],
        doc_matrix=doc_matrix,
        query_vectors={
            query.record_id: query_vector
            for query, query_vector in zip(queries, query_matrix)
        },
        query_latents_by_id={
            latent.record_id: latent
            for latent in query_latents
        },
        bm25_postings=bm25_postings,
        sae_postings=sae_postings,
        bm25_stats=bm25_stats,
        sae_stats=sae_stats,
    )


def sae_score_map(
    *,
    query_latent: LatentRecord,
    postings: Postings,
) -> ScoreMap:
    scores: ScoreMap = {}
    for dim, query_weight in zip(
        query_latent.dimensions,
        query_latent.weights,
    ):
        for doc_index, impact in postings.get(('sae', str(dim)), []):
            scores[doc_index] = (
                scores.get(doc_index, 0.0) + query_weight * impact
            )
    return scores


def dense_score_map(
    *,
    query_vector: np.ndarray,
    doc_matrix: np.ndarray,
) -> ScoreMap:
    scores = doc_matrix @ query_vector
    return {
        doc_index: float(score)
        for doc_index, score in enumerate(scores)
        if score > 0.0
    }


def rank_from_sources(
    *,
    doc_ids: Sequence[str],
    source_maps: dict[str, ScoreMap],
    weights: dict[str, float],
    mode: str,
    taus: dict[str, float] | None,
    top_k: int,
) -> Ranking:
    candidates: set[int] = set()
    for scores in source_maps.values():
        candidates.update(scores)

    max_scores = {
        source: max(scores.values(), default=0.0)
        for source, scores in source_maps.items()
    }
    rows: Ranking = []
    for doc_index in candidates:
        final_score = 0.0
        for source, score_map in source_maps.items():
            raw_score = score_map.get(doc_index, 0.0)
            if raw_score <= 0.0:
                continue
            weight = weights.get(source, 1.0)
            if mode == 'normalized':
                max_score = max_scores[source]
                if max_score > 0.0:
                    final_score += weight * raw_score / max_score
            elif mode == 'raw':
                final_score += weight * raw_score
            elif mode == 'fixed_saturation':
                tau = (taus or {}).get(source, 1.0)
                tau = tau if tau > 0.0 else 1.0
                final_score += weight * raw_score / (raw_score + tau)
            else:
                raise ValueError(f'unsupported score mode: {mode}')
        if final_score > 0.0:
            rows.append((doc_ids[doc_index], final_score))
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows[:top_k]


def evaluate_rankings_bundle(
    *,
    bundle: DatasetBundle,
    rankings: Rankings,
    top_k: int,
) -> dict[str, Any]:
    return evaluate_source(
        rankings=rankings,
        queries=bundle.queries,
        quality_qrels=bundle.quality_qrels,
        top_k=top_k,
    )


def metrics_row(bundle: DatasetBundle, rankings: Rankings, top_k: int) -> dict[str, Any]:
    evaluated = evaluate_rankings_bundle(
        bundle=bundle,
        rankings=rankings,
        top_k=top_k,
    )
    return {
        'recall_at_20': evaluated['research']['recall_at_20'],
        'recall_at_100': evaluated['research'][f'recall_at_{top_k}'],
        'mrr_at_20': evaluated['research']['mrr_at_20'],
        'ndcg_at_10': evaluated['quality']['ndcg@10'],
        'map_at_100': evaluated['quality']['map@100'],
    }


def source_maps_for_query(
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    *,
    bm25_mode: str,
    title_weight: float,
    body_weight: float,
    sae_postings: Postings | None = None,
    query_latent: LatentRecord | None = None,
    bm25_postings: Postings | None = None,
) -> dict[str, ScoreMap]:
    latent = query_latent or bundle.query_latents_by_id[query.record_id]
    return {
        'bm25': bm25_score_map(
            query=query,
            postings=bm25_postings or bundle.bm25_postings,
            bm25_mode=bm25_mode,
            title_weight=title_weight,
            body_weight=body_weight,
        ),
        'sae': sae_score_map(
            query_latent=latent,
            postings=sae_postings or bundle.sae_postings,
        ),
        'dense': dense_score_map(
            query_vector=bundle.query_vectors[query.record_id],
            doc_matrix=bundle.doc_matrix,
        ),
    }


def run_ranking_set(
    *,
    bundle: DatasetBundle,
    args: argparse.Namespace,
    source_names: Sequence[str],
    weights: dict[str, float],
    mode: str,
    top_k: int,
    taus: dict[str, float] | None = None,
    sae_postings: Postings | None = None,
    query_dim_budget: int | None = None,
    bm25_postings: Postings | None = None,
) -> tuple[Rankings, dict[str, float]]:
    timings: list[float] = []
    rankings: Rankings = {}
    postings_touched: list[int] = []
    for query in bundle.queries:
        started = time.perf_counter()
        query_latent = bundle.query_latents_by_id[query.record_id]
        if query_dim_budget is not None:
            query_latent = truncate_latent(query_latent, query_dim_budget)
        maps = source_maps_for_query(
            bundle,
            query,
            bm25_mode=args.bm25_mode,
            title_weight=args.title_weight,
            body_weight=args.body_weight,
            sae_postings=sae_postings,
            query_latent=query_latent,
            bm25_postings=bm25_postings,
        )
        selected = {
            source: maps[source]
            for source in source_names
        }
        rankings[query.record_id] = rank_from_sources(
            doc_ids=bundle.doc_ids,
            source_maps=selected,
            weights=weights,
            mode=mode,
            taus=taus,
            top_k=top_k,
        )
        if 'sae' in source_names:
            postings_touched.append(
                sum(
                    len((sae_postings or bundle.sae_postings).get(
                        ('sae', str(dim)),
                        [],
                    ))
                    for dim in query_latent.dimensions
                )
            )
        timings.append((time.perf_counter() - started) * 1000.0)
    return rankings, {
        'mean_ms': mean(timings),
        'median_ms': statistics.median(timings) if timings else 0.0,
        'mean_sae_postings_touched': mean(postings_touched),
    }


def estimate_taus(
    bundle: DatasetBundle,
    args: argparse.Namespace,
) -> dict[str, float]:
    samples: dict[str, list[float]] = defaultdict(list)
    for query in bundle.queries:
        maps = source_maps_for_query(
            bundle,
            query,
            bm25_mode=args.bm25_mode,
            title_weight=args.title_weight,
            body_weight=args.body_weight,
        )
        for source in ['bm25', 'sae', 'dense']:
            values = sorted(maps[source].values(), reverse=True)[:args.top_k]
            samples[source].extend(value for value in values if value > 0.0)
    return {
        source: percentile(values, 75.0) or 1.0
        for source, values in samples.items()
    }


def run_score_contracts(
    bundle: DatasetBundle,
    args: argparse.Namespace,
) -> dict[str, Any]:
    weights = {'bm25': args.bm25_weight, 'sae': args.sae_weight}
    taus = estimate_taus(bundle, args)
    rows: dict[str, Any] = {}
    for mode in ['normalized', 'raw', 'fixed_saturation']:
        rankings, perf = run_ranking_set(
            bundle=bundle,
            args=args,
            source_names=('bm25', 'sae'),
            weights=weights,
            mode=mode,
            taus=taus,
            top_k=args.top_k,
        )
        rows[mode] = {
            'metrics': metrics_row(bundle, rankings, args.top_k),
            'performance': perf,
        }
    return {'taus': taus, 'runs': rows}


def run_tri_hybrid(
    bundle: DatasetBundle,
    args: argparse.Namespace,
) -> dict[str, Any]:
    configs = {
        'bm25_dense': (
            ('bm25', 'dense'),
            {'bm25': args.bm25_weight, 'dense': args.dense_weight},
        ),
        'bm25_sae': (
            ('bm25', 'sae'),
            {'bm25': args.bm25_weight, 'sae': args.sae_weight},
        ),
        'bm25_dense_sae': (
            ('bm25', 'dense', 'sae'),
            {
                'bm25': args.bm25_weight,
                'dense': args.dense_weight,
                'sae': args.sae_weight,
            },
        ),
    }
    rows: dict[str, Any] = {}
    for name, (sources, weights) in configs.items():
        rankings, perf = run_ranking_set(
            bundle=bundle,
            args=args,
            source_names=sources,
            weights=weights,
            mode='normalized',
            top_k=args.top_k,
        )
        rows[name] = {
            'metrics': metrics_row(bundle, rankings, args.top_k),
            'performance': perf,
        }
    return rows


def run_query_budget(
    bundle: DatasetBundle,
    args: argparse.Namespace,
    budgets: Sequence[int],
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    weights = {'bm25': args.bm25_weight, 'sae': args.sae_weight}
    for budget in budgets:
        rankings, perf = run_ranking_set(
            bundle=bundle,
            args=args,
            source_names=('bm25', 'sae'),
            weights=weights,
            mode='normalized',
            top_k=args.top_k,
            query_dim_budget=budget,
        )
        rows[str(budget)] = {
            'metrics': metrics_row(bundle, rankings, args.top_k),
            'performance': perf,
        }
    return rows


def run_doc_budget(
    bundle: DatasetBundle,
    args: argparse.Namespace,
    budgets: Sequence[int],
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    weights = {'bm25': args.bm25_weight, 'sae': args.sae_weight}
    for budget in budgets:
        pruned = [
            truncate_latent(latent, budget)
            for latent in bundle.doc_latents
        ]
        sae_postings, sae_stats = build_sae_postings(
            pruned,
            score_mode=args.score_mode,
        )
        rankings, perf = run_ranking_set(
            bundle=bundle,
            args=args,
            source_names=('bm25', 'sae'),
            weights=weights,
            mode='normalized',
            top_k=args.top_k,
            sae_postings=sae_postings,
        )
        rows[str(budget)] = {
            'metrics': metrics_row(bundle, rankings, args.top_k),
            'performance': perf,
            'sae_index': sae_stats,
        }
    return rows


def build_bigram_postings(
    documents: Sequence[EmbeddingRecord],
    *,
    k1: float,
    b: float,
) -> tuple[Postings, dict[str, Any]]:
    token_rows = []
    for record in documents:
        tokens = tokenize(record.text)
        bigrams = [
            f'{left}_{right}'
            for left, right in zip(tokens, tokens[1:])
        ]
        token_rows.append(tokens + bigrams)
    doc_count = len(documents)
    avg_len = mean([len(tokens) for tokens in token_rows]) or 1.0
    dfs: dict[str, int] = defaultdict(int)
    tfs: list[dict[str, int]] = []
    for tokens in token_rows:
        tf: dict[str, int] = defaultdict(int)
        for token in tokens:
            tf[token] += 1
        tfs.append(tf)
        for token in tf:
            dfs[token] += 1

    postings: Postings = defaultdict(list)
    for doc_index, tf in enumerate(tfs):
        doc_len = max(1, len(token_rows[doc_index]))
        for token, freq in tf.items():
            idf = math.log(
                1.0 + (doc_count - dfs[token] + 0.5) / (dfs[token] + 0.5)
            )
            denom = freq + k1 * (1.0 - b + b * doc_len / avg_len)
            impact = idf * (freq * (k1 + 1.0)) / denom
            if impact > 0.0:
                postings[('bm25', token)].append((doc_index, impact))
    return dict(postings), {
        'mode': 'plain_unigram_bigram',
        'dimensions': len(postings),
        'postings': sum(len(rows) for rows in postings.values()),
        'avg_document_length': avg_len,
    }


def bigram_query_score_map(
    *,
    query: EmbeddingRecord,
    postings: Postings,
) -> ScoreMap:
    tokens = tokenize(query.text)
    terms = set(tokens)
    terms.update(f'{left}_{right}' for left, right in zip(tokens, tokens[1:]))
    scores: ScoreMap = {}
    for term in terms:
        for doc_index, impact in postings.get(('bm25', term), []):
            scores[doc_index] = scores.get(doc_index, 0.0) + impact
    return scores


def run_bigram_vocab(
    bundle: DatasetBundle,
    args: argparse.Namespace,
) -> dict[str, Any]:
    bigram_postings, bigram_stats = build_bigram_postings(
        bundle.documents,
        k1=1.2,
        b=0.75,
    )
    rows: dict[str, Any] = {}
    for name, sources, weights in [
        ('bm25_bigram', ('bm25',), {'bm25': args.bm25_weight}),
        (
            'bm25_bigram_sae',
            ('bm25', 'sae'),
            {'bm25': args.bm25_weight, 'sae': args.sae_weight},
        ),
    ]:
        rankings: Rankings = {}
        timings: list[float] = []
        for query in bundle.queries:
            started = time.perf_counter()
            maps = source_maps_for_query(
                bundle,
                query,
                bm25_mode=args.bm25_mode,
                title_weight=args.title_weight,
                body_weight=args.body_weight,
            )
            maps['bm25'] = bigram_query_score_map(
                query=query,
                postings=bigram_postings,
            )
            selected = {source: maps[source] for source in sources}
            rankings[query.record_id] = rank_from_sources(
                doc_ids=bundle.doc_ids,
                source_maps=selected,
                weights=weights,
                mode='normalized',
                taus=None,
                top_k=args.top_k,
            )
            timings.append((time.perf_counter() - started) * 1000.0)
        rows[name] = {
            'metrics': metrics_row(bundle, rankings, args.top_k),
            'performance': {'mean_ms': mean(timings)},
        }
    return {'index': bigram_stats, 'runs': rows}


def run_physical_probe(bundle: DatasetBundle) -> dict[str, Any]:
    sae_posting_lengths = [
        len(rows)
        for key, rows in bundle.sae_postings.items()
        if key[0] == 'sae'
    ]
    bm25_posting_lengths = [
        len(rows)
        for key, rows in bundle.bm25_postings.items()
        if key[0] == 'bm25'
    ]
    query_touch_counts = []
    for latent in bundle.query_latents:
        query_touch_counts.append(
            sum(
                len(bundle.sae_postings.get(('sae', str(dim)), []))
                for dim in latent.dimensions
            )
        )
    doc_pairs = [len(latent.dimensions) for latent in bundle.doc_latents]
    high_df_cutoff = max(1, int(len(bundle.documents) * 0.2))
    high_df_dims = sum(
        1
        for rows in sae_posting_lengths
        if rows >= high_df_cutoff
    )
    return {
        'sae_dimensions': len(sae_posting_lengths),
        'sae_postings': sum(sae_posting_lengths),
        'sae_posting_p50': percentile(sae_posting_lengths, 50.0),
        'sae_posting_p95': percentile(sae_posting_lengths, 95.0),
        'sae_posting_max': max(sae_posting_lengths, default=0),
        'sae_high_df_dims_over_20pct_docs': high_df_dims,
        'bm25_dimensions': len(bm25_posting_lengths),
        'bm25_postings': sum(bm25_posting_lengths),
        'query_sae_touch_p50': percentile(query_touch_counts, 50.0),
        'query_sae_touch_p95': percentile(query_touch_counts, 95.0),
        'query_sae_touch_max': max(query_touch_counts, default=0),
        'doc_vector_pairs_mean': mean(doc_pairs),
        'doc_vector_pairs_p95': percentile(doc_pairs, 95.0),
    }


def dependency_probe() -> dict[str, Any]:
    cache_root = Path('/Volumes/Betty/Tmp/psql_bm25s_dataset_cache')
    bge_artifacts = sorted(
        str(path)
        for path in cache_root.glob('bm25v_standard*/beir-*-bge-m3')
    )
    return {
        'python_modules': {
            'sentence_transformers': import_available('sentence_transformers'),
            'transformers': import_available('transformers'),
            'torch': import_available('torch'),
            'FlagEmbedding': import_available('FlagEmbedding'),
        },
        'bge_m3_artifact_dirs': bge_artifacts[:20],
        'bge_m3_artifact_dir_count': len(bge_artifacts),
        'splade_status': (
            'not_run; no local SPLADE artifact or dependency was selected '
            'for this unattended pass'
        ),
    }


def real_workload_probe() -> dict[str, Any]:
    roots = [
        Path('/Users/leask/Documents/II/commons-dev'),
        Path('/Users/leask/Documents/II/psql_bm25s'),
        Path('/Users/leask/Documents/II/psql_bm25s_sae'),
    ]
    patterns = [
        '*arxiv*qrel*',
        '*pubmed*qrel*',
        '*commons*qrel*',
        '*arxiv*query*',
        '*pubmed*query*',
    ]
    matches: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for pattern in patterns:
            matches.extend(
                str(path)
                for path in root.glob(f'**/{pattern}')
                if '.git' not in path.parts
            )
    return {
        'matched_artifacts': sorted(set(matches))[:80],
        'matched_artifact_count': len(set(matches)),
        'status': (
            'no canonical arxiv/pubmed/commons qrels matrix is wired into '
            'this Phase 5 runner'
        ),
    }


def aggregate_metric(
    results: dict[str, Any],
    section: str,
    run_name: str,
    metric: str,
) -> float:
    values = []
    for row in results.values():
        metrics = row[section][run_name]['metrics']
        values.append(float(metrics[metric]))
    return mean(values)


def aggregate_phase_results(results: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'score_contracts': {},
        'tri_hybrid': {},
        'query_budget': {},
        'doc_budget': {},
        'bigram_vocab': {},
        'physical_probe': {},
    }
    for run_name in ['normalized', 'raw', 'fixed_saturation']:
        summary['score_contracts'][run_name] = {
            metric: aggregate_metric(
                results,
                'score_contracts',
                run_name,
                metric,
            )
            for metric in [
                'recall_at_20',
                'recall_at_100',
                'mrr_at_20',
                'ndcg_at_10',
                'map_at_100',
            ]
        }
    for run_name in ['bm25_dense', 'bm25_sae', 'bm25_dense_sae']:
        summary['tri_hybrid'][run_name] = {
            metric: aggregate_metric(results, 'tri_hybrid', run_name, metric)
            for metric in [
                'recall_at_20',
                'recall_at_100',
                'mrr_at_20',
                'ndcg_at_10',
                'map_at_100',
            ]
        }
    budget_names = sorted(
        next(iter(results.values()))['query_budget'],
        key=lambda value: int(value),
    )
    for budget in budget_names:
        summary['query_budget'][budget] = {
            metric: aggregate_metric(results, 'query_budget', budget, metric)
            for metric in ['recall_at_100', 'mrr_at_20']
        }
    doc_budget_names = sorted(
        next(iter(results.values()))['doc_budget'],
        key=lambda value: int(value),
    )
    for budget in doc_budget_names:
        summary['doc_budget'][budget] = {
            metric: aggregate_metric(results, 'doc_budget', budget, metric)
            for metric in ['recall_at_100', 'mrr_at_20']
        }
    for run_name in ['bm25_bigram', 'bm25_bigram_sae']:
        values: dict[str, list[float]] = defaultdict(list)
        for row in results.values():
            metrics = row['bigram_vocab']['runs'][run_name]['metrics']
            for metric in ['recall_at_100', 'mrr_at_20']:
                values[metric].append(float(metrics[metric]))
        summary['bigram_vocab'][run_name] = {
            metric: mean(rows)
            for metric, rows in values.items()
        }
    for key in [
        'sae_posting_p95',
        'query_sae_touch_p95',
        'doc_vector_pairs_mean',
    ]:
        summary['physical_probe'][key] = mean([
            row['physical_probe'][key]
            for row in results.values()
        ])
    return summary


def render_table(
    *,
    title: str,
    rows: dict[str, dict[str, float]],
    metrics: Sequence[str],
) -> list[str]:
    lines = [
        f'## {title}',
        '',
        '| Run | ' + ' | '.join(f'`{metric}`' for metric in metrics) + ' |',
        '| --- | ' + ' | '.join('---:' for _ in metrics) + ' |',
    ]
    for name, row in rows.items():
        values = ' | '.join(f'{row.get(metric, 0.0):.4f}' for metric in metrics)
        lines.append(f'| `{name}` | {values} |')
    lines.append('')
    return lines


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    summary = payload['summary']
    lines = [
        '# SAE Phase 5 Gap Exploration Report',
        '',
        '## Configuration',
        '',
        f"- `data_root`: `{payload['config']['data_root']}`",
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `top_k`: `{payload['config']['top_k']}`",
        f"- `score_mode`: `{payload['config']['score_mode']}`",
        '',
        '## Baseline Dependency Probe',
        '',
        f"- `FlagEmbedding`: "
        f"`{payload['dependency_probe']['python_modules']['FlagEmbedding']}`",
        f"- `BGE-M3 artifact dirs`: "
        f"`{payload['dependency_probe']['bge_m3_artifact_dir_count']}`",
        f"- `SPLADE`: `{payload['dependency_probe']['splade_status']}`",
        '',
    ]
    lines.extend(
        render_table(
            title='Score Contract Mean Quality',
            rows=summary['score_contracts'],
            metrics=[
                'recall_at_20',
                'recall_at_100',
                'mrr_at_20',
                'ndcg_at_10',
                'map_at_100',
            ],
        )
    )
    lines.extend(
        render_table(
            title='Tri-Hybrid Mean Quality',
            rows=summary['tri_hybrid'],
            metrics=[
                'recall_at_20',
                'recall_at_100',
                'mrr_at_20',
                'ndcg_at_10',
                'map_at_100',
            ],
        )
    )
    lines.extend(
        render_table(
            title='Query-Dimension Budget',
            rows=summary['query_budget'],
            metrics=['recall_at_100', 'mrr_at_20'],
        )
    )
    lines.extend(
        render_table(
            title='Document-Dimension Budget',
            rows=summary['doc_budget'],
            metrics=['recall_at_100', 'mrr_at_20'],
        )
    )
    lines.extend(
        render_table(
            title='Corpus Bigram Vocabulary',
            rows=summary['bigram_vocab'],
            metrics=['recall_at_100', 'mrr_at_20'],
        )
    )
    lines.extend([
        '## Physical Probe Mean Counters',
        '',
        '| Counter | Mean |',
        '| --- | ---: |',
    ])
    for key, value in summary['physical_probe'].items():
        lines.append(f'| `{key}` | {value:.4f} |')
    lines.extend([
        '',
        '## Real Workload Readiness',
        '',
        f"- `matched_artifact_count`: "
        f"`{payload['real_workload_probe']['matched_artifact_count']}`",
        f"- `status`: `{payload['real_workload_probe']['status']}`",
        '',
        '## Interpretation',
        '',
        '- Fixed-saturation quality is the key native-scorer gate because it '
        'is compatible with exact upper bounds.',
        '- Query and document budget rows identify whether the SAE scorer is '
        'representation-limited or only implementation-limited.',
        '- Bigram lexical expansion tests whether a cheaper corpus-specific '
        'sparse vocabulary can cover part of the semantic gap.',
        '- Physical counters keep the Seismic/SINDI lessons tied to the '
        'current payload: high fanout and resident doc-vector size must both '
        'be visible before mutable index work starts.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_bundle(dataset, args)
    query_budgets = parse_int_csv(args.query_dim_budgets)
    doc_budgets = parse_int_csv(args.doc_dim_budgets)
    score_contracts = run_score_contracts(bundle, args)
    return {
        'stats': {
            'documents': len(bundle.documents),
            'queries': len(bundle.queries),
            'qrels': sum(len(row) for row in bundle.quality_qrels.values()),
        },
        'index': {
            'bm25': bundle.bm25_stats,
            'sae': bundle.sae_stats,
            'dense': {
                'documents': int(bundle.doc_matrix.shape[0]),
                'dimensions': int(bundle.doc_matrix.shape[1]),
            },
        },
        'score_contracts': score_contracts['runs'],
        'score_contract_taus': score_contracts['taus'],
        'tri_hybrid': run_tri_hybrid(bundle, args),
        'query_budget': run_query_budget(bundle, args, query_budgets),
        'doc_budget': run_doc_budget(bundle, args, doc_budgets),
        'bigram_vocab': run_bigram_vocab(bundle, args),
        'physical_probe': run_physical_probe(bundle),
    }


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
            'score_mode': args.score_mode,
            'bm25_weight': args.bm25_weight,
            'dense_weight': args.dense_weight,
            'sae_weight': args.sae_weight,
            'query_dim_budgets': parse_int_csv(args.query_dim_budgets),
            'doc_dim_budgets': parse_int_csv(args.doc_dim_budgets),
        },
        'dependency_probe': dependency_probe(),
        'real_workload_probe': real_workload_probe(),
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] Phase 5 gap exploration start', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        payload['summary'] = aggregate_phase_results(payload['results'])
        write_json(args.output_dir / 'phase5_gap_exploration.json', payload)
        render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote Phase 5 gap exploration -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
