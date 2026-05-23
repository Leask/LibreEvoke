#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_block_max_sim import (
    doc_impacts,
    latent_df,
    query_terms,
    score_doc,
)
from research_sae_candidate_budget_rerank import (
    build_doc_indices_by_dim,
    build_postings_by_dim,
    generate_candidates,
    select_terms,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    load_latent_records,
    tokenize,
    write_json,
)
from research_sae_m98_stage_b_ranking_calibration import (
    RowFeatures,
    distribution_features,
    saturate,
)
from research_sae_m99_stage_b_candidate_residual import ResidualRow
from research_sae_m101_batched_stage_b_ranker import fixed_scores, padded_batch
from research_sae_m102_runtime_scorer_candidate_path import (
    CandidateSubset,
    evaluate_subset_scores,
    score_with_exported_model,
)
from research_sae_unified_sparse_eval import build_bm25_postings_for_mode


DEFAULT_CORPUS_ROOT = (
    Path('/home/huoju/leask/runs/m97-stage-a-validation-v2')
    / 'm21_payload_root'
    / 'm97_stage_a_eval'
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m103-postings-runtime-candidate-path-v0',
)
DEFAULT_EXPORT_JSON = (
    Path('/home/huoju/leask/runs/m101-batched-stage-b-ranker-v0')
    / 'm101_stage_b_ranker_export.json'
)


@dataclass(frozen=True)
class RuntimeCandidateRow:
    query_id: str
    split: str
    family: str
    doc_ids: list[str]
    row: RowFeatures
    trace: dict[str, float]


@dataclass(frozen=True)
class QueryContext:
    query: EmbeddingRecord
    query_latent: LatentRecord
    bm25_scores: dict[int, float]
    bm25_postings_touched: int
    full_terms: list[tuple[int, float]]


@dataclass(frozen=True)
class RunConfig:
    active_dims: int
    postings_per_dim: int
    bm25_candidate_k: int

    @property
    def name(self) -> str:
        return (
            f'd{self.active_dims}_p{self.postings_per_dim}'
            f'_bm25{self.bm25_candidate_k}'
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M103 postings-driven full-corpus candidate generation with the '
            'exported M101 BM25+SAE Stage-B runtime scorer.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--latent-run', default='m96_k512')
    parser.add_argument('--export-json', type=Path, default=DEFAULT_EXPORT_JSON)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', default='plain')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--active-dims', default='8,16,32')
    parser.add_argument('--postings-per-dim', default='16,32,64')
    parser.add_argument('--bm25-candidate-k', default='20,50,100')
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part) for part in value.split(',') if part.strip()]
    if not rows or any(row < 0 for row in rows):
        raise ValueError('expected comma-separated integers >= 0')
    return rows


def load_text_records(path: Path) -> list[EmbeddingRecord]:
    records: list[EmbeddingRecord] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            record_id = row.get('id', row.get('record_id'))
            if record_id is None:
                raise ValueError(f'Missing record id in {path}')
            records.append(
                EmbeddingRecord(
                    record_id=str(record_id),
                    text=str(row.get('text') or ''),
                    embedding=[],
                    relevant_ids=[
                        str(value)
                        for value in row.get('relevant_ids') or []
                    ] or None,
                    metadata=dict(row.get('metadata') or {}),
                ),
            )
    return records


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def query_family(query_id: str) -> str:
    parts = query_id.split(':')
    if len(parts) >= 3:
        return parts[1]
    return 'unknown'


def mean(values: Iterable[float]) -> float:
    rows = list(values)
    return statistics.fmean(rows) if rows else 0.0


def p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    rows = sorted(values)
    return rows[min(len(rows) - 1, int(0.95 * len(rows)))]


def mrr_at_k(
    rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
    *,
    k: int,
) -> float:
    rows = []
    for query_id in query_ids:
        qrel = qrels[query_id]
        positives = {doc_id for doc_id, score in qrel.items() if score > 0.0}
        rank = 0.0
        for offset, (doc_id, _score) in enumerate(rankings.get(query_id, [])[:k]):
            if doc_id in positives:
                rank = 1.0 / float(offset + 1)
                break
        rows.append(rank)
    return mean(rows)


def bm25_query_scores(
    *,
    query_text: str,
    bm25_postings: dict[tuple[str, str], list[tuple[int, float]]],
    bm25_mode: str,
) -> tuple[dict[int, float], int]:
    scores: dict[int, float] = defaultdict(float)
    postings_touched = 0
    for term in set(tokenize(query_text)):
        if bm25_mode == 'plain':
            dims = [(term, 1.0)]
        else:
            dims = [(f'title:{term}', 2.0), (f'body:{term}', 1.0)]
        for dim_key, query_weight in dims:
            postings = bm25_postings.get(('bm25', dim_key), [])
            postings_touched += len(postings)
            for doc_index, impact in postings:
                scores[doc_index] += query_weight * float(impact)
    return dict(scores), postings_touched


def top_doc_indices(scores: dict[int, float], k: int) -> set[int]:
    if k <= 0:
        return set()
    return {
        doc_index
        for doc_index, _score in sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:k]
    }


def score_sae_candidates(
    *,
    full_terms: Sequence[tuple[int, float]],
    impacts: Sequence[dict[int, float]],
    candidates: Sequence[int],
) -> tuple[dict[int, float], int, int]:
    scores: dict[int, float] = {}
    lookups = 0
    hits = 0
    for doc_index in candidates:
        row = impacts[doc_index]
        score = 0.0
        for dim, query_weight in full_terms:
            lookups += 1
            value = row.get(dim, 0.0)
            if value > 0.0:
                hits += 1
                score += query_weight * value
        if score > 0.0:
            scores[doc_index] = score
    return scores, lookups, hits


def runtime_features(
    *,
    query_text: str,
    bm25_norm: Sequence[float],
    sae_norm: Sequence[float],
    feature_meta: dict[str, Any],
) -> torch.Tensor:
    query_len = len(tokenize(query_text))
    features = [
        math.log1p(query_len),
        *distribution_features(bm25_norm),
        *distribution_features(sae_norm),
        mean(bm25_norm),
        mean(sae_norm),
    ]
    normalized = [
        (value - feature_mean) / feature_std
        for value, feature_mean, feature_std in zip(
            features,
            feature_meta['feature_mean'],
            feature_meta['feature_std'],
        )
    ]
    return torch.tensor(normalized, dtype=torch.float32)


def build_runtime_row(
    *,
    query: EmbeddingRecord,
    doc_indices: Sequence[int],
    doc_ids: Sequence[str],
    bm25_scores: dict[int, float],
    sae_scores: dict[int, float],
    qrels: dict[str, dict[str, float]],
    feature_meta: dict[str, Any],
) -> RuntimeCandidateRow:
    tau = feature_meta['tau']
    selected_doc_ids = [doc_ids[index] for index in doc_indices]
    raw_bm25 = [bm25_scores.get(index, 0.0) for index in doc_indices]
    raw_sae = [sae_scores.get(index, 0.0) for index in doc_indices]
    bm25_norm = [saturate(float(value), float(tau['bm25'])) for value in raw_bm25]
    sae_norm = [saturate(float(value), float(tau['sae'])) for value in raw_sae]
    labels = [
        float(qrels.get(query.record_id, {}).get(doc_id, 0.0))
        for doc_id in selected_doc_ids
    ]
    row = RowFeatures(
        row_id=query.record_id,
        split=str(query.metadata.get('split') or 'eval'),
        family=query_family(query.record_id),
        labels=torch.tensor(labels, dtype=torch.float32),
        bm25=torch.tensor(bm25_norm, dtype=torch.float32),
        dense=torch.zeros(len(doc_indices), dtype=torch.float32),
        sae=torch.tensor(sae_norm, dtype=torch.float32),
        features=runtime_features(
            query_text=query.text,
            bm25_norm=bm25_norm,
            sae_norm=sae_norm,
            feature_meta=feature_meta,
        ),
    )
    return RuntimeCandidateRow(
        query_id=query.record_id,
        split=row.split,
        family=row.family,
        doc_ids=selected_doc_ids,
        row=row,
        trace={},
    )


def build_rankings(
    *,
    rows: Sequence[RuntimeCandidateRow],
    scores_by_row: Sequence[torch.Tensor],
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    for row, scores in zip(rows, scores_by_row):
        ordered = sorted(
            zip(row.doc_ids, scores.tolist()),
            key=lambda item: (-item[1], item[0]),
        )
        rankings[row.query_id] = ordered[:top_k]
    return rankings


def summarize_quality(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
) -> dict[str, float]:
    metrics = quality_metrics(rankings, query_ids, qrels)['metrics']
    return {
        'recall@100': float(metrics.get('recall@100') or 0.0),
        'mrr@20': mrr_at_k(rankings, query_ids, qrels, k=20),
        'ndcg@10': float(metrics.get('ndcg@10') or 0.0),
        'map@100': float(metrics.get('map@100') or 0.0),
        'precision@10': float(metrics.get('precision@10') or 0.0),
    }


def evaluate_rows_as_subsets(
    rows: Sequence[RuntimeCandidateRow],
    scores_by_row: Sequence[torch.Tensor],
    *,
    top_k: int,
) -> dict[str, Any]:
    subsets = [
        CandidateSubset(
            full_row=row.row,
            subset_row=row.row,
            indices=torch.arange(row.row.labels.numel(), dtype=torch.long),
            bm25_k=row.row.labels.numel(),
            sae_k=row.row.labels.numel(),
        )
        for row in rows
    ]
    return evaluate_subset_scores(
        subsets,
        scores_by_row,
        split='eval',
        top_k=min(10, top_k),
    )


def trace_summary(traces: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in traces for key in row})
    output = {}
    for key in keys:
        values = [row[key] for row in traces]
        output[f'mean_{key}'] = mean(values)
        output[f'p95_{key}'] = p95(values)
    return output


def evaluate_config(
    *,
    config: RunConfig,
    documents: Sequence[EmbeddingRecord],
    contexts: Sequence[QueryContext],
    qrels: dict[str, dict[str, float]],
    impacts: Sequence[dict[int, float]],
    df: dict[int, int],
    doc_indices_by_dim: dict[int, tuple[int, ...]],
    export: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    runtime_rows = generate_runtime_rows(
        config=config,
        documents=documents,
        contexts=contexts,
        qrels=qrels,
        impacts=impacts,
        df=df,
        doc_indices_by_dim=doc_indices_by_dim,
        feature_meta=export['feature_meta'],
        top_k=args.top_k,
    )
    traces = [row.trace for row in runtime_rows]
    runtime_scores = score_with_exported_model(
        [row.row for row in runtime_rows],
        export,
        device=torch.device(args.device),
    )
    residual_rows = [
        row.row
        for row in runtime_rows
    ]
    batch = padded_batch([
        # fixed_scores only reads base scores. Candidate feature width is unused.
        ResidualRow(
            base=row,
            candidate_features=torch.empty((row.labels.numel(), 0)),
        )
        for row in residual_rows
    ])
    fixed_tensor = fixed_scores(
        batch,
        torch.arange(len(runtime_rows), dtype=torch.long),
        'bm25_sae_w2',
    )
    fixed_scores_by_row = [
        fixed_tensor[index, : runtime_rows[index].row.labels.numel()]
        for index in range(len(runtime_rows))
    ]
    query_ids = [
        context.query.record_id
        for context in contexts
        if context.query.record_id in qrels
    ]
    runtime_rankings = build_rankings(
        rows=runtime_rows,
        scores_by_row=runtime_scores,
        top_k=args.top_k,
    )
    fixed_rankings = build_rankings(
        rows=runtime_rows,
        scores_by_row=fixed_scores_by_row,
        top_k=args.top_k,
    )
    elapsed = time.perf_counter() - started
    return {
        'config': {
            'active_dims': config.active_dims,
            'postings_per_dim': config.postings_per_dim,
            'bm25_candidate_k': config.bm25_candidate_k,
        },
        'name': config.name,
        'runs': {
            'm101_runtime_ranker': summarize_quality(
                rankings=runtime_rankings,
                query_ids=query_ids,
                qrels=qrels,
            ),
            'fixed_bm25_sae_w2': summarize_quality(
                rankings=fixed_rankings,
                query_ids=query_ids,
                qrels=qrels,
            ),
        },
        'candidate_surface_metrics': {
            'm101_runtime_ranker': evaluate_rows_as_subsets(
                runtime_rows,
                runtime_scores,
                top_k=args.top_k,
            )['summary'],
            'fixed_bm25_sae_w2': evaluate_rows_as_subsets(
                runtime_rows,
                fixed_scores_by_row,
                top_k=args.top_k,
            )['summary'],
        },
        'cost': {
            **trace_summary(traces),
            'elapsed_seconds': elapsed,
            'mean_query_ms': elapsed / max(1, len(runtime_rows)) * 1000.0,
        },
    }


def generate_runtime_rows(
    *,
    config: RunConfig,
    documents: Sequence[EmbeddingRecord],
    contexts: Sequence[QueryContext],
    qrels: dict[str, dict[str, float]],
    impacts: Sequence[dict[int, float]],
    df: dict[int, int],
    doc_indices_by_dim: dict[int, tuple[int, ...]],
    feature_meta: dict[str, Any],
    top_k: int,
) -> list[RuntimeCandidateRow]:
    doc_ids = [record.record_id for record in documents]
    runtime_rows: list[RuntimeCandidateRow] = []
    for context in contexts:
        query = context.query
        selected_terms = select_terms(
            context.full_terms,
            strategy='top_weight',
            active_dims=config.active_dims,
            postings_per_dim=config.postings_per_dim,
            incremental_penalty=0.0,
            doc_indices_by_dim=doc_indices_by_dim,
            df=df,
            doc_count=len(documents),
        )
        sae_candidates, sae_postings_touched = generate_candidates(
            selected_terms,
            doc_indices_by_dim=doc_indices_by_dim,
        )
        bm25_candidates = top_doc_indices(
            context.bm25_scores,
            config.bm25_candidate_k,
        )
        candidates = sorted(set(sae_candidates) | bm25_candidates)
        if not candidates:
            candidates = sorted(top_doc_indices(context.bm25_scores, top_k))
        sae_scores, sae_lookups, sae_hits = score_sae_candidates(
            full_terms=context.full_terms,
            impacts=impacts,
            candidates=candidates,
        )
        runtime_row = build_runtime_row(
            query=query,
            doc_indices=candidates,
            doc_ids=doc_ids,
            bm25_scores=context.bm25_scores,
            sae_scores=sae_scores,
            qrels=qrels,
            feature_meta=feature_meta,
        )
        trace = {
            'candidate_docs': float(len(candidates)),
            'bm25_candidate_docs': float(len(bm25_candidates)),
            'sae_candidate_docs': float(len(sae_candidates)),
            'bm25_postings_touched': float(context.bm25_postings_touched),
            'sae_generation_postings_touched': float(sae_postings_touched),
            'sae_full_query_terms': float(len(context.full_terms)),
            'sae_selected_query_terms': float(len(selected_terms)),
            'sae_rerank_lookups': float(sae_lookups),
            'sae_rerank_hits': float(sae_hits),
        }
        runtime_rows.append(
            RuntimeCandidateRow(
                query_id=runtime_row.query_id,
                split=runtime_row.split,
                family=runtime_row.family,
                doc_ids=runtime_row.doc_ids,
                row=runtime_row.row,
                trace=trace,
            ),
        )
    return runtime_rows


def exact_bm25_rankings(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    bm25_postings: dict[tuple[str, str], list[tuple[int, float]]],
    bm25_mode: str,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    doc_ids = [record.record_id for record in documents]
    rankings = {}
    for query in queries:
        scores, _postings = bm25_query_scores(
            query_text=query.text,
            bm25_postings=bm25_postings,
            bm25_mode=bm25_mode,
        )
        rows = [
            (doc_ids[doc_index], score)
            for doc_index, score in scores.items()
        ]
        rows.sort(key=lambda item: (-item[1], item[0]))
        rankings[query.record_id] = rows[:top_k]
    return rankings


def build_query_contexts(
    *,
    queries: Sequence[EmbeddingRecord],
    query_latents_by_id: dict[str, LatentRecord],
    bm25_postings: dict[tuple[str, str], list[tuple[int, float]]],
    bm25_mode: str,
    df: dict[int, int],
    max_df: int,
) -> list[QueryContext]:
    contexts = []
    for query in queries:
        query_latent = query_latents_by_id.get(query.record_id)
        if query_latent is None:
            continue
        bm25_scores, bm25_postings_touched = bm25_query_scores(
            query_text=query.text,
            bm25_postings=bm25_postings,
            bm25_mode=bm25_mode,
        )
        contexts.append(
            QueryContext(
                query=query,
                query_latent=query_latent,
                bm25_scores=bm25_scores,
                bm25_postings_touched=bm25_postings_touched,
                full_terms=query_terms(
                    query_latent,
                    df=df,
                    max_df=max_df,
                    active_dims=0,
                ),
            ),
        )
    return contexts


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M103 Postings Runtime Candidate Path Report',
        '',
        'M103 replaces the M102 candidate-surface budget approximation with ',
        'postings-driven candidate generation over the full M97/M81 eval ',
        'document set. The exported M101 scorer is unchanged.',
        '',
        '## Data',
        '',
    ]
    for key, value in payload['data'].items():
        lines.append(f'- `{key}`: `{value}`')
    baseline = payload['baseline']['bm25_full']
    lines.extend([
        '',
        '## Full BM25 Baseline',
        '',
        '| Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        (
            f"| {baseline['recall@100']:.4f} | {baseline['mrr@20']:.4f} | "
            f"{baseline['ndcg@10']:.4f} | {baseline['map@100']:.4f} |"
        ),
        '',
        '## Candidate Config Matrix',
        '',
        '| Config | Run | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Cand | SAE Gen Postings | Rerank Lookups | Query ms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for result in payload['results']:
        cost = result['cost']
        for run_name in ['fixed_bm25_sae_w2', 'm101_runtime_ranker']:
            row = result['runs'][run_name]
            lines.append(
                f"| `{result['name']}` | `{run_name}` | "
                f"{row['recall@100']:.4f} | {row['mrr@20']:.4f} | "
                f"{row['ndcg@10']:.4f} | {row['map@100']:.4f} | "
                f"{cost['mean_candidate_docs']:.1f} | "
                f"{cost['mean_sae_generation_postings_touched']:.1f} | "
                f"{cost['mean_sae_rerank_lookups']:.1f} | "
                f"{cost['mean_query_ms']:.3f} |"
            )
    best = payload['recommended']
    best_row = best['runs']['m101_runtime_ranker']
    best_cost = best['cost']
    lines.extend([
        '',
        '## Decision',
        '',
        f"- Recommended current point: `{best['name']}`.",
        f"- M101 runtime Recall@100/MRR@20/NDCG@10/MAP@100: "
        f"`{best_row['recall@100']:.4f}/{best_row['mrr@20']:.4f}/"
        f"{best_row['ndcg@10']:.4f}/{best_row['map@100']:.4f}`.",
        f"- Mean candidates: `{best_cost['mean_candidate_docs']:.1f}`.",
        f"- Mean SAE generation postings: "
        f"`{best_cost['mean_sae_generation_postings_touched']:.1f}`.",
        '',
        'This is still a Python postings simulator, but it is no longer tied ',
        'to the prebuilt M98 candidate surface. The next step is to compare ',
        'this simulator against the compact payload/native reader path and ',
        'then decide which candidate-generation budget should become the ',
        'read-only PostgreSQL contract.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def choose_recommended(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return max(
        results,
        key=lambda row: (
            row['runs']['m101_runtime_ranker']['ndcg@10'],
            row['runs']['m101_runtime_ranker']['mrr@20'],
            -row['cost']['mean_candidate_docs'],
        ),
    )


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    documents = load_text_records(args.corpus_root / 'documents.jsonl')
    queries = load_text_records(args.corpus_root / 'queries.jsonl')
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    qrels = load_qrels(args.corpus_root / 'quality_qrels.json')
    latent_root = args.corpus_root / args.latent_run
    doc_latents = load_latent_records(latent_root / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_root / 'query_latents.jsonl')
    if args.max_queries > 0:
        allowed = {query.record_id for query in queries}
        query_latents = [
            latent for latent in query_latents if latent.record_id in allowed
        ]
    query_latents_by_id = {latent.record_id: latent for latent in query_latents}
    impacts = doc_impacts(doc_latents, score_mode=args.score_mode)
    df = latent_df(doc_latents)
    max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    postings_by_dim = build_postings_by_dim(
        impacts=impacts,
        documents=documents,
    )
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    contexts = build_query_contexts(
        queries=queries,
        query_latents_by_id=query_latents_by_id,
        bm25_postings=bm25_postings,
        bm25_mode=args.bm25_mode,
        df=df,
        max_df=max_df,
    )
    export = json.loads(args.export_json.read_text(encoding='utf-8'))
    configs = [
        RunConfig(
            active_dims=active_dims,
            postings_per_dim=postings_per_dim,
            bm25_candidate_k=bm25_candidate_k,
        )
        for active_dims in parse_int_csv(args.active_dims)
        for postings_per_dim in parse_int_csv(args.postings_per_dim)
        for bm25_candidate_k in parse_int_csv(args.bm25_candidate_k)
    ]
    results = []
    for config in configs:
        print(f'evaluate {config.name}', flush=True)
        doc_indices_by_dim = build_doc_indices_by_dim(
            postings_by_dim=postings_by_dim,
            postings_per_dim=config.postings_per_dim,
        )
        results.append(
            evaluate_config(
                config=config,
                documents=documents,
                contexts=contexts,
                qrels=qrels,
                impacts=impacts,
                df=df,
                doc_indices_by_dim=doc_indices_by_dim,
                export=export,
                args=args,
            ),
        )
    query_ids = [query.record_id for query in queries if query.record_id in qrels]
    bm25_rankings = exact_bm25_rankings(
        documents=documents,
        queries=queries,
        bm25_postings=bm25_postings,
        bm25_mode=args.bm25_mode,
        top_k=args.top_k,
    )
    output = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'corpus_root': str(args.corpus_root),
            'latent_run': args.latent_run,
            'export_json': str(args.export_json),
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'top_k': args.top_k,
            'active_dims': parse_int_csv(args.active_dims),
            'postings_per_dim': parse_int_csv(args.postings_per_dim),
            'bm25_candidate_k': parse_int_csv(args.bm25_candidate_k),
            'device': args.device,
            'max_queries': args.max_queries,
        },
        'data': {
            'documents': len(documents),
            'queries': len(queries),
            'query_contexts': len(contexts),
            'doc_latents': len(doc_latents),
            'query_latents': len(query_latents),
            'bm25_terms': bm25_stats['dimensions'],
            'bm25_postings': bm25_stats['postings'],
            'sae_dims': len(postings_by_dim),
            'sae_postings': sum(len(rows) for rows in postings_by_dim.values()),
            'load_plus_eval_seconds': time.perf_counter() - started,
        },
        'baseline': {
            'bm25_full': summarize_quality(
                rankings=bm25_rankings,
                query_ids=query_ids,
                qrels=qrels,
            ),
        },
        'results': results,
        'recommended': choose_recommended(results),
    }
    write_json(args.output_dir / 'm103_postings_runtime_candidate_path.json', output)
    render_markdown(output, args.output_dir / 'summary.md')
    print(f'wrote M103 postings runtime candidate path -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
