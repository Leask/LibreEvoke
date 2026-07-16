#!/usr/bin/env python3
"""M1971 compact-dense correction over the frozen M190+BM25 hybrid.

The experiment keeps the qrels-free M190 latent posting and BM25 candidate
sources fixed. It adds a compact dense score only inside their candidate
union. Qrels are loaded after every representation and score row is built and
are used only to compute final retrieval metrics.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import sparse

import research_sae_m1970_compact_dense_cascade_oracle as base


@dataclass(frozen=True)
class SourceRows:
    rankings: tuple[np.ndarray, ...]
    scores: tuple[np.ndarray, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate compact dense correction of M190+BM25 fusion.',
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dense-documents', type=Path, required=True)
    parser.add_argument('--dense-queries', type=Path, required=True)
    parser.add_argument('--bm25-cache', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--m190-documents', type=Path, required=True)
    parser.add_argument('--m190-queries', type=Path, required=True)
    parser.add_argument('--m190-document-ids', type=Path, required=True)
    parser.add_argument('--m190-query-ids', type=Path, required=True)
    parser.add_argument('--projection-basis', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dimensions', default='256,512,768,1024')
    parser.add_argument(
        '--quantization',
        default='int4_row,int8_row,binary_hamming,binary_scaled',
    )
    parser.add_argument('--dense-weights', default='0.125,0.25,0.5')
    parser.add_argument('--protected-heads', default='0,20')
    parser.add_argument('--source-depth', type=int, default=1000)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--clearml-project', default='II42/M1971')
    parser.add_argument('--clearml-task', default='m1971-compact-dense-fusion')
    parser.add_argument('--no-clearml', action='store_true')
    return parser.parse_args()


def parse_float_csv(raw: str) -> tuple[float, ...]:
    values = tuple(sorted({float(value) for value in raw.split(',') if value}))
    if not values or min(values) < 0.0:
        raise ValueError('dense weights must contain non-negative values')
    return values


def parse_nonnegative_int_csv(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(value) for value in raw.split(',') if value}))
    if not values or min(values) < 0:
        raise ValueError('protected heads must contain non-negative values')
    return values


def positive_top_indices(scores: np.ndarray, *, top_k: int) -> np.ndarray:
    positive = np.flatnonzero(np.asarray(scores) > 0.0)
    if positive.size == 0:
        return np.empty(0, dtype=np.int64)
    local = base.top_indices(scores[positive], top_k=top_k)
    return positive[local].astype(np.int64, copy=False)


def build_source_rows(
    *,
    m190_documents: sparse.csr_matrix,
    m190_queries: sparse.csr_matrix,
    bm25: base.BM25Index,
    query_texts: Sequence[str],
    source_depth: int,
) -> tuple[SourceRows, SourceRows]:
    m190_rankings: list[np.ndarray] = []
    m190_score_rows: list[np.ndarray] = []
    bm25_rankings: list[np.ndarray] = []
    bm25_score_rows: list[np.ndarray] = []
    for row, query_text in enumerate(query_texts):
        raw = m190_documents @ m190_queries.getrow(row).transpose()
        scores = np.asarray(raw.toarray()).reshape(-1)
        ranking = positive_top_indices(scores, top_k=source_depth)
        m190_rankings.append(ranking)
        m190_score_rows.append(scores[ranking].astype(np.float32, copy=False))
        bm25_ranking, bm25_scores = bm25.search_scored(
            query_text,
            top_k=source_depth,
        )
        bm25_rankings.append(bm25_ranking)
        bm25_score_rows.append(bm25_scores)
        if (row + 1) % 100 == 0:
            base.log(f'fusion candidate queries={row + 1}/{len(query_texts)}')
    return (
        SourceRows(tuple(m190_rankings), tuple(m190_score_rows)),
        SourceRows(tuple(bm25_rankings), tuple(bm25_score_rows)),
    )


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if maximum == minimum:
        return np.ones(values.shape, dtype=np.float32)
    return (values - minimum) / (maximum - minimum)


def fixed_hybrid_rows(
    semantic: SourceRows,
    lexical: SourceRows,
    *,
    semantic_weight: float = 1.0,
    lexical_weight: float = 0.5,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    candidate_rows: list[np.ndarray] = []
    score_rows: list[np.ndarray] = []
    for sem_docs, sem_scores, lex_docs, lex_scores in zip(
        semantic.rankings,
        semantic.scores,
        lexical.rankings,
        lexical.scores,
    ):
        candidates = np.unique(np.concatenate((sem_docs, lex_docs))).astype(
            np.int64,
        )
        positions = {int(doc): index for index, doc in enumerate(candidates)}
        scores = np.zeros(candidates.shape[0], dtype=np.float32)
        for doc, value in zip(sem_docs, minmax(sem_scores)):
            scores[positions[int(doc)]] += semantic_weight * float(value)
        for doc, value in zip(lex_docs, minmax(lex_scores)):
            scores[positions[int(doc)]] += lexical_weight * float(value)
        candidate_rows.append(candidates)
        score_rows.append(scores)
    return candidate_rows, score_rows


def corrected_score_rows(
    baseline_rows: Sequence[np.ndarray],
    correction_rows: Sequence[np.ndarray],
    *,
    weight: float,
) -> list[np.ndarray]:
    return [
        np.asarray(baseline, dtype=np.float32) + weight * minmax(correction)
        for baseline, correction in zip(baseline_rows, correction_rows)
    ]


def corrected_rankings(
    candidate_rows: Sequence[np.ndarray],
    baseline_rows: Sequence[np.ndarray],
    correction_rows: Sequence[np.ndarray],
    *,
    weight: float,
    protected_head: int,
    top_k: int,
) -> list[np.ndarray]:
    rankings: list[np.ndarray] = []
    for candidates, baseline, correction in zip(
        candidate_rows,
        baseline_rows,
        correction_rows,
    ):
        combined = np.asarray(baseline, dtype=np.float32) + (
            weight * minmax(correction)
        )
        baseline_order = base.top_indices(baseline, top_k=len(candidates))
        head_size = min(protected_head, top_k, len(candidates))
        protected = baseline_order[:head_size]
        available = np.ones(len(candidates), dtype=bool)
        available[protected] = False
        tail = np.flatnonzero(available)
        tail_order = base.top_indices(
            combined[tail],
            top_k=max(top_k - head_size, 0),
        )
        local = np.concatenate((protected, tail[tail_order]))
        rankings.append(np.asarray(candidates, dtype=np.int64)[local])
    return rankings


def metric_delta(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        name: float(candidate[name]) - float(baseline[name])
        for name in base.METRIC_NAMES
    }


def storage_for_mode(
    documents: np.ndarray,
    *,
    mode: str,
) -> tuple[np.ndarray | base.QuantizedRows | base.BinaryRows, int]:
    if mode == 'float32':
        return documents, int(documents.shape[1] * 4)
    if mode == 'float16':
        return documents.astype(np.float16), int(documents.shape[1] * 2)
    if mode == 'int8_row':
        rows = base.quantize_rows(documents, bits=8)
        return rows, rows.bytes_per_row
    if mode == 'int4_row':
        rows = base.quantize_rows(documents, bits=4)
        return rows, rows.bytes_per_row
    if mode == 'binary_hamming':
        rows = base.binarize_rows(documents, scaled=False)
        return rows, rows.bytes_per_row
    if mode == 'binary_scaled':
        rows = base.binarize_rows(documents, scaled=True)
        return rows, rows.bytes_per_row
    raise ValueError(f'unsupported compact mode: {mode}')


def retrieval_metrics(
    rankings: Sequence[np.ndarray],
    *,
    dense_queries: base.EmbeddingRows,
    dense_documents: base.EmbeddingRows,
    qrels: dict[str, dict[str, float]],
) -> dict[str, float]:
    return base.evaluate_rankings(
        rankings,
        query_ids=dense_queries.ids,
        doc_ids=dense_documents.ids,
        qrels=qrels,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    dimensions = base.parse_int_csv(args.dimensions)
    modes = base.parse_str_csv(args.quantization)
    weights = parse_float_csv(args.dense_weights)
    protected_heads = parse_nonnegative_int_csv(args.protected_heads)
    allowed_modes = {
        'binary_hamming',
        'binary_scaled',
        'float16',
        'float32',
        'int4_row',
        'int8_row',
    }
    if set(modes) - allowed_modes:
        raise ValueError(f'unsupported modes: {set(modes) - allowed_modes}')
    if args.source_depth <= 0 or args.top_k <= 0:
        raise ValueError('source depth and top k must be positive')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    task = base.init_clearml(args)
    started = time.perf_counter()
    (
        dense_documents_raw,
        dense_queries_raw,
        m190_documents,
        m190_queries,
        bm25,
        qrels,
    ) = base.prepare_inputs(args)
    dense_documents = base.l2_normalize(dense_documents_raw.vectors)
    dense_queries = base.l2_normalize(dense_queries_raw.vectors)
    semantic, lexical = build_source_rows(
        m190_documents=m190_documents,
        m190_queries=m190_queries,
        bm25=bm25,
        query_texts=dense_queries_raw.texts,
        source_depth=args.source_depth,
    )
    candidates, baseline_score_rows = fixed_hybrid_rows(semantic, lexical)
    baseline_rankings = base.rank_candidates(
        candidates,
        baseline_score_rows,
        top_k=args.top_k,
    )
    baseline_metrics = retrieval_metrics(
        baseline_rankings,
        dense_queries=dense_queries_raw,
        dense_documents=dense_documents_raw,
        qrels=qrels,
    )
    full_dense_scores = base.dense_score_matrix(
        dense_queries,
        dense_documents,
        device=args.device,
    )
    full_dense_rankings = [
        base.top_indices(row, top_k=args.top_k)
        for row in full_dense_scores
    ]
    candidate_dense_rows = [
        full_dense_scores[row, indices]
        for row, indices in enumerate(candidates)
    ]
    dense_rerank = base.rank_candidates(
        candidates,
        candidate_dense_rows,
        top_k=args.top_k,
    )
    source_baselines = {
        'bm25': base.source_metrics(
            lexical.rankings,
            query_ids=dense_queries_raw.ids,
            doc_ids=dense_documents_raw.ids,
            qrels=qrels,
        ),
        'm190_latent': base.source_metrics(
            semantic.rankings,
            query_ids=dense_queries_raw.ids,
            doc_ids=dense_documents_raw.ids,
            qrels=qrels,
        ),
        'm190_latent_bm25_w050': baseline_metrics,
        'candidate_full_dense_rerank': retrieval_metrics(
            dense_rerank,
            dense_queries=dense_queries_raw,
            dense_documents=dense_documents_raw,
            qrels=qrels,
        ),
        'full_corpus_dense': retrieval_metrics(
            full_dense_rankings,
            dense_queries=dense_queries_raw,
            dense_documents=dense_documents_raw,
            qrels=qrels,
        ),
    }
    exact_correction: list[dict[str, Any]] = []
    for weight in weights:
        for protected_head in protected_heads:
            rankings = corrected_rankings(
                candidates,
                baseline_score_rows,
                candidate_dense_rows,
                weight=weight,
                protected_head=protected_head,
                top_k=args.top_k,
            )
            metrics = retrieval_metrics(
                rankings,
                dense_queries=dense_queries_raw,
                dense_documents=dense_documents_raw,
                qrels=qrels,
            )
            exact_correction.append(
                {
                    'dense_weight': weight,
                    'protected_head': protected_head,
                    'metrics': metrics,
                    'delta_vs_fixed_hybrid': metric_delta(
                        metrics,
                        baseline_metrics,
                    ),
                    'overlap_vs_full_dense_rerank@100': base.mean_overlap(
                        rankings,
                        dense_rerank,
                        k=100,
                    ),
                },
            )
    basis, explained_energy = base.load_principal_basis(
        args.projection_basis,
        dimensions=max(dimensions),
        report_dimensions=dimensions,
    )
    if basis.shape[0] != dense_documents.shape[1]:
        raise ValueError('shared basis and dense embedding widths differ')
    doc_projected = (dense_documents @ basis).astype(np.float32, copy=False)
    query_projected = (dense_queries @ basis).astype(np.float32, copy=False)
    mean_candidates = statistics.fmean(float(len(row)) for row in candidates)
    variants: list[dict[str, Any]] = []
    for dimension in dimensions:
        doc_values = doc_projected[:, :dimension]
        query_values = query_projected[:, :dimension]
        for mode in modes:
            storage, bytes_per_document = storage_for_mode(
                doc_values,
                mode=mode,
            )
            compact_rows: list[np.ndarray] = []
            latency_ms: list[float] = []
            correlations: list[float] = []
            for row, indices in enumerate(candidates):
                before = time.perf_counter_ns()
                scores = base.compact_scores(
                    storage,
                    query_values[row],
                    indices,
                    mode=mode,
                )
                latency_ms.append(
                    (time.perf_counter_ns() - before) / 1_000_000.0,
                )
                compact_rows.append(scores)
                correlations.append(
                    base.pearson(scores, candidate_dense_rows[row]),
                )
            compact_ranking = base.rank_candidates(
                candidates,
                compact_rows,
                top_k=args.top_k,
            )
            compact_metrics = retrieval_metrics(
                compact_ranking,
                dense_queries=dense_queries_raw,
                dense_documents=dense_documents_raw,
                qrels=qrels,
            )
            fused_rows: list[dict[str, Any]] = []
            for weight in weights:
                for protected_head in protected_heads:
                    rankings = corrected_rankings(
                        candidates,
                        baseline_score_rows,
                        compact_rows,
                        weight=weight,
                        protected_head=protected_head,
                        top_k=args.top_k,
                    )
                    metrics = retrieval_metrics(
                        rankings,
                        dense_queries=dense_queries_raw,
                        dense_documents=dense_documents_raw,
                        qrels=qrels,
                    )
                    delta = metric_delta(metrics, baseline_metrics)
                    fused_rows.append(
                        {
                            'dense_weight': weight,
                            'protected_head': protected_head,
                            'metrics': metrics,
                            'delta_vs_fixed_hybrid': delta,
                            'row_safe_at_0.002': min(delta.values()) >= -0.002,
                            'overlap_vs_full_dense_rerank@100': (
                                base.mean_overlap(
                                    rankings,
                                    dense_rerank,
                                    k=100,
                                )
                            ),
                        },
                    )
            variants.append(
                {
                    'dimension': dimension,
                    'quantization': mode,
                    'explained_document_energy': explained_energy[
                        str(dimension)
                    ],
                    'bytes_per_document_payload': bytes_per_document,
                    'mean_payload_bytes_per_query': (
                        mean_candidates * bytes_per_document
                    ),
                    'mean_candidate_score_pearson': statistics.fmean(
                        correlations,
                    ),
                    'score_latency_ms': {
                        'p50': float(np.percentile(latency_ms, 50)),
                        'p95': float(np.percentile(latency_ms, 95)),
                    },
                    'compact_dense_only': {
                        'metrics': compact_metrics,
                        'overlap_vs_full_dense_rerank@10': base.mean_overlap(
                            compact_ranking,
                            dense_rerank,
                            k=10,
                        ),
                        'overlap_vs_full_dense_rerank@100': base.mean_overlap(
                            compact_ranking,
                            dense_rerank,
                            k=100,
                        ),
                    },
                    'fixed_hybrid_plus_compact': fused_rows,
                },
            )
            base.log(
                f'fusion dim={dimension} mode={mode} '
                f'bytes/doc={bytes_per_document}'
            )
    payload = {
        'schema': 'm1971_compact_dense_fusion_oracle_v1',
        'dataset': args.dataset,
        'qrels_usage': 'final metrics only; no variant or weight selection',
        'candidate_policy': {
            'semantic': 'M190 latent BM25 top-k positive scores',
            'lexical': 'BM25 top-k positive scores',
            'source_depth': args.source_depth,
            'mean_candidates': mean_candidates,
            'candidate_upper_bound': base.candidate_upper_bound(
                candidates,
                query_ids=dense_queries_raw.ids,
                doc_ids=dense_documents_raw.ids,
                qrels=qrels,
            ),
        },
        'fixed_hybrid': {
            'fusion': 'per-source minmax score sum',
            'semantic_weight': 1.0,
            'bm25_weight': 0.5,
        },
        'compact_dense': {
            'basis': str(args.projection_basis),
            'basis_supervision': 'shared documents only, no qrels',
            'dense_weights': list(weights),
            'protected_heads': list(protected_heads),
            'explained_document_energy': explained_energy,
        },
        'counts': {
            'documents': len(dense_documents_raw.ids),
            'queries': len(dense_queries_raw.ids),
        },
        'source_baselines': source_baselines,
        'exact_dense_correction_ceiling': exact_correction,
        'variants': variants,
        'elapsed_seconds': time.perf_counter() - started,
    }
    args.output_dir.mkdir(parents=False, exist_ok=False)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        markdown_report(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1971-summary', artifact_object=payload)
        task.close()
    return payload


def markdown_report(payload: dict[str, Any]) -> str:
    baseline = payload['source_baselines']['m190_latent_bm25_w050']
    lines = [
        '# M1971 compact dense fusion oracle',
        '',
        f"- Dataset: `{payload['dataset']}`",
        f"- Mean candidate count: `{payload['candidate_policy']['mean_candidates']:.1f}`",
        f"- Candidate upper bound: `{payload['candidate_policy']['candidate_upper_bound']:.6f}`",
        '- Qrels usage: final metrics only; variants are not selected by qrels.',
        '',
        '## Frozen source baselines',
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, metrics in payload['source_baselines'].items():
        lines.append(
            f"| {name} | {metrics['ndcg@10']:.6f} | "
            f"{metrics['map@100']:.6f} | {metrics['recall@100']:.6f} | "
            f"{metrics['mrr@20']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## Compact correction matrix',
            '',
            '| Dim | Mode | Bytes/doc | Weight | Protected | dNDCG | dMAP | dRecall | dMRR | Safe | p95 ms |',
            '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |',
        ],
    )
    for variant in payload['variants']:
        for fused in variant['fixed_hybrid_plus_compact']:
            delta = fused['delta_vs_fixed_hybrid']
            lines.append(
                f"| {variant['dimension']} | {variant['quantization']} | "
                f"{variant['bytes_per_document_payload']} | "
                f"{fused['dense_weight']:.3f} | "
                f"{fused['protected_head']} | "
                f"{delta['ndcg@10']:+.6f} | {delta['map@100']:+.6f} | "
                f"{delta['recall@100']:+.6f} | {delta['mrr@20']:+.6f} | "
                f"{'yes' if fused['row_safe_at_0.002'] else 'no'} | "
                f"{variant['score_latency_ms']['p95']:.4f} |"
            )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            (
                'Dense overlap is diagnostic, not a promotion gate. The '
                'product gate is final hybrid quality relative to the frozen '
                'M190 latent plus BM25 baseline, together with payload and '
                'measured candidate-scoring latency.'
            ),
            '',
            (
                f"Frozen baseline: NDCG={baseline['ndcg@10']:.6f}, "
                f"MAP={baseline['map@100']:.6f}, "
                f"Recall={baseline['recall@100']:.6f}, "
                f"MRR={baseline['mrr@20']:.6f}."
            ),
            '',
        ],
    )
    return '\n'.join(lines)


def main() -> None:
    payload = run(parse_args())
    print(
        json.dumps(
            {
                'dataset': payload['dataset'],
                'variants': len(payload['variants']),
            },
            sort_keys=True,
        ),
    )


if __name__ == '__main__':
    main()
