#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from benchmark_pg18_matrix import DEFAULT_DATASETS_DIR, OFFICIAL_ORDER
from benchmark_pg18_quality_matrix import (
    average_precision_at,
    ndcg_at,
    recall_at,
)
from benchmark_sae_quality_matrix import (
    DEFAULT_SNOWFLAKE_MODEL,
    prepare_dataset,
)
from research_sae_common import (
    EmbeddingRecord,
    bm25_rankings,
    dense_rankings,
    load_embedding_records,
    load_latent_records,
    tokenize,
    write_json,
)
from research_sae_text_atom_train import DEFAULT_DATA_ROOT
from research_sae_unified_payload_export import (
    PayloadConfig,
    build_payload,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


MetricRow = dict[str, float]
Rankings = dict[str, list[tuple[str, float]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Diagnose text-atom misses across BM25, dense, full sparse, '
            'and native active-row candidate traversal.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets-dir', type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument('--datasets', nargs='+', default=OFFICIAL_ORDER)
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--active-run', default='doc-88-query-96')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--student-sae-weight', type=float, default=0.25)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', default='plain')
    parser.add_argument('--native-sae-active-dims', type=int, default=8)
    parser.add_argument('--native-sae-postings-per-dim', type=int, default=128)
    parser.add_argument('--native-bm25-postings-per-term', type=int, default=64)
    parser.add_argument('--native-bm25-candidate-k', type=int, default=200)
    parser.add_argument('--native-bm25-active-terms', type=int, default=0)
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-dim', type=int, default=768)
    parser.add_argument('--embedding-batch-size', type=int, default=16)
    parser.add_argument('--max-docs', type=int, default=2000)
    parser.add_argument('--max-queries', type=int, default=100)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--rebuild-data', action='store_true')
    parser.add_argument('--sample-examples', type=int, default=8)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def ensure_dataset_data(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[list[EmbeddingRecord], list[EmbeddingRecord], dict[str, dict[str, float]]]:
    output_dir = args.data_root / dataset
    return prepare_dataset(
        dataset=dataset,
        dataset_dir=args.datasets_dir / dataset,
        output_dir=output_dir,
        args=args,
    )


def mrr_at(ranked_ids: list[str], qrel: dict[str, float], k: int) -> float:
    for index, doc_id in enumerate(ranked_ids[:k], start=1):
        if qrel.get(doc_id, 0.0) > 0.0:
            return 1.0 / float(index)
    return 0.0


def per_query_metrics(ranked_ids: list[str], qrel: dict[str, float]) -> MetricRow:
    return {
        'recall@100': recall_at(ranked_ids, qrel, 100) or 0.0,
        'mrr@20': mrr_at(ranked_ids, qrel, 20),
        'ndcg@10': ndcg_at(ranked_ids, qrel, 10) or 0.0,
        'map@100': average_precision_at(ranked_ids, qrel, 100) or 0.0,
    }


def summarize_metric_rows(rows: Sequence[MetricRow]) -> MetricRow:
    if not rows:
        return {
            'queries': 0.0,
            'recall@100': 0.0,
            'mrr@20': 0.0,
            'ndcg@10': 0.0,
            'map@100': 0.0,
        }
    return {
        'queries': float(len(rows)),
        'recall@100': statistics.fmean(row['recall@100'] for row in rows),
        'mrr@20': statistics.fmean(row['mrr@20'] for row in rows),
        'ndcg@10': statistics.fmean(row['ndcg@10'] for row in rows),
        'map@100': statistics.fmean(row['map@100'] for row in rows),
    }


def top_ids(rows: list[tuple[str, float]], k: int) -> list[str]:
    return [doc_id for doc_id, _score in rows[:k]]


def query_labels(
    *,
    query: EmbeddingRecord,
    bm25_recall: float,
    dense_recall: float,
) -> list[str]:
    token_count = len(tokenize(query.text))
    labels = ['all']
    if token_count <= 3:
        labels.append('short_query')
    if token_count >= 8:
        labels.append('long_query')
    if bm25_recall >= dense_recall + 0.2 and bm25_recall > 0.0:
        labels.append('lexical_heavy')
    elif dense_recall >= bm25_recall + 0.2 and dense_recall > 0.0:
        labels.append('semantic_heavy')
    else:
        labels.append('balanced_or_hard')
    return labels


def query_category(
    *,
    bm25_hit: bool,
    dense_hit: bool,
    student_hit: bool,
    native_hit: bool,
) -> str:
    if native_hit:
        if not student_hit:
            return 'native_only_or_weight_shift'
        if not bm25_hit and dense_hit:
            return 'semantic_recovered'
        if bm25_hit:
            return 'covered'
        return 'native_hit_without_bm25_dense'
    if student_hit:
        return 'native_traversal_loss'
    if dense_hit:
        return 'student_encoder_loss'
    if bm25_hit:
        return 'lexical_regression'
    return 'teacher_or_qrels_hard_miss'


def validate_latent_ids(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    doc_latents: Sequence[Any],
    query_latents: Sequence[Any],
    dataset: str,
) -> None:
    doc_ids = {row.record_id for row in documents}
    query_ids = {row.record_id for row in queries}
    missing_docs = [row.record_id for row in doc_latents if row.record_id not in doc_ids]
    missing_queries = [
        row.record_id for row in query_latents if row.record_id not in query_ids
    ]
    if missing_docs or missing_queries:
        raise ValueError(
            f'{dataset}: latent/data id mismatch '
            f'docs={len(missing_docs)} queries={len(missing_queries)}'
        )


def student_full_rankings(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    doc_latents: Sequence[Any],
    query_latents: Sequence[Any],
    args: argparse.Namespace,
) -> Rankings:
    bm25_postings, _bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, _sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    return run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights={
            'bm25': args.bm25_weight,
            'sae': args.student_sae_weight,
        },
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']


def native_active_rankings(
    *,
    documents: list[EmbeddingRecord],
    queries: list[EmbeddingRecord],
    doc_latents: Sequence[Any],
    query_latents: Sequence[Any],
    args: argparse.Namespace,
) -> tuple[Rankings, list[dict[str, float]]]:
    payload = build_payload(
        documents=documents,
        queries=queries,
        doc_latents=list(doc_latents),
        query_latents=list(query_latents),
        score_mode=args.score_mode,
        bm25_mode=args.bm25_mode,
        sae_query_max_df_ratio=1.0,
        config=PayloadConfig(
            top_k=args.top_k,
            bm25_weight=args.bm25_weight,
            sae_weight=args.student_sae_weight,
            sae_active_dims=args.native_sae_active_dims,
            sae_postings_per_dim=args.native_sae_postings_per_dim,
            bm25_active_terms=args.native_bm25_active_terms,
            bm25_postings_per_term=args.native_bm25_postings_per_term,
            bm25_candidate_k=args.native_bm25_candidate_k,
        ),
    )
    return payload.rankings, payload.traces


def add_example(
    examples: dict[str, list[dict[str, Any]]],
    *,
    category: str,
    limit: int,
    row: dict[str, Any],
) -> None:
    bucket = examples[category]
    if len(bucket) < limit:
        bucket.append(row)


def evaluate_dataset(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    documents, queries, qrels = ensure_dataset_data(dataset=dataset, args=args)
    active_dir = args.eval_dir / args.active_run / dataset
    doc_latents = load_latent_records(active_dir / 'student_doc_latents.jsonl')
    query_latents = load_latent_records(active_dir / 'student_query_latents.jsonl')
    validate_latent_ids(
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        dataset=dataset,
    )

    bm25 = bm25_rankings(documents, queries, top_k=args.top_k)
    dense = dense_rankings(documents, queries, top_k=args.top_k)
    student_full = student_full_rankings(
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        args=args,
    )
    native, traces = native_active_rankings(
        documents=list(documents),
        queries=list(queries),
        doc_latents=doc_latents,
        query_latents=query_latents,
        args=args,
    )

    source_metrics: dict[str, list[MetricRow]] = defaultdict(list)
    category_counts: dict[str, int] = defaultdict(int)
    label_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    label_metrics: dict[str, dict[str, list[MetricRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    query_rows: list[dict[str, Any]] = []
    trace_by_query = {
        query.record_id: traces[index]
        for index, query in enumerate(queries)
        if index < len(traces)
    }

    queries_by_id = {query.record_id: query for query in queries}
    for query_id, qrel in qrels.items():
        query = queries_by_id[query_id]
        ranked = {
            'bm25': top_ids(bm25.get(query_id, []), args.top_k),
            'dense': top_ids(dense.get(query_id, []), args.top_k),
            'student_full': top_ids(student_full.get(query_id, []), args.top_k),
            'native_active': top_ids(native.get(query_id, []), args.top_k),
        }
        metrics = {
            source: per_query_metrics(ids, qrel)
            for source, ids in ranked.items()
        }
        for source, row in metrics.items():
            source_metrics[source].append(row)

        bm25_hit = metrics['bm25']['recall@100'] > 0.0
        dense_hit = metrics['dense']['recall@100'] > 0.0
        student_hit = metrics['student_full']['recall@100'] > 0.0
        native_hit = metrics['native_active']['recall@100'] > 0.0
        category = query_category(
            bm25_hit=bm25_hit,
            dense_hit=dense_hit,
            student_hit=student_hit,
            native_hit=native_hit,
        )
        category_counts[category] += 1

        labels = query_labels(
            query=query,
            bm25_recall=metrics['bm25']['recall@100'],
            dense_recall=metrics['dense']['recall@100'],
        )
        for label in labels:
            label_counts[label][category] += 1
            for source, row in metrics.items():
                label_metrics[label][source].append(row)

        query_rows.append(
            {
                'dataset': dataset,
                'query_id': query_id,
                'category': category,
                'labels': labels,
                'metrics': metrics,
            }
        )
        add_example(
            examples,
            category=category,
            limit=args.sample_examples,
            row={
                'dataset': dataset,
                'query_id': query_id,
                'query_text': query.text,
                'labels': labels,
                'relevant_ids': [
                    doc_id
                    for doc_id, score in qrel.items()
                    if score > 0.0
                ],
                'metrics': metrics,
                'top5': {
                    source: ranked[source][:5]
                    for source in ranked
                },
                'trace': trace_by_query.get(query_id, {}),
            },
        )

    mean_trace: dict[str, float] = {}
    if traces:
        keys = sorted({key for trace in traces for key in trace})
        for key in keys:
            mean_trace[key] = statistics.fmean(
                float(trace.get(key) or 0.0)
                for trace in traces
            )

    return {
        'dataset': dataset,
        'queries': len(qrels),
        'sources': {
            source: summarize_metric_rows(rows)
            for source, rows in sorted(source_metrics.items())
        },
        'category_counts': dict(sorted(category_counts.items())),
        'label_category_counts': {
            label: dict(sorted(counts.items()))
            for label, counts in sorted(label_counts.items())
        },
        'label_sources': {
            label: {
                source: summarize_metric_rows(rows)
                for source, rows in sorted(source_rows.items())
            }
            for label, source_rows in sorted(label_metrics.items())
        },
        'native_trace': mean_trace,
        'query_rows': query_rows,
        'examples': dict(examples),
    }


def weighted_macro_sources(results: dict[str, Any]) -> dict[str, MetricRow]:
    accum: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            'queries': 0.0,
            'recall@100': 0.0,
            'mrr@20': 0.0,
            'ndcg@10': 0.0,
            'map@100': 0.0,
        }
    )
    for result in results.values():
        for source, row in result['sources'].items():
            queries = float(row['queries'])
            accum[source]['queries'] += queries
            for metric in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100'):
                accum[source][metric] += queries * float(row[metric])
    for row in accum.values():
        queries = max(1.0, row['queries'])
        for metric in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100'):
            row[metric] /= queries
    return dict(sorted(accum.items()))


def weighted_macro_categories(results: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for result in results.values():
        for category, value in result['category_counts'].items():
            counts[category] += int(value)
    return dict(sorted(counts.items()))


def weighted_macro_label_categories(
    results: dict[str, Any],
) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for result in results.values():
        for label, rows in result['label_category_counts'].items():
            for category, value in rows.items():
                counts[label][category] += int(value)
    return {
        label: dict(sorted(rows.items()))
        for label, rows in sorted(counts.items())
    }


def aggregate_examples(results: dict[str, Any], limit: int) -> dict[str, list[dict[str, Any]]]:
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results.values():
        for category, rows in result['examples'].items():
            for row in rows:
                add_example(
                    examples,
                    category=category,
                    limit=limit,
                    row=row,
                )
    return dict(sorted(examples.items()))


def render_table_row(label: str, row: MetricRow) -> str:
    return (
        f'| `{label}` | {row["queries"]:.0f} | '
        f'{row["recall@100"]:.4f} | {row["mrr@20"]:.4f} | '
        f'{row["ndcg@10"]:.4f} | {row["map@100"]:.4f} |'
    )


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Text-Atom Miss Taxonomy Report',
        '',
        'This report separates retrieval loss into lexical baseline, dense '
        'ceiling, full sparse student, and native active-row candidate '
        'traversal. It is intended to decide whether the next step should be '
        'more training or engine/product integration.',
        '',
        '## Macro Source Metrics',
        '',
        '| Source | Queries | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in payload['macro_sources'].items():
        lines.append(render_table_row(source, row))

    lines.extend(
        [
            '',
            '## Macro Miss Categories',
            '',
            '| Category | Queries | Share |',
            '| --- | ---: | ---: |',
        ]
    )
    total_queries = max(1, sum(payload['macro_categories'].values()))
    for category, count in payload['macro_categories'].items():
        lines.append(
            f'| `{category}` | {count} | {count / total_queries:.4f} |'
        )

    lines.extend(
        [
            '',
            '## Query-Slice Category Counts',
            '',
            '| Slice | Category | Queries |',
            '| --- | --- | ---: |',
        ]
    )
    for label, rows in payload['macro_label_categories'].items():
        for category, count in rows.items():
            lines.append(f'| `{label}` | `{category}` | {count} |')

    lines.extend(
        [
            '',
            '## Dataset Source Metrics',
            '',
            '| Dataset | Source | Queries | Recall@100 | MRR@20 | '
            'NDCG@10 | MAP@100 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset, result in payload['datasets'].items():
        for source, row in result['sources'].items():
            lines.append(
                f'| `{dataset}` | `{source}` | {row["queries"]:.0f} | '
                f'{row["recall@100"]:.4f} | {row["mrr@20"]:.4f} | '
                f'{row["ndcg@10"]:.4f} | {row["map@100"]:.4f} |'
            )

    lines.extend(
        [
            '',
            '## Sample Misses',
            '',
        ]
    )
    for category, rows in payload['examples'].items():
        lines.append(f'### {category}')
        lines.append('')
        if not rows:
            lines.append('No examples captured.')
            lines.append('')
            continue
        for row in rows:
            lines.append(
                f"- `{row['dataset']}` `{row['query_id']}` "
                f"{row['query_text'][:180]}"
            )
            lines.append(
                f"  - labels: `{', '.join(row['labels'])}`; "
                f"relevant: `{', '.join(row['relevant_ids'][:5])}`"
            )
            metric_bits = []
            for source, metrics in row['metrics'].items():
                metric_bits.append(
                    f"{source}=R{metrics['recall@100']:.2f}/"
                    f"N{metrics['ndcg@10']:.2f}"
                )
            lines.append(f"  - metrics: {'; '.join(metric_bits)}")
            trace = row.get('trace') or {}
            if trace:
                lines.append(
                    '  - native trace: '
                    f"candidates={trace.get('candidate_docs', 0):.0f}; "
                    f"sae_posts={trace.get('sae_postings', 0):.0f}; "
                    f"bm25_posts={trace.get('bm25_postings', 0):.0f}"
                )
        lines.append('')

    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        dataset: evaluate_dataset(dataset=dataset, args=args)
        for dataset in args.datasets
    }
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'eval_dir': str(args.eval_dir),
            'active_run': args.active_run,
            'datasets': args.datasets,
            'top_k': args.top_k,
            'bm25_weight': args.bm25_weight,
            'student_sae_weight': args.student_sae_weight,
            'native_sae_active_dims': args.native_sae_active_dims,
            'native_sae_postings_per_dim': args.native_sae_postings_per_dim,
            'native_bm25_postings_per_term': args.native_bm25_postings_per_term,
            'native_bm25_candidate_k': args.native_bm25_candidate_k,
        },
        'macro_sources': weighted_macro_sources(results),
        'macro_categories': weighted_macro_categories(results),
        'macro_label_categories': weighted_macro_label_categories(results),
        'datasets': results,
        'examples': aggregate_examples(results, args.sample_examples),
    }
    write_json(args.output_dir / 'miss_taxonomy.json', payload)
    render_markdown(payload, args.output_dir / 'miss_taxonomy.md')
    print(f'wrote miss taxonomy -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
