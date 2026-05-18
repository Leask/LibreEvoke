#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    dense_rankings,
    ensure_dir,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    load_sae_model,
    qrels_from_queries,
    tokenize,
    write_embedding_records,
    write_json,
    write_latent_records,
)
from research_sae_encode import encode_latents
from research_sae_export_embeddings import (
    DEFAULT_SNOWFLAKE_MODEL,
    embed_texts,
)
from research_sae_text_atom_train import (
    DEFAULT_DATA_ROOT,
)
from research_sae_unified_sparse_eval import (
    Postings,
    Rankings,
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m29/prefix-diagnostic'
DEFAULT_CACHE_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm29-prefix-diagnostic-cache'
)
DEFAULT_STUDENT_RUN = (
    REPO_ROOT
    / 'results/sae/text-atoms/full15-shared-dense-budget16-w0p04-token-char'
)
METRIC_KEYS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
DEFAULT_DATASETS = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M29 prefix-aware teacher diagnostic. This compares Snowflake '
            'prefixed, raw no-prefix, and blended query distributions before '
            'running ranking-first text-to-atoms training.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_16384_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--cache-root', type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-batch-size', type=int, default=64)
    parser.add_argument('--encode-batch-size', type=int, default=256)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--student-sae-weight', type=float, default=0.75)
    parser.add_argument('--student-run', type=Path, default=DEFAULT_STUDENT_RUN)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--rebuild-embeddings', action='store_true')
    parser.add_argument('--rebuild-latents', action='store_true')
    return parser.parse_args()


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def l2(vector: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def blend_embeddings(
    *,
    prefixed: Sequence[EmbeddingRecord],
    raw: Sequence[EmbeddingRecord],
) -> list[EmbeddingRecord]:
    raw_by_id = {row.record_id: row for row in raw}
    output: list[EmbeddingRecord] = []
    for row in prefixed:
        raw_row = raw_by_id[row.record_id]
        vector = l2(row.embedding) + l2(raw_row.embedding)
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector = vector / norm
        output.append(
            EmbeddingRecord(
                record_id=row.record_id,
                text=row.text,
                embedding=[float(value) for value in vector],
                relevant_ids=row.relevant_ids,
                metadata={
                    **(row.metadata or {}),
                    'm29_query_distribution': 'mixed_or_blended_query',
                },
            )
        )
    return output


def ensure_raw_queries(
    *,
    dataset: str,
    queries: Sequence[EmbeddingRecord],
    args: argparse.Namespace,
) -> list[EmbeddingRecord]:
    output = (
        args.cache_root
        / args.teacher_run
        / dataset
        / 'raw_query_no_prefix_queries.jsonl'
    )
    if output.exists() and not args.rebuild_embeddings:
        return load_embedding_records(output)

    output_dim = len(queries[0].embedding)
    vectors = embed_texts(
        [row.text for row in queries],
        model_name=args.embedding_model,
        batch_size=args.embedding_batch_size,
        query=False,
        output_dim=output_dim,
    )
    records = [
        EmbeddingRecord(
            record_id=row.record_id,
            text=row.text,
            embedding=vector,
            relevant_ids=row.relevant_ids,
            metadata={
                **(row.metadata or {}),
                'm29_query_distribution': 'raw_query_no_prefix',
            },
        )
        for row, vector in zip(queries, vectors)
    ]
    ensure_dir(output.parent)
    write_embedding_records(output, records)
    return records


def ensure_mixed_queries(
    *,
    dataset: str,
    prefixed: Sequence[EmbeddingRecord],
    raw: Sequence[EmbeddingRecord],
    args: argparse.Namespace,
) -> list[EmbeddingRecord]:
    output = (
        args.cache_root
        / args.teacher_run
        / dataset
        / 'mixed_or_blended_query_queries.jsonl'
    )
    if output.exists() and not args.rebuild_embeddings:
        return load_embedding_records(output)
    records = blend_embeddings(prefixed=prefixed, raw=raw)
    ensure_dir(output.parent)
    write_embedding_records(output, records)
    return records


def ensure_variant_latents(
    *,
    dataset: str,
    variant: str,
    records: Sequence[EmbeddingRecord],
    model: Any,
    args: argparse.Namespace,
) -> list[LatentRecord]:
    output = (
        args.cache_root
        / args.teacher_run
        / dataset
        / f'{variant}_query_latents.jsonl'
    )
    density_output = (
        args.cache_root
        / args.teacher_run
        / dataset
        / f'{variant}_density.json'
    )
    if output.exists() and not args.rebuild_latents:
        return load_latent_records(output)
    latents = encode_latents(
        records,
        model,
        batch_size=args.encode_batch_size,
        normalize='l2',
        device=args.device,
    )
    write_latent_records(output, latents)
    write_json(
        density_output,
        {
            'records': len(latents),
            'mean_active_dims': statistics.fmean(
                len(row.dimensions) for row in latents
            ) if latents else 0.0,
            'unique_dimensions': len(
                {dim for row in latents for dim in row.dimensions}
            ),
        },
    )
    return latents


def metric_row(
    rankings: Rankings,
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
) -> dict[str, float]:
    query_ids = [row.record_id for row in queries]
    set_qrels = qrels_from_queries(queries)
    quality = quality_metrics(rankings, query_ids, quality_qrels)
    research = evaluate_rankings(rankings, set_qrels, ks=(20, 100))
    return {
        'recall@100': float(research.get('recall_at_100', 0.0)),
        'mrr@20': float(research.get('mrr_at_20', 0.0)),
        'ndcg@10': float(quality['metrics'].get('ndcg@10') or 0.0),
        'map@100': float(quality['metrics'].get('map@100') or 0.0),
    }


def query_style_buckets(
    *,
    queries: Sequence[EmbeddingRecord],
    bm25: Rankings,
    dense_prefixed: Rankings,
) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {
        'question_like': [],
        'keyword_like': [],
        'long_query': [],
        'lexical_heavy': [],
        'semantic_heavy': [],
        'balanced_or_hard': [],
    }
    question_starts = {
        'what', 'why', 'how', 'which', 'when', 'where', 'who', 'whom',
        'whose', 'does', 'do', 'did', 'is', 'are', 'can', 'could',
        'should', 'would',
    }
    for query in queries:
        tokens = tokenize(query.text)
        token_set = set(tokens)
        relevant = set(query.relevant_ids or [])
        bm25_hit = any(doc_id in relevant for doc_id, _ in bm25.get(query.record_id, []))
        dense_hit = any(
            doc_id in relevant
            for doc_id, _ in dense_prefixed.get(query.record_id, [])
        )
        if '?' in query.text or (tokens and tokens[0] in question_starts):
            buckets['question_like'].append(query.record_id)
        if len(tokens) <= 6 and '?' not in query.text:
            buckets['keyword_like'].append(query.record_id)
        if len(tokens) >= 32:
            buckets['long_query'].append(query.record_id)
        if bm25_hit and not dense_hit:
            buckets['lexical_heavy'].append(query.record_id)
        elif dense_hit and not bm25_hit:
            buckets['semantic_heavy'].append(query.record_id)
        else:
            del token_set
            buckets['balanced_or_hard'].append(query.record_id)
    return buckets


def filter_rankings(rankings: Rankings, query_ids: set[str]) -> Rankings:
    return {
        query_id: rows
        for query_id, rows in rankings.items()
        if query_id in query_ids
    }


def filter_qrels(
    qrels: dict[str, dict[str, float]],
    query_ids: set[str],
) -> dict[str, dict[str, float]]:
    return {
        query_id: row
        for query_id, row in qrels.items()
        if query_id in query_ids
    }


def filter_queries(
    queries: Sequence[EmbeddingRecord],
    query_ids: set[str],
) -> list[EmbeddingRecord]:
    return [row for row in queries if row.record_id in query_ids]


def bucket_metrics(
    *,
    rankings_by_source: dict[str, Rankings],
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
    buckets: dict[str, list[str]],
) -> dict[str, dict[str, dict[str, float]]]:
    output: dict[str, dict[str, dict[str, float]]] = {}
    for bucket, ids in buckets.items():
        id_set = set(ids)
        if not id_set:
            continue
        bucket_queries = filter_queries(queries, id_set)
        bucket_qrels = filter_qrels(quality_qrels, id_set)
        output[bucket] = {
            source: metric_row(
                filter_rankings(rankings, id_set),
                bucket_queries,
                bucket_qrels,
            )
            for source, rankings in rankings_by_source.items()
        }
    return output


def trace_candidate_counts(
    *,
    queries: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    bm25_postings: Postings,
    sae_postings: Postings,
) -> dict[str, float]:
    latent_by_id = {row.record_id: row for row in query_latents}
    candidate_counts: list[int] = []
    bm25_postings_touched: list[int] = []
    sae_postings_touched: list[int] = []
    for query in queries:
        candidates: set[int] = set()
        bm25_count = 0
        for term in set(tokenize(query.text)):
            rows = bm25_postings.get(('bm25', term), [])
            bm25_count += len(rows)
            candidates.update(doc_index for doc_index, _score in rows)
        sae_count = 0
        latent = latent_by_id.get(query.record_id)
        if latent is not None:
            for dim in latent.dimensions:
                rows = sae_postings.get(('sae', str(dim)), [])
                sae_count += len(rows)
                candidates.update(doc_index for doc_index, _score in rows)
        candidate_counts.append(len(candidates))
        bm25_postings_touched.append(bm25_count)
        sae_postings_touched.append(sae_count)
    return {
        'candidate_docs': statistics.fmean(candidate_counts) if candidate_counts else 0.0,
        'bm25_postings': statistics.fmean(bm25_postings_touched)
        if bm25_postings_touched else 0.0,
        'sae_postings': statistics.fmean(sae_postings_touched)
        if sae_postings_touched else 0.0,
    }


def evaluate_dataset(
    *,
    dataset: str,
    model: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    dataset_dir = args.data_root / dataset
    teacher_dir = dataset_dir / args.teacher_run
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    prefixed_latents = load_latent_records(teacher_dir / 'query_latents.jsonl')
    raw_queries = ensure_raw_queries(dataset=dataset, queries=queries, args=args)
    mixed_queries = ensure_mixed_queries(
        dataset=dataset,
        prefixed=queries,
        raw=raw_queries,
        args=args,
    )
    raw_latents = ensure_variant_latents(
        dataset=dataset,
        variant='raw_query_no_prefix',
        records=raw_queries,
        model=model,
        args=args,
    )
    mixed_latents = ensure_variant_latents(
        dataset=dataset,
        variant='mixed_or_blended_query',
        records=mixed_queries,
        model=model,
        args=args,
    )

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
    postings: Postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    weights = {'bm25': args.bm25_weight, 'sae': args.sae_weight}

    dense_prefixed = dense_rankings(documents, queries, top_k=args.top_k)
    dense_raw = dense_rankings(documents, raw_queries, top_k=args.top_k)
    dense_mixed = dense_rankings(documents, mixed_queries, top_k=args.top_k)
    teacher_prefixed = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=prefixed_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights=weights,
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']
    teacher_raw = run_unified_sparse(
        documents=documents,
        queries=raw_queries,
        query_latents=raw_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights=weights,
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']
    teacher_mixed = run_unified_sparse(
        documents=documents,
        queries=mixed_queries,
        query_latents=mixed_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights=weights,
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']

    bm25_rank = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=prefixed_latents,
        postings=bm25_postings,
        combos=(('bm25',),),
        weights={'bm25': args.bm25_weight},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25']
    rankings_by_source = {
        'bm25': bm25_rank,
        'dense_prefixed_query': dense_prefixed,
        'dense_raw_query_no_prefix': dense_raw,
        'dense_mixed_or_blended_query': dense_mixed,
        'teacher_prefixed_query': teacher_prefixed,
        'teacher_raw_query_no_prefix': teacher_raw,
        'teacher_mixed_or_blended_query': teacher_mixed,
    }

    student_doc_path = args.student_run / dataset / 'student_doc_latents.jsonl'
    student_query_path = args.student_run / dataset / 'student_query_latents.jsonl'
    if student_doc_path.exists() and student_query_path.exists():
        student_doc_latents = load_latent_records(student_doc_path)
        student_query_latents = load_latent_records(student_query_path)
        student_sae_postings, _student_stats = build_sae_postings(
            student_doc_latents,
            score_mode=args.score_mode,
        )
        student_postings: Postings = {}
        student_postings.update(bm25_postings)
        student_postings.update(student_sae_postings)
        rankings_by_source['current_best_text_student'] = run_unified_sparse(
            documents=documents,
            queries=queries,
            query_latents=student_query_latents,
            postings=student_postings,
            combos=(('bm25', 'sae'),),
            weights={'bm25': args.bm25_weight, 'sae': args.student_sae_weight},
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['bm25+sae']

    metrics = {
        source: metric_row(rankings, queries, quality_qrels)
        for source, rankings in rankings_by_source.items()
    }
    buckets = query_style_buckets(
        queries=queries,
        bm25=bm25_rank,
        dense_prefixed=dense_prefixed,
    )
    traces = {
        'teacher_prefixed_query': trace_candidate_counts(
            queries=queries,
            query_latents=prefixed_latents,
            bm25_postings=bm25_postings,
            sae_postings=sae_postings,
        ),
        'teacher_raw_query_no_prefix': trace_candidate_counts(
            queries=raw_queries,
            query_latents=raw_latents,
            bm25_postings=bm25_postings,
            sae_postings=sae_postings,
        ),
        'teacher_mixed_or_blended_query': trace_candidate_counts(
            queries=mixed_queries,
            query_latents=mixed_latents,
            bm25_postings=bm25_postings,
            sae_postings=sae_postings,
        ),
    }
    return {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(row) for row in quality_qrels.values()),
        },
        'index': {'bm25': bm25_stats, 'sae': sae_stats},
        'metrics': metrics,
        'bucket_counts': {bucket: len(ids) for bucket, ids in buckets.items()},
        'bucket_metrics': bucket_metrics(
            rankings_by_source=rankings_by_source,
            queries=queries,
            quality_qrels=quality_qrels,
            buckets=buckets,
        ),
        'physical': traces,
    }


def mean_metrics(
    results: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    sources = sorted(
        {
            source
            for result in results.values()
            for source in result['metrics']
        }
    )
    output: dict[str, dict[str, float]] = {}
    for source in sources:
        output[source] = {}
        for metric in METRIC_KEYS:
            values = [
                result['metrics'][source][metric]
                for result in results.values()
                if source in result['metrics']
            ]
            output[source][metric] = statistics.fmean(values) if values else 0.0
    return output


def mean_physical(
    results: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    sources = sorted(
        {
            source
            for result in results.values()
            for source in result['physical']
        }
    )
    output: dict[str, dict[str, float]] = {}
    for source in sources:
        output[source] = {}
        keys = ['candidate_docs', 'bm25_postings', 'sae_postings']
        for key in keys:
            values = [
                result['physical'][source][key]
                for result in results.values()
                if source in result['physical']
            ]
            output[source][key] = statistics.fmean(values) if values else 0.0
    return output


def mean_bucket_counts(
    results: dict[str, dict[str, Any]],
) -> dict[str, float]:
    buckets = sorted(
        {
            bucket
            for result in results.values()
            for bucket in result['bucket_counts']
        }
    )
    return {
        bucket: statistics.fmean(
            result['bucket_counts'].get(bucket, 0)
            for result in results.values()
        )
        for bucket in buckets
    }


def mean_bucket_metrics(
    results: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, float]]]:
    buckets = sorted(
        {
            bucket
            for result in results.values()
            for bucket in result['bucket_metrics']
        }
    )
    output: dict[str, dict[str, dict[str, float]]] = {}
    for bucket in buckets:
        sources = sorted(
            {
                source
                for result in results.values()
                for source in result['bucket_metrics'].get(bucket, {})
            }
        )
        output[bucket] = {}
        for source in sources:
            output[bucket][source] = {}
            for metric in METRIC_KEYS:
                values = [
                    result['bucket_metrics'][bucket][source][metric]
                    for result in results.values()
                    if (
                        bucket in result['bucket_metrics']
                        and source in result['bucket_metrics'][bucket]
                    )
                ]
                output[bucket][source][metric] = (
                    statistics.fmean(values) if values else 0.0
                )
    return output


def decide_prefix_route(means: dict[str, dict[str, float]]) -> dict[str, Any]:
    canonical = means['teacher_prefixed_query']
    candidates = {
        name: row
        for name, row in means.items()
        if name.startswith('teacher_')
    }
    best = max(
        candidates.items(),
        key=lambda item: (item[1]['ndcg@10'], item[1]['map@100']),
    )
    improves = (
        best[0] != 'teacher_prefixed_query'
        and best[1]['ndcg@10'] > canonical['ndcg@10'] + 0.002
        and best[1]['map@100'] > canonical['map@100'] + 0.002
    )
    return {
        'canonical_teacher': 'teacher_prefixed_query',
        'best_teacher': best[0],
        'use_auxiliary_teacher': bool(improves),
        'decision': 'keep_prefixed_canonical'
        if not improves else 'add_best_as_auxiliary_teacher',
        'delta_vs_prefixed': {
            metric: best[1][metric] - canonical[metric]
            for metric in METRIC_KEYS
        },
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    means = payload['means']
    physical = payload['physical_means']
    lines = [
        '# M29 Prefix-Aware Teacher Diagnostic',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `teacher_run`: `{payload['config']['teacher_run']}`",
        f"- `decision`: `{payload['decision']['decision']}`",
        f"- `best_teacher`: `{payload['decision']['best_teacher']}`",
        '',
        '## Full15 Mean Quality',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(means.items()):
        lines.append(
            f'| `{source}` | {row["recall@100"]:.4f} | '
            f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
            f'{row["map@100"]:.4f} |'
        )
    lines.extend(
        [
            '',
            '## Mean Physical Cost',
            '',
            '| Source | Candidate docs | BM25 postings | SAE postings |',
            '| --- | ---: | ---: | ---: |',
        ]
    )
    for source, row in sorted(physical.items()):
        lines.append(
            f'| `{source}` | {row["candidate_docs"]:.1f} | '
            f'{row["bm25_postings"]:.1f} | {row["sae_postings"]:.1f} |'
        )
    lines.extend(
        [
            '',
            '## Query Style Buckets',
            '',
            '| Bucket | Mean queries | Source | Recall@100 | NDCG@10 | MAP@100 |',
            '| --- | ---: | --- | ---: | ---: | ---: |',
        ]
    )
    bucket_counts = payload.get('bucket_count_means', {})
    for bucket, rows in sorted(payload.get('bucket_metric_means', {}).items()):
        for source in [
            'bm25',
            'dense_prefixed_query',
            'dense_raw_query_no_prefix',
            'teacher_prefixed_query',
            'teacher_raw_query_no_prefix',
            'teacher_mixed_or_blended_query',
        ]:
            if source not in rows:
                continue
            row = rows[source]
            lines.append(
                f'| `{bucket}` | {bucket_counts.get(bucket, 0.0):.1f} | '
                f'`{source}` | {row["recall@100"]:.4f} | '
                f'{row["ndcg@10"]:.4f} | {row["map@100"]:.4f} |'
            )
    lines.extend(
        [
            '',
            '## Dataset Quality',
            '',
            '| Dataset | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
            '| --- | --- | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset, result in payload['results'].items():
        for source, row in sorted(result['metrics'].items()):
            lines.append(
                f'| `{dataset}` | `{source}` | {row["recall@100"]:.4f} | '
                f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
                f'{row["map@100"]:.4f} |'
            )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.cache_root)
    started = time.perf_counter()
    model = load_sae_model(
        args.data_root / args.teacher_run / 'model',
        device=args.device,
    )
    results = {
        dataset: evaluate_dataset(dataset=dataset, model=model, args=args)
        for dataset in args.datasets
    }
    means = mean_metrics(results)
    physical = mean_physical(results)
    bucket_counts = mean_bucket_counts(results)
    buckets = mean_bucket_metrics(results)
    decision = decide_prefix_route(means)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'teacher_run': args.teacher_run,
            'embedding_model': args.embedding_model,
            'cache_root': str(args.cache_root),
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'bm25_weight': args.bm25_weight,
            'sae_weight': args.sae_weight,
            'student_run': str(args.student_run),
            'student_sae_weight': args.student_sae_weight,
            'top_k': args.top_k,
        },
        'decision': decision,
        'means': means,
        'physical_means': physical,
        'bucket_count_means': bucket_counts,
        'bucket_metric_means': buckets,
        'results': results,
    }
    write_json(args.output_dir / 'm29_prefix_diagnostic.json', payload)
    render_markdown(payload, args.output_dir / 'm29_prefix_diagnostic.md')
    print(f'wrote M29 prefix diagnostic -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
