#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from benchmark_pg18_quality_matrix import average_precision_at, ndcg_at
from research_sae_common import ensure_dir, write_json
from research_sae_m29_query_ranking_train import (
    DEFAULT_DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_PREFIX_CACHE,
    DatasetContext,
    build_context,
    metric_row,
    score_map,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_M29_RUN = REPO_ROOT / 'results/sae/m29/query-ranking-arm-a-eval'
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m30/collapse-taxonomy'
FOCUS_DATASETS = ['trec-covid', 'msmarco', 'dbpedia-entity']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Classify M29 query-side collapse cases for M30.',
    )
    parser.add_argument('--m29-run', type=Path, default=DEFAULT_M29_RUN)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--datasets', nargs='+', default=FOCUS_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--student-sae-weight', type=float, default=0.75)
    parser.add_argument('--student-sae-weight-grid', default='0.75')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--collapse-delta', type=float, default=-0.025)
    return parser.parse_args()


def load_m29_payload(path: Path) -> dict[str, Any]:
    payload = json.loads((path / 'm29_query_ranking_train.json').read_text())
    if payload['decision']['decision'] != 'query_side_failed_robustness_gate':
        raise ValueError('expected a failed M29 run for collapse taxonomy')
    return payload


def query_metric(rows: list[tuple[str, float]], qrels: dict[str, float]) -> dict[str, float]:
    ranked_ids = [doc_id for doc_id, _score in rows]
    return {
        'ndcg@10': ndcg_at(ranked_ids, qrels, 10) or 0.0,
        'map@100': average_precision_at(ranked_ids, qrels, 100) or 0.0,
    }


def rank_of(rows: list[tuple[str, float]], doc_id: str) -> int | None:
    for index, (row_id, _score) in enumerate(rows, start=1):
        if row_id == doc_id:
            return index
    return None


def latent_stats(
    *,
    context: DatasetContext,
    query_id: str,
) -> dict[str, float]:
    latent = {row.record_id: row for row in context.query_latents}.get(query_id)
    if latent is None or not latent.weights:
        return {'entropy': 0.0, 'top_mass': 0.0, 'fanout': 0.0}
    total = sum(max(weight, 0.0) for weight in latent.weights) or 1.0
    probs = [max(weight, 0.0) / total for weight in latent.weights]
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    entropy /= max(1.0, math.log(len(probs) or 1))
    fanout = 0.0
    for dim, prob in zip(latent.dimensions, probs):
        fanout += prob * len(context.teacher_postings.get(('sae', str(dim)), []))
    return {
        'entropy': entropy,
        'top_mass': max(probs) if probs else 0.0,
        'fanout': fanout,
    }


def classify_query(
    *,
    context: DatasetContext,
    query_id: str,
    teacher_rows: list[tuple[str, float]],
    bm25_rows: list[tuple[str, float]],
    candidate_rows: list[tuple[str, float]],
    qrels: dict[str, float],
) -> str:
    positives = [doc_id for doc_id, score in qrels.items() if score > 0.0]
    teacher_scores = score_map(teacher_rows)
    candidate_top = [doc_id for doc_id, _score in candidate_rows[:10]]
    bm25_top = {doc_id for doc_id, _score in bm25_rows[:20]}
    teacher_top = {doc_id for doc_id, _score in teacher_rows[:20]}
    dropped_bm25_positive = any(
        doc_id in bm25_top
        and doc_id in teacher_top
        and (rank_of(candidate_rows, doc_id) or 10**9) > 20
        for doc_id in positives
    )
    if dropped_bm25_positive:
        return 'bm25_suppression'
    non_bm25_top = [
        doc_id
        for doc_id in candidate_top
        if doc_id not in bm25_top and qrels.get(doc_id, 0.0) <= 0.0
    ]
    if len(non_bm25_top) >= 5:
        return 'sae_over_promotion'
    if positives:
        best_positive_teacher = max(teacher_scores.get(doc_id, 0.0) for doc_id in positives)
        best_negative_teacher = max(
            (
                score
                for doc_id, score in teacher_rows[:20]
                if qrels.get(doc_id, 0.0) <= 0.0
            ),
            default=0.0,
        )
        if best_negative_teacher > best_positive_teacher:
            return 'teacher_qrel_conflict'
    stats = latent_stats(context=context, query_id=query_id)
    if stats['fanout'] > len(context.documents) * 0.25 or stats['entropy'] > 0.85:
        return 'fanout_entropy_anomaly'
    return 'mixed_or_other'


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_category.setdefault(row['category'], []).append(row)
    return {
        category: {
            'queries': len(items),
            'mean_ndcg_delta': statistics.fmean(
                item['ndcg_delta'] for item in items
            ),
            'mean_map_delta': statistics.fmean(
                item['map_delta'] for item in items
            ),
        }
        for category, items in sorted(by_category.items())
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M30 Collapse Taxonomy',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `source_run`: `{payload['config']['m29_run']}`",
        '',
        '## Summary',
        '',
        '| Category | Queries | Mean NDCG delta | Mean MAP delta |',
        '| --- | ---: | ---: | ---: |',
    ]
    for category, row in payload['summary'].items():
        lines.append(
            f'| `{category}` | {row["queries"]} | '
            f'{row["mean_ndcg_delta"]:.4f} | {row["mean_map_delta"]:.4f} |'
        )
    lines.extend(
        [
            '',
            '## Collapsed Queries',
            '',
            '| Dataset | Query | Category | NDCG delta | MAP delta |',
            '| --- | --- | --- | ---: | ---: |',
        ]
    )
    for row in payload['collapsed_queries']:
        lines.append(
            f'| `{row["dataset"]}` | `{row["query_id"]}` | '
            f'`{row["category"]}` | {row["ndcg_delta"]:.4f} | '
            f'{row["map_delta"]:.4f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    m29 = load_m29_payload(args.m29_run)
    best_source = m29['decision']['best_source']
    collapsed: list[dict[str, Any]] = []
    for dataset in args.datasets:
        context = build_context(dataset=dataset, args=args)
        candidate_rows = m29['results'][dataset]['metrics'][best_source]
        del candidate_rows
        run_rows = m29['results'][dataset]
        metrics = run_rows['metrics']
        del metrics
        # M29 JSON stores dataset metrics, while per-query rankings are in the
        # generated latent rows. Recompute candidate rankings using the saved
        # query latents so taxonomy uses query-level evidence.
        latents = __import__(
            'research_sae_common',
            fromlist=['load_latent_records'],
        ).load_latent_records(
            args.m29_run / dataset / 'query_ranking_student_query_latents.jsonl'
        )
        from research_sae_unified_sparse_eval import run_unified_sparse

        candidate_rankings = run_unified_sparse(
            documents=context.documents,
            queries=context.queries,
            query_latents=latents,
            postings=context.teacher_postings,
            combos=(('bm25', 'sae'),),
            weights={'bm25': args.bm25_weight, 'sae': args.student_sae_weight},
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['bm25+sae']
        for query in context.queries:
            qrels = context.quality_qrels[query.record_id]
            teacher = context.teacher_rankings.get(query.record_id, [])
            bm25 = context.bm25_rankings.get(query.record_id, [])
            candidate = candidate_rankings.get(query.record_id, [])
            teacher_metrics = query_metric(teacher, qrels)
            candidate_metrics = query_metric(candidate, qrels)
            ndcg_delta = candidate_metrics['ndcg@10'] - teacher_metrics['ndcg@10']
            map_delta = candidate_metrics['map@100'] - teacher_metrics['map@100']
            if ndcg_delta >= args.collapse_delta and map_delta >= args.collapse_delta:
                continue
            category = classify_query(
                context=context,
                query_id=query.record_id,
                teacher_rows=teacher,
                bm25_rows=bm25,
                candidate_rows=candidate,
                qrels=qrels,
            )
            collapsed.append(
                {
                    'dataset': dataset,
                    'query_id': query.record_id,
                    'category': category,
                    'ndcg_delta': ndcg_delta,
                    'map_delta': map_delta,
                    'query_text': query.text,
                }
            )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'm29_run': str(args.m29_run),
            'datasets': args.datasets,
            'best_source': best_source,
            'collapse_delta': args.collapse_delta,
        },
        'summary': summarize(collapsed),
        'collapsed_queries': collapsed,
    }
    write_json(args.output_dir / 'm30_collapse_taxonomy.json', payload)
    render_markdown(payload, args.output_dir / 'm30_collapse_taxonomy.md')
    print(f'wrote M30 collapse taxonomy -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
