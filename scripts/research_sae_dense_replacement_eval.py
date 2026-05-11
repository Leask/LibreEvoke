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
from typing import Any, Sequence

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    dense_rankings,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    tokenize,
    write_json,
)
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
    build_sae_postings,
)
from research_sae_weight_sweep import parse_float_list


DEFAULT_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]


@dataclass(frozen=True)
class QueryScores:
    query_id: str
    scores: dict[int, dict[str, float]]
    bm25_postings_touched: int
    sae_postings_touched: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate whether BM25+SAE can replace dense retrieval as a '
            'single sparse impact engine.'
        ),
    )
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument(
        '--query-active-dims',
        type=int,
        default=0,
        help='Keep only the strongest query SAE dims; 0 keeps all dims.',
    )
    parser.add_argument(
        '--sae-query-max-df-ratio',
        type=float,
        default=1.0,
        help='Drop query SAE dims appearing in more than this doc ratio.',
    )
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--weights',
        default='0.05,0.1,0.2,0.35,0.5,0.75,1.0,1.25,1.5,2.0,3.0,4.0',
    )
    parser.add_argument('--saturation-percentile', type=float, default=90.0)
    return parser.parse_args()


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return max(ordered[0], 1.0e-9)
    position = (pct / 100.0) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return max(ordered[lower], 1.0e-9)
    ratio = position - lower
    value = ordered[lower] * (1.0 - ratio) + ordered[upper] * ratio
    return max(value, 1.0e-9)


def rank_from_doc_scores(
    documents: Sequence[EmbeddingRecord],
    query_scores: Sequence[QueryScores],
    *,
    scorer: str,
    sae_weight: float,
    bm25_tau: float = 1.0,
    sae_tau: float = 1.0,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    doc_ids = [record.record_id for record in documents]
    rankings: dict[str, list[tuple[str, float]]] = {}
    for item in query_scores:
        bm25_max = 0.0
        sae_max = 0.0
        if scorer == 'norm':
            for values in item.scores.values():
                bm25_max = max(bm25_max, values.get('bm25', 0.0))
                sae_max = max(sae_max, values.get('sae', 0.0))

        rows: list[tuple[str, float]] = []
        for doc_index, values in item.scores.items():
            bm25_score = values.get('bm25', 0.0)
            sae_score = values.get('sae', 0.0)
            if scorer == 'bm25':
                score = bm25_score
            elif scorer == 'sae':
                score = sae_score
            elif scorer == 'raw':
                score = bm25_score + sae_weight * sae_score
            elif scorer == 'norm':
                norm_bm25 = bm25_score / bm25_max if bm25_max > 0.0 else 0.0
                norm_sae = sae_score / sae_max if sae_max > 0.0 else 0.0
                score = norm_bm25 + sae_weight * norm_sae
            elif scorer == 'sat':
                norm_bm25 = 1.0 - math.exp(-bm25_score / bm25_tau)
                norm_sae = 1.0 - math.exp(-sae_score / sae_tau)
                score = norm_bm25 + sae_weight * norm_sae
            else:
                raise ValueError(f'Unsupported scorer: {scorer}')
            if score > 0.0:
                rows.append((doc_ids[doc_index], score))

        rows.sort(key=lambda row: (-row[1], row[0]))
        rankings[item.query_id] = rows[:top_k]
    return rankings


def collect_query_scores(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    postings: Postings,
    bm25_mode: str,
    title_weight: float,
    body_weight: float,
    query_active_dims: int,
    sae_df: dict[int, int],
    sae_max_df: int,
) -> list[QueryScores]:
    latents_by_id = {record.record_id: record for record in query_latents}
    query_scores: list[QueryScores] = []

    for query in queries:
        latent = latents_by_id.get(query.record_id)
        if latent is None:
            continue
        scores: dict[int, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        bm25_touched = 0
        sae_touched = 0

        for term in set(tokenize(query.text)):
            if bm25_mode == 'plain':
                query_dims = [(term, 1.0)]
            else:
                query_dims = [
                    (f'title:{term}', title_weight),
                    (f'body:{term}', body_weight),
                ]
            for dim, query_weight in query_dims:
                rows = postings.get(('bm25', dim), [])
                bm25_touched += len(rows)
                for doc_index, impact in rows:
                    scores[doc_index]['bm25'] += query_weight * impact

        latent_terms = list(zip(latent.dimensions, latent.weights))
        latent_terms = [
            (dim, weight)
            for dim, weight in latent_terms
            if sae_df.get(dim, 0) <= sae_max_df
        ]
        if query_active_dims > 0:
            latent_terms.sort(key=lambda item: (-abs(item[1]), item[0]))
            latent_terms = latent_terms[:query_active_dims]

        for dim, query_weight in latent_terms:
            rows = postings.get(('sae', str(dim)), [])
            sae_touched += len(rows)
            for doc_index, impact in rows:
                scores[doc_index]['sae'] += query_weight * impact

        query_scores.append(
            QueryScores(
                query_id=query.record_id,
                scores={
                    doc_index: dict(values)
                    for doc_index, values in scores.items()
                },
                bm25_postings_touched=bm25_touched,
                sae_postings_touched=sae_touched,
            )
        )

    return query_scores


def ranking_ids(
    rankings: dict[str, list[tuple[str, float]]],
    query_id: str,
    *,
    k: int,
) -> set[str]:
    return {
        doc_id
        for doc_id, _ in rankings.get(query_id, [])[:k]
    }


def replacement_gap(
    *,
    dense: dict[str, list[tuple[str, float]]],
    candidate: dict[str, list[tuple[str, float]]],
    qrels: dict[str, set[str]],
    k: int,
) -> dict[str, Any]:
    dense_only = 0
    candidate_only = 0
    dense_better = 0
    candidate_better = 0
    equal = 0
    overlaps = []
    for query_id, relevant in qrels.items():
        dense_ids = ranking_ids(dense, query_id, k=k)
        candidate_ids = ranking_ids(candidate, query_id, k=k)
        dense_hits = dense_ids & relevant
        candidate_hits = candidate_ids & relevant
        dense_only += len(dense_hits - candidate_hits)
        candidate_only += len(candidate_hits - dense_hits)
        overlaps.append(
            len(dense_ids & candidate_ids)
            / max(1, min(len(dense_ids), len(candidate_ids), k))
        )
        if len(dense_hits) > len(candidate_hits):
            dense_better += 1
        elif len(candidate_hits) > len(dense_hits):
            candidate_better += 1
        else:
            equal += 1

    return {
        'k': k,
        'dense_only_relevant_hits': dense_only,
        'candidate_only_relevant_hits': candidate_only,
        'dense_better_queries': dense_better,
        'candidate_better_queries': candidate_better,
        'equal_queries': equal,
        'mean_topk_overlap': statistics.fmean(overlaps) if overlaps else 0.0,
    }


def cost_model(query_scores: Sequence[QueryScores]) -> dict[str, Any]:
    candidate_counts = []
    bm25_candidates = []
    sae_candidates = []
    both_candidates = []
    bm25_touched = []
    sae_touched = []
    for item in query_scores:
        candidate_counts.append(len(item.scores))
        bm25_touched.append(item.bm25_postings_touched)
        sae_touched.append(item.sae_postings_touched)
        bm25_count = 0
        sae_count = 0
        both_count = 0
        for values in item.scores.values():
            has_bm25 = values.get('bm25', 0.0) > 0.0
            has_sae = values.get('sae', 0.0) > 0.0
            if has_bm25:
                bm25_count += 1
            if has_sae:
                sae_count += 1
            if has_bm25 and has_sae:
                both_count += 1
        bm25_candidates.append(bm25_count)
        sae_candidates.append(sae_count)
        both_candidates.append(both_count)

    def mean(values: Sequence[int]) -> float:
        return statistics.fmean(values) if values else 0.0

    return {
        'mean_candidate_docs': mean(candidate_counts),
        'mean_bm25_candidate_docs': mean(bm25_candidates),
        'mean_sae_candidate_docs': mean(sae_candidates),
        'mean_both_source_docs': mean(both_candidates),
        'mean_bm25_postings_touched': mean(bm25_touched),
        'mean_sae_postings_touched': mean(sae_touched),
    }


def source_percentiles(query_scores: Sequence[QueryScores], pct: float) -> dict[str, Any]:
    bm25_values = []
    sae_values = []
    for item in query_scores:
        for values in item.scores.values():
            bm25 = values.get('bm25', 0.0)
            sae = values.get('sae', 0.0)
            if bm25 > 0.0:
                bm25_values.append(bm25)
            if sae > 0.0:
                sae_values.append(sae)
    return {
        'bm25_tau': percentile(bm25_values, pct),
        'sae_tau': percentile(sae_values, pct),
        'bm25_positive_scores': len(bm25_values),
        'sae_positive_scores': len(sae_values),
        'percentile': pct,
    }


def latent_df(doc_latents: Sequence[LatentRecord]) -> dict[int, int]:
    df: dict[int, int] = {}
    for latent in doc_latents:
        for dim in set(latent.dimensions):
            df[dim] = df.get(dim, 0) + 1
    return df


def best_weight_run(
    runs: dict[str, dict[str, Any]],
    *,
    metric: str,
) -> tuple[str, dict[str, Any]]:
    best_name = ''
    best_run: dict[str, Any] = {}
    best_value = -1.0
    for name, payload in runs.items():
        value = float(payload['metrics'].get(metric, 0.0))
        if value > best_value:
            best_name = name
            best_run = payload
            best_value = value
    return best_name, best_run


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.work_dir / dataset
    latent_dir = dataset_dir / f'sae_{args.latent_dims}_{args.active_dims}'
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(latent_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_dir / 'query_latents.jsonl')
    qrels = qrels_from_queries(queries)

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
    sae_df = latent_df(doc_latents)
    sae_max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    query_scores = collect_query_scores(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=postings,
        bm25_mode=args.bm25_mode,
        title_weight=args.title_weight,
        body_weight=args.body_weight,
        query_active_dims=args.query_active_dims,
        sae_df=sae_df,
        sae_max_df=sae_max_df,
    )
    source_pcts = source_percentiles(
        query_scores,
        args.saturation_percentile,
    )

    dense = dense_rankings(documents, queries, top_k=args.top_k)
    base_rankings = {
        'dense': dense,
        'bm25': rank_from_doc_scores(
            documents,
            query_scores,
            scorer='bm25',
            sae_weight=0.0,
            top_k=args.top_k,
        ),
        'sae': rank_from_doc_scores(
            documents,
            query_scores,
            scorer='sae',
            sae_weight=1.0,
            top_k=args.top_k,
        ),
    }
    rankings_by_name = dict(base_rankings)
    weights = parse_float_list(args.weights)
    for weight in weights:
        label = f'norm_{weight:g}'
        rankings_by_name[label] = rank_from_doc_scores(
            documents,
            query_scores,
            scorer='norm',
            sae_weight=weight,
            top_k=args.top_k,
        )
        label = f'raw_{weight:g}'
        rankings_by_name[label] = rank_from_doc_scores(
            documents,
            query_scores,
            scorer='raw',
            sae_weight=weight,
            top_k=args.top_k,
        )
        label = f'sat_{weight:g}'
        rankings_by_name[label] = rank_from_doc_scores(
            documents,
            query_scores,
            scorer='sat',
            sae_weight=weight,
            bm25_tau=source_pcts['bm25_tau'],
            sae_tau=source_pcts['sae_tau'],
            top_k=args.top_k,
        )

    runs: dict[str, dict[str, Any]] = {}
    for name, rankings in rankings_by_name.items():
        metrics = evaluate_rankings(rankings, qrels, ks=(20, args.top_k))
        runs[name] = {
            'metrics': metrics,
            'dense_gap_at_20': replacement_gap(
                dense=dense,
                candidate=rankings,
                qrels=qrels,
                k=20,
            ),
            'dense_gap_at_100': replacement_gap(
                dense=dense,
                candidate=rankings,
                qrels=qrels,
                k=args.top_k,
            ),
        }

    best_mrr_name, best_mrr = best_weight_run(runs, metric='mrr_at_20')
    best_recall_name, best_recall = best_weight_run(
        runs,
        metric=f'recall_at_{args.top_k}',
    )
    best_boundable_runs = {
        name: payload
        for name, payload in runs.items()
        if name.startswith('raw_') or name.startswith('sat_')
    }
    best_boundable_mrr_name, best_boundable_mrr = best_weight_run(
        best_boundable_runs,
        metric='mrr_at_20',
    )
    best_boundable_recall_name, best_boundable_recall = best_weight_run(
        best_boundable_runs,
        metric=f'recall_at_{args.top_k}',
    )

    return {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(values) for values in qrels.values()),
        },
        'index': {
            'bm25': bm25_stats,
            'sae': sae_stats,
            'total_dimensions': len(postings),
            'total_postings': (
                bm25_stats['postings'] + sae_stats['postings']
            ),
        },
        'source_score_percentiles': source_pcts,
        'cost_model': cost_model(query_scores),
        'runs': runs,
        'best': {
            'mrr_at_20': {
                'name': best_mrr_name,
                'run': best_mrr,
            },
            f'recall_at_{args.top_k}': {
                'name': best_recall_name,
                'run': best_recall,
            },
            'boundable_mrr_at_20': {
                'name': best_boundable_mrr_name,
                'run': best_boundable_mrr,
            },
            f'boundable_recall_at_{args.top_k}': {
                'name': best_boundable_recall_name,
                'run': best_boundable_recall,
            },
        },
    }


def aggregate(results: dict[str, Any], *, metric: str) -> dict[str, Any]:
    values_by_run: dict[str, list[float]] = defaultdict(list)
    for result in results.values():
        for name, run in result['runs'].items():
            metrics = run['metrics']
            if metric in metrics:
                values_by_run[name].append(float(metrics[metric]))
    means = {
        name: statistics.fmean(values)
        for name, values in values_by_run.items()
        if values
    }
    best_name = max(means, key=means.get)
    return {
        'metric': metric,
        'best_name': best_name,
        'best_mean': means[best_name],
        'means': dict(sorted(means.items())),
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    top_k = payload['config']['top_k']
    lines = [
        '# SAE Dense-Replacement Evaluation',
        '',
        '## Scope',
        '',
        (
            'This report tests whether a BM25+SAE sparse impact engine can '
            'replace dense retrieval as the semantic recall source.'
        ),
        '',
        'The `norm_*` variants use per-query source maxima and are not the '
        'preferred physical-index contract. The `raw_*` and `sat_*` variants '
        'use fixed monotonic score transforms, so they are closer to a '
        'block-upper-bound friendly single index engine.',
        '',
        '## Aggregate',
        '',
    ]
    for metric, summary in payload['aggregate'].items():
        lines.append(
            f"- `{metric}` best: `{summary['best_name']}` "
            f"mean `{summary['best_mean']:.4f}`"
        )
    lines.extend([
        '',
        '## Dataset Results',
        '',
        '| Dataset | Dense R@100 | Best Boundable R@100 | '
        'Best Boundable MRR@20 | Mean candidates | Mean postings touched |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['results'].items():
        dense_metrics = result['runs']['dense']['metrics']
        best_recall = result['best'][f'boundable_recall_at_{top_k}']
        best_mrr = result['best']['boundable_mrr_at_20']
        cost = result['cost_model']
        mean_postings = (
            cost['mean_bm25_postings_touched']
            + cost['mean_sae_postings_touched']
        )
        lines.append(
            f"| `{dataset}` | {dense_metrics[f'recall_at_{top_k}']:.4f} | "
            f"{best_recall['run']['metrics'][f'recall_at_{top_k}']:.4f} "
            f"(`{best_recall['name']}`) | "
            f"{best_mrr['run']['metrics']['mrr_at_20']:.4f} "
            f"(`{best_mrr['name']}`) | "
            f"{cost['mean_candidate_docs']:.1f} | {mean_postings:.1f} |"
        )
    lines.extend([
        '',
        '## Dense Replacement Gap',
        '',
        '| Dataset | Candidate | Dense-only rel@100 | '
        'Candidate-only rel@100 | Top100 overlap |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['results'].items():
        best = result['best'][f'boundable_recall_at_{top_k}']
        gap = best['run']['dense_gap_at_100']
        lines.append(
            f"| `{dataset}` | `{best['name']}` | "
            f"{gap['dense_only_relevant_hits']} | "
            f"{gap['candidate_only_relevant_hits']} | "
            f"{gap['mean_topk_overlap']:.4f} |"
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'work_dir': str(args.work_dir),
            'datasets': args.datasets,
            'latent_dims': args.latent_dims,
            'active_dims': args.active_dims,
            'query_active_dims': args.query_active_dims,
            'sae_query_max_df_ratio': args.sae_query_max_df_ratio,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'title_weight': args.title_weight,
            'body_weight': args.body_weight,
            'top_k': args.top_k,
            'weights': parse_float_list(args.weights),
            'saturation_percentile': args.saturation_percentile,
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] evaluating dense replacement', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        write_json(args.output_dir / 'dense_replacement_eval.json', payload)
        render_markdown(
            payload | {'aggregate': {}},
            args.output_dir / 'dense_replacement_eval.md',
        )

    payload['aggregate'] = {
        'mrr_at_20': aggregate(payload['results'], metric='mrr_at_20'),
        f'recall_at_{args.top_k}': aggregate(
            payload['results'],
            metric=f'recall_at_{args.top_k}',
        ),
    }
    payload['elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'dense_replacement_eval.json', payload)
    render_markdown(payload, args.output_dir / 'dense_replacement_eval.md')
    print(f'wrote dense replacement evaluation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
