#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import ensure_dir, load_latent_records, write_json
from research_sae_m29_query_ranking_train import (
    DEFAULT_DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_PREFIX_CACHE,
    build_context,
    metric_row,
    trace_candidate_counts,
)
from research_sae_unified_sparse_eval import scan_query


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = REPO_ROOT / 'results/sae/m40/lexical-df-gate-train-eval-current'
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m40/df-gate-sweep'
METRICS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
HARD_DATASETS = ['trec-covid', 'msmarco', 'dbpedia-entity', 'nfcorpus']


def parse_float_csv(value: str) -> list[float]:
    rows = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one float')
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep M40 runtime-safe lexical-DF SAE scale gates.',
    )
    parser.add_argument('--run-root', type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--thresholds', default='0.10,0.12,0.15,0.18,0.20,0.25')
    parser.add_argument('--low-weights', default='0.20,0.25,0.30,0.35')
    parser.add_argument('--high-weights', default='0.50,0.75')
    parser.add_argument('--high-share-threshold', type=float, default=0.25)
    parser.add_argument('--top-n', type=int, default=12)
    return parser.parse_args()


def context_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        data_root=args.data_root,
        teacher_run=args.teacher_run,
        prefix_cache_root=args.prefix_cache_root,
        score_mode=args.score_mode,
        bm25_mode=args.bm25_mode,
        bm25_weight=1.0,
        teacher_sae_weight=2.0,
        student_sae_weight=0.75,
        top_k=100,
        candidate_k=100,
        max_candidates=220,
        qrel_target_boost=0.0,
    )


def is_broad(
    *,
    mean_df: float,
    high_share: float,
    threshold: float,
    high_share_threshold: float,
) -> bool:
    return mean_df >= threshold or high_share >= high_share_threshold


def evaluate_combo(
    *,
    contexts: dict[str, Any],
    latents: dict[str, dict[str, Any]],
    threshold: float,
    low_weight: float,
    high_weight: float,
    high_share_threshold: float,
    bm25_mode: str,
) -> dict[str, Any]:
    results: dict[str, dict[str, float]] = {}
    broad_counts: dict[str, int] = {}
    for dataset, context in contexts.items():
        rankings = {}
        broad_count = 0
        for query in context.queries:
            latent = latents[dataset][query.record_id]
            metadata = latent.metadata or {}
            mean_df = float(metadata.get('content_mean_df') or 0.0)
            high_share = float(metadata.get('content_high_df_share') or 0.0)
            broad = is_broad(
                mean_df=mean_df,
                high_share=high_share,
                threshold=threshold,
                high_share_threshold=high_share_threshold,
            )
            if broad:
                broad_count += 1
            rankings[query.record_id] = scan_query(
                documents=context.documents,
                query=query,
                query_latent=latent,
                postings=context.teacher_postings,
                combos=(('bm25', 'sae'),),
                weights={
                    'bm25': 1.0,
                    'sae': low_weight if broad else high_weight,
                },
                final_k=100,
                bm25_mode=bm25_mode,
            )['bm25+sae']
        results[dataset] = metric_row(
            rankings,
            context.queries,
            context.quality_qrels,
        )
        broad_counts[dataset] = broad_count
    mean = {
        metric: statistics.fmean(results[dataset][metric] for dataset in contexts)
        for metric in METRICS
    }
    return {
        'threshold': threshold,
        'low_weight': low_weight,
        'high_weight': high_weight,
        'high_share_threshold': high_share_threshold,
        'score': mean['ndcg@10'] + mean['map@100'],
        'mean': mean,
        'hard_datasets': {
            dataset: results[dataset]
            for dataset in HARD_DATASETS
            if dataset in results
        },
        'broad_counts': broad_counts,
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M40 DF Gate Sweep',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `run_root`: `{payload['config']['run_root']}`",
        '',
        '## Physical Cost',
        '',
        '| Metric | Mean |',
        '| --- | ---: |',
        f"| Candidate docs | {payload['physical_means']['candidate_docs']:.1f} |",
        f"| BM25 postings | {payload['physical_means']['bm25_postings']:.1f} |",
        f"| SAE postings | {payload['physical_means']['sae_postings']:.1f} |",
        '',
        '## Top Results',
        '',
        '| Rank | Threshold | Low | High | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | TREC NDCG | TREC MAP |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for index, row in enumerate(payload['top_results'], start=1):
        mean = row['mean']
        trec = row['hard_datasets'].get('trec-covid', {})
        lines.append(
            f'| {index} | {row["threshold"]:.2f} | '
            f'{row["low_weight"]:.2f} | {row["high_weight"]:.2f} | '
            f'{mean["recall@100"]:.4f} | {mean["mrr@20"]:.4f} | '
            f'{mean["ndcg@10"]:.4f} | {mean["map@100"]:.4f} | '
            f'{trec.get("ndcg@10", 0.0):.4f} | '
            f'{trec.get("map@100", 0.0):.4f} |'
        )
    lines.extend(
        [
            '',
            '## Best Broad Counts',
            '',
            '| Dataset | Broad queries |',
            '| --- | ---: |',
        ]
    )
    best = payload['top_results'][0]
    for dataset in HARD_DATASETS:
        lines.append(f'| `{dataset}` | {best["broad_counts"].get(dataset, 0)} |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    ctx_args = context_args(args)
    contexts = {
        dataset: build_context(dataset=dataset, args=ctx_args)
        for dataset in args.datasets
    }
    latents = {
        dataset: {
            row.record_id: row
            for row in load_latent_records(
                args.run_root / dataset / 'm31_query_latents.jsonl'
            )
        }
        for dataset in args.datasets
    }
    physical_by_dataset = {}
    for dataset, context in contexts.items():
        sae_postings = {
            key: value
            for key, value in context.teacher_postings.items()
            if key[0] == 'sae'
        }
        physical_by_dataset[dataset] = trace_candidate_counts(
            queries=context.queries,
            query_latents=list(latents[dataset].values()),
            bm25_postings=context.bm25_postings,
            sae_postings=sae_postings,
        )
    physical_means = {
        key: statistics.fmean(row[key] for row in physical_by_dataset.values())
        for key in ['candidate_docs', 'bm25_postings', 'sae_postings']
    }
    rows = []
    for threshold in parse_float_csv(args.thresholds):
        for low_weight in parse_float_csv(args.low_weights):
            for high_weight in parse_float_csv(args.high_weights):
                rows.append(
                    evaluate_combo(
                        contexts=contexts,
                        latents=latents,
                        threshold=threshold,
                        low_weight=low_weight,
                        high_weight=high_weight,
                        high_share_threshold=args.high_share_threshold,
                        bm25_mode=args.bm25_mode,
                    )
                )
    rows.sort(key=lambda row: row['score'], reverse=True)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'run_root': str(args.run_root),
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'thresholds': args.thresholds,
            'low_weights': args.low_weights,
            'high_weights': args.high_weights,
            'high_share_threshold': args.high_share_threshold,
        },
        'top_results': rows[: args.top_n],
        'all_results': rows,
        'physical_by_dataset': physical_by_dataset,
        'physical_means': physical_means,
    }
    write_json(args.output_dir / 'm40_df_gate_sweep.json', payload)
    render_markdown(payload, args.output_dir / 'm40_df_gate_sweep.md')
    print(f'wrote M40 DF gate sweep -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
