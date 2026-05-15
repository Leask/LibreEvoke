#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from benchmark_pg18_matrix import OFFICIAL_ORDER
from benchmark_pg18_quality_matrix import (
    average_precision_at,
    ndcg_at,
    recall_at,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    load_embedding_records,
    load_latent_records,
    tokenize,
    write_json,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


DEFAULT_DATA_ROOT = Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_beir15_shared'
DEFAULT_RUN_DIR = (
    Path('results')
    / 'sae'
    / 'text-atoms'
    / 'full15-shared-dense-teacher-token-char'
)
DEFAULT_OUTPUT_DIR = (
    Path('results')
    / 'sae'
    / 'text-atoms'
    / 'full15-gap-adaptive-gate'
)


@dataclass(frozen=True)
class QueryMetrics:
    recall_at_100: float
    mrr_at_20: float
    ndcg_at_10: float
    map_at_100: float

    def as_dict(self) -> dict[str, float]:
        return {
            'recall@100': self.recall_at_100,
            'mrr@20': self.mrr_at_20,
            'ndcg@10': self.ndcg_at_10,
            'map@100': self.map_at_100,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Diagnose BM25+SAE teacher/student gaps and evaluate simple '
            'adaptive student-weight gates on qrels-backed BEIR subsets.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--datasets', nargs='+', default=OFFICIAL_ORDER)
    parser.add_argument(
        '--student-weights',
        nargs='+',
        type=float,
        default=[0.25, 0.5, 0.75, 1.0, 1.5],
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    return parser.parse_args()


def format_weight(value: float) -> str:
    text = f'{value:.4f}'.rstrip('0').rstrip('.')
    return text.replace('-', 'm').replace('.', 'p')


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def per_query_metrics(
    ranking: Sequence[tuple[str, float]],
    relevant: dict[str, float],
) -> QueryMetrics:
    ranked_ids = [doc_id for doc_id, _score in ranking]
    positive_ids = {
        doc_id
        for doc_id, score in relevant.items()
        if float(score) > 0.0
    }
    if not positive_ids:
        return QueryMetrics(0.0, 0.0, 0.0, 0.0)

    first_rank = 0
    for rank, doc_id in enumerate(ranked_ids[:20], start=1):
        if doc_id in positive_ids:
            first_rank = rank
            break

    return QueryMetrics(
        recall_at_100=recall_at(ranked_ids, relevant, 100) or 0.0,
        mrr_at_20=(1.0 / first_rank) if first_rank else 0.0,
        ndcg_at_10=ndcg_at(ranked_ids, relevant, 10) or 0.0,
        map_at_100=average_precision_at(ranked_ids, relevant, 100) or 0.0,
    )


def mean_metric(rows: Sequence[dict[str, Any]], source: str, metric: str) -> float:
    values = [
        float(row['metrics'][source][metric])
        for row in rows
        if source in row['metrics']
    ]
    return statistics.fmean(values) if values else 0.0


def query_features(
    *,
    query: EmbeddingRecord,
    query_latent: LatentRecord,
    bm25_rows: Sequence[tuple[str, float]],
) -> dict[str, float]:
    tokens = tokenize(query.text)
    scores = [float(score) for _doc_id, score in bm25_rows[:10]]
    top1 = scores[0] if scores else 0.0
    top5_mean = statistics.fmean(scores[:5]) if scores[:5] else 0.0
    top10_mean = statistics.fmean(scores) if scores else 0.0
    return {
        'query_tokens': float(len(tokens)),
        'query_chars': float(len(query.text)),
        'query_atom_norm': float(query_latent.norm),
        'query_atom_max': max(query_latent.weights) if query_latent.weights else 0.0,
        'query_atom_mean': (
            statistics.fmean(query_latent.weights)
            if query_latent.weights
            else 0.0
        ),
        'bm25_top1': top1,
        'bm25_top5_mean': top5_mean,
        'bm25_top10_mean': top10_mean,
        'bm25_top1_to_top10': top1 / top10_mean if top10_mean > 0.0 else 0.0,
    }


def build_dataset_rows(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    dataset_dir = args.data_root / dataset
    teacher_dir = dataset_dir / args.teacher_run
    student_dir = args.run_dir / dataset
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    qrels = load_qrels(dataset_dir / 'quality_qrels.json')
    teacher_doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    teacher_query_latents = load_latent_records(teacher_dir / 'query_latents.jsonl')
    student_doc_latents = load_latent_records(student_dir / 'student_doc_latents.jsonl')
    student_query_latents = load_latent_records(student_dir / 'student_query_latents.jsonl')
    student_query_by_id = {
        row.record_id: row
        for row in student_query_latents
    }

    bm25_postings, _bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=args.k1,
        b=args.b,
    )
    teacher_sae_postings, _teacher_stats = build_sae_postings(
        teacher_doc_latents,
        score_mode='normalized_idf_dot',
    )
    student_sae_postings, _student_stats = build_sae_postings(
        student_doc_latents,
        score_mode='normalized_idf_dot',
    )

    bm25_rankings = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=student_query_latents,
        postings=bm25_postings,
        combos=(('bm25',),),
        weights={'bm25': args.bm25_weight, 'sae': 0.0},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25']

    teacher_postings = {}
    teacher_postings.update(bm25_postings)
    teacher_postings.update(teacher_sae_postings)
    teacher_rankings = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=teacher_query_latents,
        postings=teacher_postings,
        combos=(('bm25', 'sae'),),
        weights={
            'bm25': args.bm25_weight,
            'sae': args.teacher_sae_weight,
        },
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']

    student_postings = {}
    student_postings.update(bm25_postings)
    student_postings.update(student_sae_postings)
    student_rankings_by_source: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for weight in args.student_weights:
        source = f'student_w{format_weight(weight)}'
        student_rankings_by_source[source] = run_unified_sparse(
            documents=documents,
            queries=queries,
            query_latents=student_query_latents,
            postings=student_postings,
            combos=(('bm25', 'sae'),),
            weights={'bm25': args.bm25_weight, 'sae': weight},
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['bm25+sae']

    rows: list[dict[str, Any]] = []
    for query in queries:
        query_id = query.record_id
        relevant = qrels.get(query_id, {})
        if not relevant:
            continue
        metrics = {
            'bm25': per_query_metrics(
                bm25_rankings.get(query_id, []),
                relevant,
            ).as_dict(),
            'teacher': per_query_metrics(
                teacher_rankings.get(query_id, []),
                relevant,
            ).as_dict(),
        }
        for source, rankings in student_rankings_by_source.items():
            metrics[source] = per_query_metrics(
                rankings.get(query_id, []),
                relevant,
            ).as_dict()

        best_by_metric = {}
        for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']:
            best_source = max(
                student_rankings_by_source,
                key=lambda source: metrics[source][metric],
            )
            best_by_metric[metric] = {
                'source': best_source,
                'value': metrics[best_source][metric],
            }

        rows.append(
            {
                'dataset': dataset,
                'query_id': query_id,
                'features': query_features(
                    query=query,
                    query_latent=student_query_by_id[query_id],
                    bm25_rows=bm25_rankings.get(query_id, []),
                ),
                'qrels': len([
                    score for score in relevant.values()
                    if float(score) > 0.0
                ]),
                'metrics': metrics,
                'student_oracle': best_by_metric,
                'teacher_minus_best_student': {
                    metric: (
                        metrics['teacher'][metric]
                        - best_by_metric[metric]['value']
                    )
                    for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
                },
            }
        )
    return rows


def summarize_sources(
    rows: Sequence[dict[str, Any]],
    sources: Sequence[str],
) -> dict[str, dict[str, float]]:
    return {
        source: {
            metric: mean_metric(rows, source, metric)
            for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
        }
        for source in sources
    }


def summarize_sources_by_dataset(
    rows: Sequence[dict[str, Any]],
    *,
    datasets: Sequence[str],
    sources: Sequence[str],
) -> dict[str, dict[str, float]]:
    means: dict[str, dict[str, float]] = {}
    for source in sources:
        means[source] = {}
        for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']:
            dataset_values = []
            for dataset in datasets:
                dataset_rows = [
                    row for row in rows
                    if row['dataset'] == dataset
                ]
                if dataset_rows:
                    dataset_values.append(
                        mean_metric(dataset_rows, source, metric)
                    )
            means[source][metric] = (
                statistics.fmean(dataset_values)
                if dataset_values
                else 0.0
            )
    return means


def choose_best_source(
    rows: Sequence[dict[str, Any]],
    sources: Sequence[str],
    metric: str,
) -> str:
    return max(
        sources,
        key=lambda source: mean_metric(rows, source, metric),
    )


def evaluate_fixed_gate(
    rows: Sequence[dict[str, Any]],
    *,
    source: str,
) -> dict[str, float]:
    return {
        metric: mean_metric(rows, source, metric)
        for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
    }


def threshold_gate_prediction(
    row: dict[str, Any],
    *,
    feature: str,
    threshold: float,
    low_source: str,
    high_source: str,
) -> str:
    value = float(row['features'][feature])
    return low_source if value <= threshold else high_source


def evaluate_threshold_gate(
    rows: Sequence[dict[str, Any]],
    *,
    feature: str,
    threshold: float,
    low_source: str,
    high_source: str,
) -> dict[str, float]:
    output: dict[str, float] = {}
    for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']:
        values = []
        for row in rows:
            source = threshold_gate_prediction(
                row,
                feature=feature,
                threshold=threshold,
                low_source=low_source,
                high_source=high_source,
            )
            values.append(float(row['metrics'][source][metric]))
        output[metric] = statistics.fmean(values) if values else 0.0
    return output


def best_threshold_gate(
    rows: Sequence[dict[str, Any]],
    *,
    sources: Sequence[str],
    metric: str,
) -> dict[str, Any]:
    features = [
        'query_tokens',
        'query_atom_norm',
        'query_atom_max',
        'bm25_top1_to_top10',
    ]
    best: dict[str, Any] | None = None
    for feature in features:
        values = sorted({float(row['features'][feature]) for row in rows})
        if len(values) < 2:
            continue
        thresholds = [
            values[int((len(values) - 1) * ratio)]
            for ratio in (0.2, 0.35, 0.5, 0.65, 0.8)
        ]
        for threshold in thresholds:
            for low_source in sources:
                for high_source in sources:
                    result = evaluate_threshold_gate(
                        rows,
                        feature=feature,
                        threshold=threshold,
                        low_source=low_source,
                        high_source=high_source,
                    )
                    candidate = {
                        'feature': feature,
                        'threshold': threshold,
                        'low_source': low_source,
                        'high_source': high_source,
                        'metrics': result,
                    }
                    if best is None or result[metric] > best['metrics'][metric]:
                        best = candidate
    if best is None:
        source = choose_best_source(rows, sources, metric)
        return {
            'feature': 'constant',
            'threshold': 0.0,
            'low_source': source,
            'high_source': source,
            'metrics': evaluate_fixed_gate(rows, source=source),
        }
    return best


def leave_one_dataset_out(
    rows: Sequence[dict[str, Any]],
    *,
    datasets: Sequence[str],
    sources: Sequence[str],
    metric: str,
) -> dict[str, Any]:
    fixed_rows = []
    threshold_rows = []
    for dataset in datasets:
        train_rows = [row for row in rows if row['dataset'] != dataset]
        test_rows = [row for row in rows if row['dataset'] == dataset]
        if not train_rows or not test_rows:
            continue
        fixed_source = choose_best_source(train_rows, sources, metric)
        fixed_result = evaluate_fixed_gate(test_rows, source=fixed_source)
        gate = best_threshold_gate(train_rows, sources=sources, metric=metric)
        threshold_result = evaluate_threshold_gate(
            test_rows,
            feature=gate['feature'],
            threshold=gate['threshold'],
            low_source=gate['low_source'],
            high_source=gate['high_source'],
        )
        fixed_rows.append(
            {
                'dataset': dataset,
                'selected_source': fixed_source,
                'metrics': fixed_result,
            }
        )
        threshold_rows.append(
            {
                'dataset': dataset,
                'gate': {
                    'feature': gate['feature'],
                    'threshold': gate['threshold'],
                    'low_source': gate['low_source'],
                    'high_source': gate['high_source'],
                },
                'metrics': threshold_result,
            }
        )

    def mean_rows(items: Sequence[dict[str, Any]]) -> dict[str, float]:
        return {
            name: statistics.fmean(
                float(item['metrics'][name])
                for item in items
            )
            for name in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
        }

    return {
        'metric': metric,
        'fixed': {
            'datasets': fixed_rows,
            'macro_mean': mean_rows(fixed_rows),
        },
        'threshold': {
            'datasets': threshold_rows,
            'macro_mean': mean_rows(threshold_rows),
        },
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Student Gap And Adaptive Gate Report',
        '',
        '## Source Means: Dataset Macro',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for source, metrics in payload['source_means'].items():
        lines.append(
            f'| `{source}` | {metrics["recall@100"]:.4f} | '
            f'{metrics["mrr@20"]:.4f} | {metrics["ndcg@10"]:.4f} | '
            f'{metrics["map@100"]:.4f} |'
        )

    lines.extend(
        [
            '',
            '## Source Means: Query Macro',
            '',
            '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
            '| --- | ---: | ---: | ---: | ---: |',
        ]
    )
    for source, metrics in payload['source_means_query_macro'].items():
        lines.append(
            f'| `{source}` | {metrics["recall@100"]:.4f} | '
            f'{metrics["mrr@20"]:.4f} | {metrics["ndcg@10"]:.4f} | '
            f'{metrics["map@100"]:.4f} |'
        )

    lines.extend(
        [
            '',
            '## Student Oracle',
            '',
            '| Metric | Query-Macro Oracle | Query-Macro Teacher | Gap |',
            '| --- | ---: | ---: | ---: |',
        ]
    )
    for metric, row in payload['student_oracle'].items():
        lines.append(
            f'| `{metric}` | {row["oracle_mean"]:.4f} | '
            f'{row["teacher_mean"]:.4f} | {row["teacher_gap"]:.4f} |'
        )

    lines.extend(
        [
            '',
            '## Leave-One-Dataset-Out Gates',
            '',
        ]
    )
    for metric, result in payload['leave_one_dataset_out'].items():
        lines.extend(
            [
                f'### Optimizing `{metric}`',
                '',
                '| Gate | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
                '| --- | ---: | ---: | ---: | ---: |',
            ]
        )
        for name in ['fixed', 'threshold']:
            row = result[name]['macro_mean']
            lines.append(
                f'| `{name}` | {row["recall@100"]:.4f} | '
                f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
                f'{row["map@100"]:.4f} |'
            )
        lines.append('')

    lines.extend(
        [
            '## Dataset Gaps',
            '',
            '| Dataset | BM25 R@100 | Teacher R@100 | Best Student R@100 | Gap |',
            '| --- | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in payload['dataset_gaps']:
        lines.append(
            f'| `{row["dataset"]}` | {row["bm25_recall@100"]:.4f} | '
            f'{row["teacher_recall@100"]:.4f} | '
            f'{row["best_student_recall@100"]:.4f} | '
            f'{row["teacher_gap_recall@100"]:.4f} |'
        )

    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        print(f'[{dataset}] ranking and diagnostics', flush=True)
        all_rows.extend(build_dataset_rows(dataset=dataset, args=args))

    student_sources = [
        f'student_w{format_weight(weight)}'
        for weight in args.student_weights
    ]
    sources = ['bm25', 'teacher', *student_sources]
    source_means_query_macro = summarize_sources(all_rows, sources)
    source_means = summarize_sources_by_dataset(
        all_rows,
        datasets=args.datasets,
        sources=sources,
    )

    student_oracle = {}
    for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']:
        oracle_values = [
            max(
                float(row['metrics'][source][metric])
                for source in student_sources
            )
            for row in all_rows
        ]
        oracle_mean = statistics.fmean(oracle_values)
        teacher_mean = source_means_query_macro['teacher'][metric]
        student_oracle[metric] = {
            'oracle_mean': oracle_mean,
            'teacher_mean': teacher_mean,
            'teacher_gap': teacher_mean - oracle_mean,
        }

    leave_one = {
        metric: leave_one_dataset_out(
            all_rows,
            datasets=args.datasets,
            sources=student_sources,
            metric=metric,
        )
        for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
    }

    dataset_gaps = []
    for dataset in args.datasets:
        rows = [row for row in all_rows if row['dataset'] == dataset]
        if not rows:
            continue
        dataset_gaps.append(
            {
                'dataset': dataset,
                'bm25_recall@100': mean_metric(rows, 'bm25', 'recall@100'),
                'teacher_recall@100': mean_metric(rows, 'teacher', 'recall@100'),
                'best_student_recall@100': max(
                    mean_metric(rows, source, 'recall@100')
                    for source in student_sources
                ),
                'teacher_gap_recall@100': (
                    mean_metric(rows, 'teacher', 'recall@100')
                    - max(
                        mean_metric(rows, source, 'recall@100')
                        for source in student_sources
                    )
                ),
            }
        )

    payload = {
        'config': {
            'data_root': str(args.data_root),
            'run_dir': str(args.run_dir),
            'teacher_run': args.teacher_run,
            'datasets': args.datasets,
            'student_weights': args.student_weights,
            'top_k': args.top_k,
            'bm25_mode': args.bm25_mode,
        },
        'source_means': source_means,
        'source_means_query_macro': source_means_query_macro,
        'student_oracle': student_oracle,
        'leave_one_dataset_out': leave_one,
        'dataset_gaps': dataset_gaps,
        'query_rows': all_rows,
    }
    write_json(args.output_dir / 'gap_adaptive_gate.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote gap diagnostics -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
