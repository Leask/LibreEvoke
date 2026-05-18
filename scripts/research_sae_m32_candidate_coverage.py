#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json
from research_sae_m29_query_ranking_train import (
    DEFAULT_CHECKPOINT,
    DEFAULT_DATASETS,
    DEFAULT_PREFIX_CACHE,
    build_context,
    build_examples,
    current_student_rankings,
)
from research_sae_m32_materialize_teacher import DEFAULT_OUTPUT_ROOT


DEFAULT_DATA_ROOT = DEFAULT_OUTPUT_ROOT / 'm32-train-20k-q300'
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / 'results/sae/m32/candidate-coverage'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Report M32 candidate coverage before final-ranking training.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--student-sae-weight', type=float, default=0.75)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-candidates', type=int, default=220)
    parser.add_argument('--qrel-target-boost', type=float, default=0.0)
    return parser.parse_args()


def available_datasets(data_root: Path, datasets: list[str]) -> list[str]:
    return [
        dataset
        for dataset in datasets
        if (data_root / dataset / 'documents.jsonl').exists()
    ]


def summarize_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    context = build_context(dataset=dataset, args=args)
    current = current_student_rankings(context=context, args=args)
    examples = build_examples(context=context, current_student=current, args=args)
    example_by_query = {example.query_id: example for example in examples}
    candidate_counts: list[int] = []
    qrel_total = 0
    qrel_covered = 0
    teacher_top20_total = 0
    teacher_top20_covered = 0
    teacher_top100_total = 0
    teacher_top100_covered = 0
    missing_qrel_queries = 0
    for query in context.queries:
        positives = {
            doc_id
            for doc_id, gain in context.quality_qrels[query.record_id].items()
            if gain > 0.0
        }
        example = example_by_query.get(query.record_id)
        candidate_ids = set(example.candidate_ids) if example is not None else set()
        if example is not None:
            candidate_counts.append(len(example.candidate_ids))
        if positives:
            qrel_total += len(positives)
            covered = len(positives & candidate_ids)
            qrel_covered += covered
            if covered < len(positives):
                missing_qrel_queries += 1
        teacher_rows = context.teacher_rankings.get(query.record_id, [])
        top20 = {doc_id for doc_id, _score in teacher_rows[:20]}
        top100 = {doc_id for doc_id, _score in teacher_rows[:100]}
        teacher_top20_total += len(top20)
        teacher_top20_covered += len(top20 & candidate_ids)
        teacher_top100_total += len(top100)
        teacher_top100_covered += len(top100 & candidate_ids)

    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else 0.0

    return {
        'dataset': dataset,
        'documents': len(context.documents),
        'queries': len(context.queries),
        'examples': len(examples),
        'qrel_pairs': qrel_total,
        'qrel_coverage': ratio(qrel_covered, qrel_total),
        'qrel_covered': qrel_covered,
        'missing_qrel_queries': missing_qrel_queries,
        'teacher_top20_coverage': ratio(
            teacher_top20_covered,
            teacher_top20_total,
        ),
        'teacher_top100_coverage': ratio(
            teacher_top100_covered,
            teacher_top100_total,
        ),
        'candidate_docs_mean': statistics.fmean(candidate_counts)
        if candidate_counts else 0.0,
        'candidate_docs_max': max(candidate_counts) if candidate_counts else 0,
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M32 Candidate Coverage Report',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `data_root`: `{payload['config']['data_root']}`",
        f"- `candidate_k`: `{payload['config']['candidate_k']}`",
        f"- `max_candidates`: `{payload['config']['max_candidates']}`",
        '',
        '## Summary',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| Datasets | {payload['summary']['datasets']} |",
        f"| Queries | {payload['summary']['queries']} |",
        f"| Qrel coverage | {payload['summary']['qrel_coverage']:.4f} |",
        (
            '| Teacher top20 coverage | '
            f"{payload['summary']['teacher_top20_coverage']:.4f} |"
        ),
        (
            '| Teacher top100 coverage | '
            f"{payload['summary']['teacher_top100_coverage']:.4f} |"
        ),
        f"| Candidate docs mean | {payload['summary']['candidate_docs_mean']:.1f} |",
        '',
        '## Datasets',
        '',
        (
            '| Dataset | Queries | Qrels | Qrel coverage | Teacher@20 | '
            'Teacher@100 | Mean candidates | Missing-qrel queries |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['datasets']:
        lines.append(
            f"| `{row['dataset']}` | {row['queries']} | {row['qrel_pairs']} | "
            f"{row['qrel_coverage']:.4f} | "
            f"{row['teacher_top20_coverage']:.4f} | "
            f"{row['teacher_top100_coverage']:.4f} | "
            f"{row['candidate_docs_mean']:.1f} | "
            f"{row['missing_qrel_queries']} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    datasets = available_datasets(args.data_root, args.datasets)
    rows = [summarize_dataset(dataset, args) for dataset in datasets]
    total_qrels = sum(row['qrel_pairs'] for row in rows)
    total_qrel_covered = sum(row['qrel_covered'] for row in rows)
    summary = {
        'datasets': len(rows),
        'documents': sum(row['documents'] for row in rows),
        'queries': sum(row['queries'] for row in rows),
        'qrel_coverage': (
            total_qrel_covered / total_qrels if total_qrels else 0.0
        ),
        'teacher_top20_coverage': statistics.fmean(
            row['teacher_top20_coverage'] for row in rows
        ) if rows else 0.0,
        'teacher_top100_coverage': statistics.fmean(
            row['teacher_top100_coverage'] for row in rows
        ) if rows else 0.0,
        'candidate_docs_mean': statistics.fmean(
            row['candidate_docs_mean'] for row in rows
        ) if rows else 0.0,
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'data_root': str(args.data_root),
            'datasets': datasets,
            'teacher_run': args.teacher_run,
            'candidate_k': args.candidate_k,
            'max_candidates': args.max_candidates,
        },
        'summary': summary,
        'datasets': rows,
    }
    ensure_dir(args.output_dir)
    write_json(args.output_dir / 'm32_candidate_coverage.json', payload)
    render_markdown(payload, args.output_dir / 'm32_candidate_coverage.md')
    print(f'wrote M32 candidate coverage -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
