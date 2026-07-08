#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import (
    cohort_for_first_positive,
    dataset_from_id,
    first_positive_rank,
    per_query_metrics,
    read_jsonl,
    sort_with_scores,
    stable_bucket,
    split_for_query,
    write_csv,
    write_json,
    write_jsonl,
)


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)
DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build RankStage-L query-level slate dataset with teacher and no-harm guard fields.'
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--teacher-scores', type=Path, required=True)
    parser.add_argument('--teacher-label', default='Qwen3-Reranker-8B-fixedtok')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--split', choices=('train', 'validation', 'test', 'all'), default='validation')
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--slate-depth', type=int, default=200)
    parser.add_argument('--primary-teacher-depth', type=int, default=100)
    parser.add_argument('--diagnostic-teacher-depth', type=int, default=200)
    parser.add_argument('--max-queries-per-surface', type=int, default=0)
    parser.add_argument('--output-prefix', default='rankstage_l_slate')
    return parser.parse_args()


def should_include(row: dict[str, Any], split: str) -> bool:
    if split == 'all':
        return True
    return split_for_query(str(row.get('query_id') or '')) == split


def bucket_for_rank(rank: int) -> str:
    if rank <= 20:
        return 'top20'
    if rank <= 50:
        return '21-50'
    if rank <= 100:
        return '51-100'
    if rank <= 200:
        return '101-200'
    return '201-800'


def qrel_label(label: float) -> str:
    return 'positive' if float(label) > 0.0 else 'unjudged'


def b800_rank_prior(rank: int) -> float:
    return 1.0 / float(rank)


def load_score_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(path):
        surface = str(row.get('surface') or '')
        query_id = str(row.get('query_id') or '')
        if surface and query_id:
            rows[(surface, query_id)] = row
    return rows


def teacher_rank_map(
    *,
    candidate_doc_ids: Sequence[str],
    scores: Sequence[float],
    depth: int,
) -> dict[str, int]:
    active_depth = min(depth, len(candidate_doc_ids), len(scores))
    order = list(range(active_depth))
    order.sort(key=lambda index: (-float(scores[index]), index))
    return {str(candidate_doc_ids[index]): rank for rank, index in enumerate(order, start=1)}


def aligned_teacher_scores(
    *,
    doc_ids: Sequence[str],
    score_row: dict[str, Any],
    depth: int,
) -> tuple[list[float], list[str]] | None:
    scored_doc_ids = [str(value) for value in score_row.get('candidate_doc_ids') or []]
    scores = [float(value) for value in score_row.get('scores') or []]
    if not scored_doc_ids or len(scored_doc_ids) != len(scores):
        return None
    score_by_doc = dict(zip(scored_doc_ids, scores))
    active_depth = min(depth, len(doc_ids))
    missing = [doc_id for doc_id in doc_ids[:active_depth] if doc_id not in score_by_doc]
    if missing:
        return None
    return [score_by_doc[doc_id] for doc_id in doc_ids[:active_depth]], missing


def candidate_record(
    *,
    doc_id: str,
    label: float,
    original_rank: int,
    bm25_score: float | None,
    dense_score: float | None,
    primary_scores: dict[str, float],
    primary_ranks: dict[str, int],
    diagnostic_scores: dict[str, float],
    diagnostic_ranks: dict[str, int],
) -> dict[str, Any]:
    positive = float(label) > 0.0
    return {
        'doc_id': doc_id,
        'doc_text_ref': doc_id,
        'original_rank': original_rank,
        'candidate_bucket': bucket_for_rank(original_rank),
        'qrel_label': qrel_label(label),
        'label': float(label),
        'bm25_score': bm25_score,
        'dense_score': dense_score,
        'b800_rank_prior': b800_rank_prior(original_rank),
        'b800_top20_flag': original_rank <= 20,
        'b800_top20_positive_guard': original_rank <= 20 and positive,
        'teacher_score_depth100': primary_scores.get(doc_id),
        'teacher_rank_depth100': primary_ranks.get(doc_id),
        'teacher_score_depth200': diagnostic_scores.get(doc_id),
        'teacher_rank_depth200': diagnostic_ranks.get(doc_id),
    }


def metric_delta(base: dict[str, Any], candidate: dict[str, Any], key: str) -> float:
    return float(candidate.get(key, 0.0)) - float(base.get(key, 0.0))


def build_slate_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    score_rows = load_score_rows(args.teacher_scores)
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    slate_rows: list[dict[str, Any]] = []
    query_summary_rows: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()
    by_surface: dict[str, Counter[str]] = defaultdict(Counter)
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    by_cohort: dict[str, Counter[str]] = defaultdict(Counter)
    positive_bucket_counts: Counter[str] = Counter()

    for surface, surface_info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        surface_rows = [
            row
            for row in read_jsonl(Path(surface_info['candidate_rows']))
            if should_include(row, args.split)
        ]
        surface_rows.sort(
            key=lambda row: (
                stable_bucket(str(row.get('query_id') or '')),
                str(row.get('query_id') or ''),
            )
        )
        if args.max_queries_per_surface > 0:
            surface_rows = surface_rows[: args.max_queries_per_surface]
        for row in surface_rows:
            counters['input_queries'] += 1
            query_id = str(row.get('query_id') or '')
            doc_ids = [str(value) for value in row.get('candidate_doc_ids') or []]
            labels = [float(value) for value in row.get('labels') or []]
            bm25_scores = [float(value) for value in row.get('bm25_scores') or []]
            dense_scores = [float(value) for value in row.get('dense_scores') or []]
            slate_depth = min(args.slate_depth, len(doc_ids), len(labels))
            doc_ids = doc_ids[:slate_depth]
            labels = labels[:slate_depth]
            bm25_scores = bm25_scores[:slate_depth]
            dense_scores = dense_scores[:slate_depth]
            score_row = score_rows.get((surface, query_id))
            if score_row is None:
                counters['missing_teacher_score_rows'] += 1
                continue

            primary_aligned = aligned_teacher_scores(
                doc_ids=doc_ids,
                score_row=score_row,
                depth=args.primary_teacher_depth,
            )
            diagnostic_aligned = aligned_teacher_scores(
                doc_ids=doc_ids,
                score_row=score_row,
                depth=args.diagnostic_teacher_depth,
            )
            if primary_aligned is None or diagnostic_aligned is None:
                counters['unaligned_teacher_score_rows'] += 1
                continue
            primary_score_values, _primary_missing = primary_aligned
            diagnostic_score_values, _diagnostic_missing = diagnostic_aligned
            primary_doc_ids = doc_ids[: len(primary_score_values)]
            diagnostic_doc_ids = doc_ids[: len(diagnostic_score_values)]
            primary_scores = dict(zip(primary_doc_ids, primary_score_values))
            diagnostic_scores = dict(zip(diagnostic_doc_ids, diagnostic_score_values))
            primary_ranks = teacher_rank_map(
                candidate_doc_ids=primary_doc_ids,
                scores=primary_score_values,
                depth=args.primary_teacher_depth,
            )
            diagnostic_ranks = teacher_rank_map(
                candidate_doc_ids=diagnostic_doc_ids,
                scores=diagnostic_score_values,
                depth=args.diagnostic_teacher_depth,
            )

            baseline_metrics = per_query_metrics(labels)
            primary_sorted = sort_with_scores(
                doc_ids,
                labels,
                primary_score_values + [0.0] * max(0, len(labels) - len(primary_score_values)),
                rerank_depth=min(args.primary_teacher_depth, len(labels)),
            )
            primary_metrics = per_query_metrics(primary_sorted[1])
            baseline_first_rank = first_positive_rank(labels)
            cohort = cohort_for_first_positive(baseline_first_rank)
            split = split_for_query(query_id)
            dataset = dataset_from_id(query_id)
            guard_candidates = [
                index
                for index, label in enumerate(labels[:20])
                if float(label) > 0.0
            ]
            guard_conflicts = sum(
                1
                for index in guard_candidates
                if int(primary_ranks.get(doc_ids[index], 10**9)) > 20
            )
            guard_query_loss = (
                bool(guard_candidates)
                and float(baseline_metrics['hit@20']) > float(primary_metrics['hit@20'])
            )
            recoverable_21_100_positive = any(float(label) > 0.0 for label in labels[20:100])
            recovered_21_100_to_top20 = (
                float(baseline_metrics['hit@20']) < float(primary_metrics['hit@20'])
                and recoverable_21_100_positive
            )

            candidates = []
            for index, (doc_id, label) in enumerate(zip(doc_ids, labels), start=1):
                positive_bucket_counts[bucket_for_rank(index)] += int(float(label) > 0.0)
                candidates.append(
                    candidate_record(
                        doc_id=doc_id,
                        label=label,
                        original_rank=index,
                        bm25_score=bm25_scores[index - 1] if index <= len(bm25_scores) else None,
                        dense_score=dense_scores[index - 1] if index <= len(dense_scores) else None,
                        primary_scores=primary_scores,
                        primary_ranks=primary_ranks,
                        diagnostic_scores=diagnostic_scores,
                        diagnostic_ranks=diagnostic_ranks,
                    )
                )

            slate_row = {
                'surface': surface,
                'query_id': query_id,
                'query_text_ref': query_id,
                'split': split,
                'dataset': dataset,
                'source_family': str(row.get('source_family') or ''),
                'baseline_cohort': cohort,
                'candidate_depth': len(row.get('candidate_doc_ids') or []),
                'slate_depth': slate_depth,
                'teacher_label': args.teacher_label,
                'primary_teacher_depth': args.primary_teacher_depth,
                'diagnostic_teacher_depth': args.diagnostic_teacher_depth,
                'baseline_first_positive_rank': baseline_first_rank,
                'baseline_metrics': baseline_metrics,
                'teacher_depth100_metrics': primary_metrics,
                'b800_top20_positive_guard_count': len(guard_candidates),
                'b800_top20_positive_teacher_conflict_count': guard_conflicts,
                'b800_top20_positive_query_loss': guard_query_loss,
                'has_positive_21_100': recoverable_21_100_positive,
                'recovered_positive_21_100_to_top20': recovered_21_100_to_top20,
                'candidates': candidates,
            }
            slate_rows.append(slate_row)
            counters['slate_queries'] += 1
            counters['guard_candidates'] += len(guard_candidates)
            counters['guard_conflicts'] += guard_conflicts
            counters['guard_query_losses'] += int(guard_query_loss)
            counters['queries_with_positive_21_100'] += int(recoverable_21_100_positive)
            counters['queries_recovered_21_100_to_top20'] += int(recovered_21_100_to_top20)
            by_surface[surface]['queries'] += 1
            by_surface[surface]['guard_candidates'] += len(guard_candidates)
            by_surface[surface]['guard_conflicts'] += guard_conflicts
            by_surface[surface]['guard_query_losses'] += int(guard_query_loss)
            by_split[split]['queries'] += 1
            by_split[split]['guard_candidates'] += len(guard_candidates)
            by_split[split]['guard_conflicts'] += guard_conflicts
            by_split[split]['guard_query_losses'] += int(guard_query_loss)
            by_cohort[cohort]['queries'] += 1
            by_cohort[cohort]['guard_candidates'] += len(guard_candidates)
            by_cohort[cohort]['guard_conflicts'] += guard_conflicts
            by_cohort[cohort]['guard_query_losses'] += int(guard_query_loss)
            query_summary_rows.append({
                'surface': surface,
                'query_id': query_id,
                'split': split,
                'dataset': dataset,
                'source_family': str(row.get('source_family') or ''),
                'baseline_cohort': cohort,
                'slate_depth': slate_depth,
                'baseline_first_positive_rank': baseline_first_rank,
                'baseline_hit@20': baseline_metrics['hit@20'],
                'teacher_depth100_hit@20': primary_metrics['hit@20'],
                'delta_hit@20': metric_delta(baseline_metrics, primary_metrics, 'hit@20'),
                'baseline_ndcg@20': baseline_metrics['ndcg@20'],
                'teacher_depth100_ndcg@20': primary_metrics['ndcg@20'],
                'delta_ndcg@20': metric_delta(baseline_metrics, primary_metrics, 'ndcg@20'),
                'b800_top20_positive_guard_count': len(guard_candidates),
                'b800_top20_positive_teacher_conflict_count': guard_conflicts,
                'b800_top20_positive_query_loss': guard_query_loss,
                'has_positive_21_100': recoverable_21_100_positive,
                'recovered_positive_21_100_to_top20': recovered_21_100_to_top20,
            })

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'manifest': str(args.manifest),
        'manifest_id': manifest.get('manifest_id'),
        'teacher_scores': str(args.teacher_scores),
        'teacher_label': args.teacher_label,
        'split': args.split,
        'surfaces': sorted(selected_surfaces),
        'slate_depth': args.slate_depth,
        'primary_teacher_depth': args.primary_teacher_depth,
        'diagnostic_teacher_depth': args.diagnostic_teacher_depth,
        'counters': dict(sorted(counters.items())),
        'by_surface': {key: dict(value) for key, value in sorted(by_surface.items())},
        'by_split': {key: dict(value) for key, value in sorted(by_split.items())},
        'by_cohort': {key: dict(value) for key, value in sorted(by_cohort.items())},
        'positive_bucket_counts': dict(sorted(positive_bucket_counts.items())),
        'schema': {
            'unit': 'one JSONL row per query; candidates is a top-k list in B800 order',
            'primary_teacher': 'depth100 ranks/scores for student target',
            'diagnostic_teacher': 'depth200 ranks/scores for upper-bound/headroom analysis',
            'guard': 'b800_top20_positive_guard is true only for judged positives originally ranked <=20 by B800',
        },
    }
    return slate_rows, query_summary_rows, summary


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_report(summary: dict[str, Any]) -> str:
    counters = summary['counters']
    lines = [
        '# RankStage-L P3 Slate Dataset Report',
        '',
        f"- Generated at: `{summary['generated_at']}`",
        f"- Manifest id: `{summary.get('manifest_id')}`",
        f"- Split: `{summary['split']}`",
        f"- Teacher: `{summary['teacher_label']}`",
        f"- Slate depth: `{summary['slate_depth']}`",
        f"- Primary teacher depth: `{summary['primary_teacher_depth']}`",
        '',
        '## Summary',
        '',
        '| metric | value |',
        '|---|---:|',
    ]
    for key in (
        'input_queries',
        'slate_queries',
        'missing_teacher_score_rows',
        'unaligned_teacher_score_rows',
        'guard_candidates',
        'guard_conflicts',
        'guard_query_losses',
        'queries_with_positive_21_100',
        'queries_recovered_21_100_to_top20',
    ):
        lines.append(f"| {key} | {counters.get(key, 0)} |")

    lines.extend([
        '',
        '## Guard By Cohort',
        '',
        '| cohort | queries | guard candidates | teacher conflicts | query hit@20 losses |',
        '|---|---:|---:|---:|---:|',
    ])
    for cohort, row in summary['by_cohort'].items():
        lines.append(
            f"| {cohort} | {row.get('queries', 0)} | "
            f"{row.get('guard_candidates', 0)} | {row.get('guard_conflicts', 0)} | "
            f"{row.get('guard_query_losses', 0)} |"
        )

    lines.extend([
        '',
        '## Positive Rank Buckets',
        '',
        '| bucket | positive candidates |',
        '|---|---:|',
    ])
    for bucket, count in summary['positive_bucket_counts'].items():
        lines.append(f"| {bucket} | {count} |")

    lines.extend([
        '',
        '## Schema',
        '',
        '```json',
        json.dumps(summary['schema'], indent=2, sort_keys=True),
        '```',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    slate_rows, query_summary_rows, summary = build_slate_rows(args)
    prefix = args.output_prefix
    slate_path = args.output_root / f'{prefix}.jsonl'
    query_summary_path = args.output_root / f'{prefix}_query_summary.csv'
    summary_path = args.output_root / f'{prefix}_manifest.json'
    report_path = args.output_root / f'{prefix}_report.zh.md'
    summary['outputs'] = {
        'slate_jsonl': str(slate_path),
        'query_summary_csv': str(query_summary_path),
        'manifest_json': str(summary_path),
        'report': str(report_path),
    }
    write_jsonl(slate_path, slate_rows)
    write_csv(query_summary_path, query_summary_rows)
    write_json(summary_path, summary)
    report_path.write_text(render_report(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
