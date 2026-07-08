#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from rankstage_l_common import read_jsonl, write_csv, write_json, write_jsonl


QUERY_KEY = tuple[str, str]
METRICS = ('ndcg@20', 'mrr@20', 'hit@20', 'hit@50', 'hit@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a RankStage-L2 teacher/student closure ledger.'
    )
    parser.add_argument('--teacher-summary', type=Path, required=True)
    parser.add_argument('--teacher-per-query', type=Path, required=True)
    parser.add_argument('--student-summary', type=Path, required=True)
    parser.add_argument('--student-per-query', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--teacher-scores', type=Path)
    parser.add_argument('--student-scores', type=Path)
    parser.add_argument('--rank-depth', type=int, default=20)
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def key_for(row: dict[str, Any]) -> QUERY_KEY:
    return (str(row.get('surface') or ''), str(row.get('query_id') or ''))


def as_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_int(value: Any) -> int | None:
    if value is None or value == '':
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if abs(denominator) < 1e-12:
        return None
    return float(numerator) / float(denominator)


def numeric_stats(values: Iterable[float | None]) -> dict[str, Any]:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return {'count': 0}
    clean.sort()
    return {
        'count': len(clean),
        'mean': statistics.fmean(clean),
        'min': clean[0],
        'p50': clean[len(clean) // 2],
        'max': clean[-1],
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs)
    den_y = sum((y - mean_y) ** 2 for y in ys)
    den = math.sqrt(den_x * den_y)
    if den <= 0.0:
        return None
    return num / den


def rank_values(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: (values[idx], idx))
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        avg_rank = (index + 1 + end) / 2.0
        for pos in range(index, end):
            ranks[order[pos]] = avg_rank
        index = end
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return pearson(rank_values(xs), rank_values(ys))


def kendall_tau_from_ranks(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    concordant = 0
    discordant = 0
    for left in range(len(xs)):
        for right in range(left + 1, len(xs)):
            dx = xs[left] - xs[right]
            dy = ys[left] - ys[right]
            product = dx * dy
            if product > 0:
                concordant += 1
            elif product < 0:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return None
    return (concordant - discordant) / total


def load_score_rows(path: Path | None, *, depth: int) -> dict[QUERY_KEY, dict[str, Any]]:
    if path is None:
        return {}
    rows: dict[QUERY_KEY, dict[str, Any]] = {}
    for row in read_jsonl(path):
        docs = [str(doc_id) for doc_id in (row.get('candidate_doc_ids') or [])[:depth]]
        scores = [float(value) for value in (row.get('scores') or [])[: len(docs)]]
        order = sorted(range(len(docs)), key=lambda idx: (-scores[idx], idx))
        ordered_docs = [docs[idx] for idx in order]
        ranks = {doc_id: rank for rank, doc_id in enumerate(ordered_docs, start=1)}
        row_key = (str(row.get('surface') or ''), str(row.get('query_id') or ''))
        rows[row_key] = {
            'docs': docs,
            'scores_by_doc': dict(zip(docs, scores)),
            'ordered_docs': ordered_docs,
            'ranks': ranks,
        }
    return rows


def overlap_fraction(left: list[str], right: list[str], k: int) -> float | None:
    if not left or not right:
        return None
    kk = min(k, len(left), len(right))
    if kk <= 0:
        return None
    return len(set(left[:kk]) & set(right[:kk])) / float(kk)


def score_alignment(
    teacher: dict[str, Any] | None,
    student: dict[str, Any] | None,
    *,
    depth: int,
) -> dict[str, Any]:
    if not teacher or not student:
        return {'score_alignment_available': False}
    common_docs = [
        doc_id
        for doc_id in teacher['docs'][:depth]
        if doc_id in student['scores_by_doc']
    ]
    if len(common_docs) < 2:
        return {'score_alignment_available': False, 'common_docs': len(common_docs)}
    teacher_scores = [teacher['scores_by_doc'][doc_id] for doc_id in common_docs]
    student_scores = [student['scores_by_doc'][doc_id] for doc_id in common_docs]
    teacher_rank_values = [float(teacher['ranks'][doc_id]) for doc_id in common_docs]
    student_rank_values = [float(student['ranks'][doc_id]) for doc_id in common_docs]
    output: dict[str, Any] = {
        'score_alignment_available': True,
        'common_docs': len(common_docs),
        'score_pearson': pearson(teacher_scores, student_scores),
        'score_spearman': spearman(teacher_scores, student_scores),
        'rank_spearman': spearman(
            [-value for value in teacher_rank_values],
            [-value for value in student_rank_values],
        ),
        'rank_kendall_tau': kendall_tau_from_ranks(teacher_rank_values, student_rank_values),
    }
    for k in (1, 3, 5, 10, 20):
        output[f'top{k}_overlap'] = overlap_fraction(
            teacher['ordered_docs'],
            student['ordered_docs'],
            min(k, depth),
        )
    return output


def hit_lost(row: dict[str, Any], metric: str) -> bool:
    hit = as_float(row.get(metric))
    delta = as_float(row.get(f'delta_{metric}'))
    baseline = hit - delta
    return baseline > hit


def noharm_counts(rows: Iterable[dict[str, Any]], prefix: str = '') -> dict[str, int]:
    counts = {}
    for metric in ('hit@20', 'hit@50', 'hit@100'):
        counts[f'{prefix}lost_{metric}'] = sum(1 for row in rows if hit_lost(row, metric))
    return counts


def summary_lost_hits(summary: dict[str, Any]) -> dict[str, int]:
    output = {'lost_hit@20': 0, 'lost_hit@50': 0, 'lost_hit@100': 0}
    for payload in (summary.get('noharm') or {}).values():
        for metric in output:
            output[metric] += int(payload.get(metric, 0) or 0)
    return output


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    teacher_delta = statistics.fmean(as_float(row['teacher_delta_ndcg@20']) for row in rows)
    student_delta = statistics.fmean(as_float(row['student_delta_ndcg@20']) for row in rows)
    return {
        'queries': len(rows),
        'teacher_delta_ndcg@20': teacher_delta,
        'student_delta_ndcg@20': student_delta,
        'closure_ratio_ndcg@20': safe_ratio(student_delta, teacher_delta),
        'teacher_win_loss': dict(Counter(str(row.get('teacher_win_loss_ndcg@20')) for row in rows)),
        'student_win_loss': dict(Counter(str(row.get('student_win_loss_ndcg@20')) for row in rows)),
        'extra_student_lost_hit@20': sum(
            int(row.get('extra_student_lost_hit@20') or 0) for row in rows
        ),
        'extra_student_lost_hit@50': sum(
            int(row.get('extra_student_lost_hit@50') or 0) for row in rows
        ),
        'extra_student_lost_hit@100': sum(
            int(row.get('extra_student_lost_hit@100') or 0) for row in rows
        ),
    }


def group_by(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field) or 'unknown')].append(row)
    return {key: summarize_group(items) for key, items in sorted(groups.items())}


def build_report(summary: dict[str, Any]) -> str:
    closure = summary['closure']
    lines = [
        f"# {summary['label']}",
        '',
        '## Closure',
        '',
        '| metric | value |',
        '| --- | ---: |',
        f"| teacher ΔNDCG@20 | {closure['teacher_delta_ndcg@20']:.6f} |",
        f"| student ΔNDCG@20 | {closure['student_delta_ndcg@20']:.6f} |",
        f"| closure ratio | {closure['closure_ratio_ndcg@20']:.4f} |",
        f"| overlap queries | {closure['overlap_queries']} |",
        '',
        '## No-harm',
        '',
        '| metric | teacher | student | extra student-only |',
        '| --- | ---: | ---: | ---: |',
    ]
    for metric in ('hit@20', 'hit@50', 'hit@100'):
        lines.append(
            f"| lost_{metric} | "
            f"{summary['teacher_lost_hits'][f'lost_{metric}']} | "
            f"{summary['student_lost_hits'][f'lost_{metric}']} | "
            f"{summary['extra_student_lost_hits'][f'extra_student_lost_{metric}']} |"
        )
    lines.extend([
        '',
        '## Rank Alignment',
        '',
        '| metric | mean | count |',
        '| --- | ---: | ---: |',
    ])
    for metric, payload in summary['score_alignment'].items():
        if metric == 'available_queries':
            continue
        lines.append(
            f"| {metric} | {payload.get('mean', 0.0):.6f} | {payload.get('count', 0)} |"
        )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    teacher_summary = json.loads(args.teacher_summary.read_text(encoding='utf-8'))
    student_summary = json.loads(args.student_summary.read_text(encoding='utf-8'))
    teacher_rows = {key_for(row): row for row in read_csv_rows(args.teacher_per_query)}
    student_rows = {key_for(row): row for row in read_csv_rows(args.student_per_query)}
    teacher_scores = load_score_rows(args.teacher_scores, depth=args.rank_depth)
    student_scores = load_score_rows(args.student_scores, depth=args.rank_depth)

    overlap_keys = sorted(set(teacher_rows) & set(student_rows))
    ledger_rows: list[dict[str, Any]] = []
    for row_key in overlap_keys:
        teacher = teacher_rows[row_key]
        student = student_rows[row_key]
        alignment = score_alignment(
            teacher_scores.get(row_key),
            student_scores.get(row_key),
            depth=args.rank_depth,
        )
        teacher_delta = as_float(teacher.get('delta_ndcg@20'))
        student_delta = as_float(student.get('delta_ndcg@20'))
        row: dict[str, Any] = {
            'surface': row_key[0],
            'query_id': row_key[1],
            'split': student.get('split') or teacher.get('split'),
            'dataset': student.get('dataset') or teacher.get('dataset'),
            'source_family': student.get('source_family') or teacher.get('source_family'),
            'baseline_cohort': student.get('baseline_cohort') or teacher.get('baseline_cohort'),
            'teacher_delta_ndcg@20': teacher_delta,
            'student_delta_ndcg@20': student_delta,
            'query_closure_ratio_ndcg@20': safe_ratio(student_delta, teacher_delta),
            'teacher_win_loss_ndcg@20': teacher.get('win_loss_ndcg@20'),
            'student_win_loss_ndcg@20': student.get('win_loss_ndcg@20'),
            'teacher_first_positive_rank': as_int(teacher.get('first_positive_rank')),
            'student_first_positive_rank': as_int(student.get('first_positive_rank')),
            'baseline_first_positive_rank': as_int(student.get('baseline_first_positive_rank')),
        }
        for metric in ('hit@20', 'hit@50', 'hit@100'):
            teacher_lost = hit_lost(teacher, metric)
            student_lost = hit_lost(student, metric)
            row[f'teacher_lost_{metric}'] = int(teacher_lost)
            row[f'student_lost_{metric}'] = int(student_lost)
            row[f'extra_student_lost_{metric}'] = int(student_lost and not teacher_lost)
        row.update(alignment)
        ledger_rows.append(row)

    teacher_delta = as_float((teacher_summary.get('deltas') or {}).get('ndcg@20'))
    student_delta = as_float((student_summary.get('deltas') or {}).get('ndcg@20'))
    overlap_teacher_delta = (
        statistics.fmean(as_float(row['teacher_delta_ndcg@20']) for row in ledger_rows)
        if ledger_rows
        else 0.0
    )
    overlap_student_delta = (
        statistics.fmean(as_float(row['student_delta_ndcg@20']) for row in ledger_rows)
        if ledger_rows
        else 0.0
    )
    align_fields = (
        'score_pearson',
        'score_spearman',
        'rank_spearman',
        'rank_kendall_tau',
        'top1_overlap',
        'top3_overlap',
        'top5_overlap',
        'top10_overlap',
        'top20_overlap',
    )
    score_alignment_summary = {
        field: numeric_stats(row.get(field) for row in ledger_rows)
        for field in align_fields
    }
    score_alignment_summary['available_queries'] = sum(
        1 for row in ledger_rows if row.get('score_alignment_available')
    )

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'inputs': {
            'teacher_summary': str(args.teacher_summary),
            'teacher_per_query': str(args.teacher_per_query),
            'teacher_scores': str(args.teacher_scores) if args.teacher_scores else None,
            'student_summary': str(args.student_summary),
            'student_per_query': str(args.student_per_query),
            'student_scores': str(args.student_scores) if args.student_scores else None,
            'rank_depth': args.rank_depth,
        },
        'closure': {
            'teacher_delta_ndcg@20': teacher_delta,
            'student_delta_ndcg@20': student_delta,
            'closure_ratio_ndcg@20': safe_ratio(student_delta, teacher_delta),
            'overlap_queries': len(ledger_rows),
            'overlap_teacher_delta_ndcg@20': overlap_teacher_delta,
            'overlap_student_delta_ndcg@20': overlap_student_delta,
            'overlap_closure_ratio_ndcg@20': safe_ratio(
                overlap_student_delta,
                overlap_teacher_delta,
            ),
            'teacher_query_count': int(teacher_summary.get('query_count') or len(teacher_rows)),
            'student_query_count': int(student_summary.get('query_count') or len(student_rows)),
        },
        'teacher_lost_hits': summary_lost_hits(teacher_summary),
        'student_lost_hits': summary_lost_hits(student_summary),
        'extra_student_lost_hits': {
            f'extra_student_lost_{metric}': sum(
                int(row.get(f'extra_student_lost_{metric}') or 0) for row in ledger_rows
            )
            for metric in ('hit@20', 'hit@50', 'hit@100')
        },
        'score_alignment': score_alignment_summary,
        'by_surface': group_by(ledger_rows, 'surface'),
        'by_dataset': group_by(ledger_rows, 'dataset'),
        'by_cohort': group_by(ledger_rows, 'baseline_cohort'),
        'win_loss_pairs': dict(
            Counter(
                f"{row.get('teacher_win_loss_ndcg@20')}->{row.get('student_win_loss_ndcg@20')}"
                for row in ledger_rows
            )
        ),
    }

    summary_path = args.output_root / f'{args.label}_summary.json'
    csv_path = args.output_root / f'{args.label}_query_ledger.csv'
    jsonl_path = args.output_root / f'{args.label}_query_ledger.jsonl'
    report_path = args.output_root / f'{args.label}_report.zh.md'
    summary['outputs'] = {
        'summary_json': str(summary_path),
        'query_ledger_csv': str(csv_path),
        'query_ledger_jsonl': str(jsonl_path),
        'report': str(report_path),
    }

    write_json(summary_path, summary)
    write_csv(csv_path, ledger_rows)
    write_jsonl(jsonl_path, ledger_rows)
    report_path.write_text(build_report(summary), encoding='utf-8')
    print(json.dumps(summary['outputs'], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
