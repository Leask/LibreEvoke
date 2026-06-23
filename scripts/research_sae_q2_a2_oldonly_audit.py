#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import time
from typing import Any, Iterable, Sequence

import torch

from research_sae_m110_full_corpus_index_eval import (
    load_retriever,
    resolve_torch_device,
)
from research_sae_m330_teacher_v2_rows import (
    dataset_from_query_id,
    load_embedding_map,
    positive_indices,
    rank_best_positive,
    score_rows_with_checkpoint,
)


DEFAULT_TEACHER_ROOT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1',
)
DEFAULT_GATE_ROOT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1'
    '/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean',
)
DEFAULT_STUDENT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1'
    '/bm25sae_stagea_best.pt',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-q2-stagea-a2-strong-s0-audit-v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit M330/A13 teacher-v2 rows against the current Q2 A1-best '
            'student. This is the A2-S0 preflight before building an '
            'integrated old-only H160 root.'
        ),
    )
    parser.add_argument('--teacher-root', type=Path, default=DEFAULT_TEACHER_ROOT)
    parser.add_argument('--gate-root', type=Path, default=DEFAULT_GATE_ROOT)
    parser.add_argument('--student-checkpoint', type=Path, default=DEFAULT_STUDENT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--student-query-k', type=int, default=64)
    parser.add_argument('--student-doc-k', type=int, default=96)
    parser.add_argument('--teacher-good-rank', type=int, default=20)
    parser.add_argument('--student-late-rank', type=int, default=20)
    parser.add_argument('--teacher-wide-rank', type=int, default=100)
    parser.add_argument('--student-wide-late-rank', type=int, default=100)
    parser.add_argument('--rank-gap-min', type=int, default=20)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[q2_a2_oldonly_audit] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl_prefix(path: Path, max_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in iter_jsonl(path):
        rows.append(row)
        if max_rows > 0 and len(rows) >= max_rows:
            break
    return rows


def load_query_ids(root: Path) -> set[str]:
    path = root / 'queries.jsonl'
    if not path.exists():
        return set()
    return {str(row.get('id')) for row in iter_jsonl(path)}


def quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def numeric_stats(values: Sequence[float]) -> dict[str, Any]:
    return {
        'count': len(values),
        'mean': statistics.fmean(values) if values else None,
        'p50': quantile(values, 0.50),
        'p90': quantile(values, 0.90),
        'max': max(values) if values else None,
    }


def positive_doc_ids(row: dict[str, Any], *, candidate_k: int) -> list[str]:
    doc_ids = [str(value) for value in row.get('candidate_doc_ids', ())[:candidate_k]]
    labels = [float(value) for value in row.get('labels', ())[:candidate_k]]
    return [
        doc_ids[index]
        for index in positive_indices(labels)
        if index < len(doc_ids)
    ]


def classify_gap(
    *,
    teacher_rank: int | None,
    student_rank: int | None,
    candidate_k: int,
    args: argparse.Namespace,
) -> list[str]:
    if teacher_rank is None:
        return []
    student_effective = student_rank if student_rank is not None else candidate_k + 1
    classes: list[str] = []
    if (
        teacher_rank <= args.teacher_good_rank
        and student_effective > args.student_late_rank
    ):
        classes.append('old_only_top20_gap')
    if (
        teacher_rank <= args.teacher_wide_rank
        and student_effective > args.student_wide_late_rank
    ):
        classes.append('old_only_top100_gap')
    if student_effective - teacher_rank >= args.rank_gap_min:
        classes.append(f'old_only_rank_gap_ge{args.rank_gap_min}')
    if student_rank is None and teacher_rank <= args.teacher_wide_rank:
        classes.append('old_only_absent_positive')
    return classes


def preference_negative_type(preference: dict[str, Any]) -> str:
    value = preference.get('negative_judgement_type')
    if value:
        return str(value)
    if 'negative_label' in preference:
        try:
            label = float(preference['negative_label'])
        except (TypeError, ValueError):
            return 'unknown'
        return 'judged_nonrelevant' if label <= 0.0 else 'judged_positive'
    return 'unknown'


def ratio(count: int, total: int) -> float:
    return float(count) / max(1, int(total))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f'{args.output_dir} exists; pass --overwrite to replace audit files',
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    rows = read_jsonl_prefix(args.teacher_root / 'candidate_rows.jsonl', args.max_rows)
    log(f'loaded teacher rows: {len(rows)}')
    query_ids = {str(row.get('query_id')) for row in rows}
    doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids', ())[:args.candidate_k]
    }
    log(f'loading embeddings: queries={len(query_ids)} docs={len(doc_ids)}')
    query_by_id = load_embedding_map(args.teacher_root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(args.teacher_root / 'documents.jsonl', doc_ids)

    device = resolve_torch_device(args.device)
    query_override = args.student_query_k if args.student_query_k > 0 else None
    doc_override = args.student_doc_k if args.student_doc_k > 0 else None
    log(
        'loading student checkpoint '
        f'{args.student_checkpoint} qk={query_override} dk={doc_override}',
    )
    retriever = load_retriever(
        args.student_checkpoint,
        device=device,
        query_feature_k_override=query_override,
        doc_feature_k_override=doc_override,
    )
    log('scoring teacher rows with student')
    student_scores_by_row = score_rows_with_checkpoint(
        rows,
        query_by_id=query_by_id,
        doc_by_id=doc_by_id,
        retriever=retriever,
        candidate_k=args.candidate_k,
        batch_size=args.batch_size,
        device=device,
    )

    gate_query_ids = load_query_ids(args.gate_root)
    gap_rows: list[dict[str, Any]] = []
    rank_pairs: list[tuple[int, int]] = []
    teacher_ranks: list[float] = []
    student_ranks: list[float] = []
    rank_gaps: list[float] = []
    pair_counts_all: list[float] = []
    pair_counts_gap: list[float] = []
    pair_counts_by_query: defaultdict[str, int] = defaultdict(int)
    pref_type_counts: Counter[str] = Counter()
    pref_type_counts_gap: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    dataset_counts_all: Counter[str] = Counter()
    dataset_counts_gap: Counter[str] = Counter()
    source_counts_gap: Counter[str] = Counter()
    category_counts_gap: Counter[str] = Counter()
    missing_student_scores = 0
    rows_with_positive_in_candidate = 0
    rows_with_pairwise_preferences = 0
    m330_old_only_rows = 0
    m330_old_only_gap_rows = 0

    for row_index, (row, student_scores) in enumerate(zip(rows, student_scores_by_row)):
        labels = [float(value) for value in row.get('labels', ())[:args.candidate_k]]
        dataset = dataset_from_query_id(str(row.get('query_id', '')))
        dataset_counts_all[dataset] += 1
        if positive_indices(labels):
            rows_with_positive_in_candidate += 1
        preferences = [
            pref for pref in row.get('old_teacher_pairwise_preferences') or []
            if isinstance(pref, dict)
        ]
        pair_count = len(preferences)
        pair_counts_all.append(float(pair_count))
        if pair_count:
            rows_with_pairwise_preferences += 1
        for pref in preferences:
            pref_type_counts[preference_negative_type(pref)] += 1
        if bool(row.get('old_only_positive_flag')):
            m330_old_only_rows += 1

        if student_scores is None:
            missing_student_scores += 1
            continue
        old_scores = [
            float(value)
            for value in row.get('old_teacher_scores', ())[:args.candidate_k]
        ]
        teacher_rank = rank_best_positive(old_scores, labels)
        student_rank = rank_best_positive(student_scores[:args.candidate_k], labels)
        if teacher_rank is None:
            continue
        teacher_ranks.append(float(teacher_rank))
        if student_rank is not None:
            student_ranks.append(float(student_rank))
            rank_pairs.append((teacher_rank, student_rank))
            rank_gaps.append(float(student_rank - teacher_rank))
        else:
            rank_gaps.append(float(args.candidate_k + 1 - teacher_rank))

        classes = classify_gap(
            teacher_rank=teacher_rank,
            student_rank=student_rank,
            candidate_k=args.candidate_k,
            args=args,
        )
        if not classes:
            continue
        for gap_class in classes:
            class_counts[gap_class] += 1
        if bool(row.get('old_only_positive_flag')):
            m330_old_only_gap_rows += 1
        query_id = str(row.get('query_id'))
        pair_counts_gap.append(float(pair_count))
        pair_counts_by_query[query_id] += pair_count
        for pref in preferences:
            pref_type_counts_gap[preference_negative_type(pref)] += 1
        dataset_counts_gap[dataset] += 1
        source_counts_gap[str(row.get('source_family') or 'unknown')] += 1
        category_counts_gap[str(row.get('row_category') or 'unknown')] += 1
        gap_rows.append(
            {
                'row_index': row_index,
                'row_id': str(row.get('id') or row_index),
                'query_id': query_id,
                'dataset': dataset,
                'source_family': str(row.get('source_family') or 'unknown'),
                'row_category': str(row.get('row_category') or 'unknown'),
                'old_teacher_rank': int(teacher_rank),
                'student_a1_rank': int(student_rank) if student_rank is not None else None,
                'rank_gap': (
                    int(student_rank - teacher_rank)
                    if student_rank is not None
                    else None
                ),
                'gap_classes': classes,
                'm330_old_only_positive_flag': bool(row.get('old_only_positive_flag')),
                'old_teacher_pair_count': pair_count,
                'positive_doc_ids': positive_doc_ids(row, candidate_k=args.candidate_k),
            },
        )

    gap_query_ids = {row['query_id'] for row in gap_rows}
    gap_pair_total = int(sum(pair_counts_gap))
    gap_pref_known = (
        sum(pref_type_counts_gap.values()) - pref_type_counts_gap.get('unknown', 0)
    )
    gap_pref_judged = (
        pref_type_counts_gap.get('judged_nonrelevant', 0)
        + pref_type_counts_gap.get('explicit_low_grade', 0)
        + pref_type_counts_gap.get('judged_negative', 0)
    )
    gate_overlap = sorted(gap_query_ids & gate_query_ids)
    per_query_pair_counts = [float(value) for value in pair_counts_by_query.values()]

    summary = {
        'schema_version': 1,
        'inputs': {
            'teacher_root': str(args.teacher_root),
            'student_checkpoint': str(args.student_checkpoint),
            'gate_root': str(args.gate_root),
            'candidate_k': args.candidate_k,
            'student_query_k': query_override,
            'student_doc_k': doc_override,
            'max_rows': args.max_rows,
        },
        'thresholds': {
            'teacher_good_rank': args.teacher_good_rank,
            'student_late_rank': args.student_late_rank,
            'teacher_wide_rank': args.teacher_wide_rank,
            'student_wide_late_rank': args.student_wide_late_rank,
            'rank_gap_min': args.rank_gap_min,
        },
        'total_rows': len(rows),
        'scored_rows': len(rows) - missing_student_scores,
        'missing_student_scores': missing_student_scores,
        'rows_with_positive_in_candidate': rows_with_positive_in_candidate,
        'm330_old_only_positive_flag_rows': m330_old_only_rows,
        'm330_old_only_positive_flag_gap_rows': m330_old_only_gap_rows,
        'rows_with_pairwise_preferences': rows_with_pairwise_preferences,
        'pair_preferences_total': int(sum(pair_counts_all)),
        'pair_preferences_per_row': numeric_stats(pair_counts_all),
        'negative_judgement_type_counts': dict(sorted(pref_type_counts.items())),
        'all_dataset_distribution': dict(sorted(dataset_counts_all.items())),
        'student_vs_teacher_rank': {
            'teacher_rank_pos': numeric_stats(teacher_ranks),
            'student_rank_pos': numeric_stats(student_ranks),
            'rank_gap_student_minus_teacher': numeric_stats(rank_gaps),
        },
        'a2_s0_oldonly_failure': {
            'total_oldonly_rows': len(gap_rows),
            'oldonly_query_count': len(gap_query_ids),
            'oldonly_positive_count': sum(
                len(row['positive_doc_ids']) for row in gap_rows
            ),
            'rows_with_oldonly_positive_in_top160': len(gap_rows),
            'rows_with_pairwise_preferences': sum(
                1 for row in gap_rows if row['old_teacher_pair_count'] > 0
            ),
            'pair_preferences_total': gap_pair_total,
            'pair_preferences_per_row': numeric_stats(pair_counts_gap),
            'pair_preferences_per_query': numeric_stats(per_query_pair_counts),
            'negative_judgement_type_counts': dict(
                sorted(pref_type_counts_gap.items()),
            ),
            'judged_negative_ratio': ratio(gap_pref_judged, gap_pair_total),
            'known_negative_type_ratio': ratio(gap_pref_known, gap_pair_total),
            'unjudged_negative_ratio': ratio(
                pref_type_counts_gap.get('unjudged_soft_negative', 0),
                gap_pair_total,
            ),
            'unknown_negative_type_ratio': ratio(
                pref_type_counts_gap.get('unknown', 0),
                gap_pair_total,
            ),
            'dataset_distribution': dict(sorted(dataset_counts_gap.items())),
            'source_distribution': dict(source_counts_gap.most_common()),
            'row_category_distribution': dict(sorted(category_counts_gap.items())),
            'gap_class_distribution': dict(sorted(class_counts.items())),
            'teacher_rank_pos': numeric_stats(
                [float(row['old_teacher_rank']) for row in gap_rows],
            ),
            'student_rank_pos': numeric_stats(
                [
                    float(row['student_a1_rank'])
                    for row in gap_rows
                    if row['student_a1_rank'] is not None
                ],
            ),
            'rank_gap': numeric_stats(
                [
                    float(row['rank_gap'])
                    for row in gap_rows
                    if row['rank_gap'] is not None
                ],
            ),
            'overlap_with_gate_queries': len(gate_overlap),
            'heldout_gate_query_overlap_rate': ratio(len(gate_overlap), len(gap_query_ids)),
        },
        'notes': [
            (
                'M330 candidate surface is candidate_k=100, so true absent '
                'positives outside top100/top160 cannot be detected in this audit.'
            ),
            (
                'M330 pairwise preferences do not carry negative_judgement_type; '
                'unknown_negative_type_ratio must be improved by the integrated '
                'root builder before safe pairwise training.'
            ),
        ],
        'elapsed_seconds': time.perf_counter() - started,
    }

    write_json(args.output_dir / 'a2_s0_oldonly_audit_summary.json', summary)
    with (args.output_dir / 'a2_s0_oldonly_gap_rows.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row in gap_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')

    report_lines = [
        '# A2-S0 Old-Only Audit',
        '',
        f'- total_rows: {summary["total_rows"]}',
        f'- scored_rows: {summary["scored_rows"]}',
        f'- m330_old_only_positive_flag_rows: {m330_old_only_rows}',
        f'- a2_s0_oldonly_failure_rows: {len(gap_rows)}',
        f'- oldonly_query_count: {len(gap_query_ids)}',
        f'- gap_pair_preferences_total: {gap_pair_total}',
        (
            '- judged_negative_ratio: '
            f'{summary["a2_s0_oldonly_failure"]["judged_negative_ratio"]:.6f}'
        ),
        (
            '- unknown_negative_type_ratio: '
            f'{summary["a2_s0_oldonly_failure"]["unknown_negative_type_ratio"]:.6f}'
        ),
        f'- overlap_with_gate_queries: {len(gate_overlap)}',
        '',
        '## Gap Classes',
        '',
        json.dumps(dict(sorted(class_counts.items())), indent=2, sort_keys=True),
        '',
        '## Dataset Distribution',
        '',
        json.dumps(dict(sorted(dataset_counts_gap.items())), indent=2, sort_keys=True),
        '',
        '## Notes',
        '',
        '- This audit is limited to the M330 candidate_k=100 surface.',
        '- Safe negative labels are not available in M330 pairwise preferences.',
        '',
    ]
    (args.output_dir / 'a2_s0_oldonly_audit_report.md').write_text(
        '\n'.join(report_lines),
        encoding='utf-8',
    )
    log(f'wrote audit to {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
