#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import time
from typing import Any, Iterable, Sequence


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_ROOT = (
    RUNS_ROOT / 'ii42-q2-stagea-a2-strong-h160-q96oldonly-fns-ce-root-v1'
)
DEFAULT_GATE_ROOT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-data-mined-hard-v1'
    / 'embedded_candidate_roots_h160_clean'
    / 'q1_gate_dev_pplx_candidate_root_h160_clean'
)
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'ii42-q2-stagea-a2-s1-root-audit-v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit an already-built Q2 A2 old-only overlay candidate root. '
            'This is a row-level data audit: it does not rescore checkpoints '
            'and it does not construct pairwise preferences.'
        ),
    )
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--gate-root', type=Path, default=DEFAULT_GATE_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--sample-rows-out', type=int, default=100)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[q2_a2_oldonly_root_audit] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def load_query_ids(root: Path) -> set[str]:
    path = root / 'queries.jsonl'
    if not path.exists():
        return set()
    return {str(row.get('id')) for row in iter_jsonl(path)}


def dataset_from_query_id(query_id: str) -> str:
    parts = str(query_id).split(':')
    if len(parts) >= 2 and parts[0] == 'beir15':
        return parts[1]
    return 'unknown'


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


def ratio(count: int, total: int) -> float:
    return float(count) / max(1, int(total))


def top_counter(counter: Counter[str], limit: int = 200) -> dict[str, int]:
    return dict(counter.most_common(limit))


def normalized_source_flags(row: dict[str, Any]) -> dict[str, bool]:
    flags = row.get('candidate_source_flags')
    if not isinstance(flags, dict):
        return {'h160_clean_original_candidates': True}
    return {str(key): bool(value) for key, value in flags.items()}


def source_flag_signature(flags: dict[str, bool]) -> str:
    active = sorted(key for key, value in flags.items() if value)
    return '|'.join(active) if active else 'none'


def is_oldonly_row(row: dict[str, Any]) -> bool:
    if bool(row.get('old_only_positive_flag')):
        return True
    flags = normalized_source_flags(row)
    if flags.get('oldonly_q96_teacher_high_a1_low'):
        return True
    row_id = str(row.get('id') or '')
    return row_id.startswith('q2-a2-oldonly')


def coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_qrels(root: Path) -> tuple[dict[str, dict[str, float]], str, str]:
    json_path = root / 'quality_qrels.json'
    jsonl_path = root / 'quality_qrels.jsonl'
    if json_path.exists():
        raw = load_json(json_path)
        qrels: dict[str, dict[str, float]] = {}
        if isinstance(raw, dict):
            for query_id, docs in raw.items():
                if not isinstance(docs, dict):
                    continue
                qrels[str(query_id)] = {
                    str(doc_id): float(score)
                    for doc_id, score in docs.items()
                    if coerce_float(score) is not None
                }
        return qrels, str(json_path), 'json_object'

    if jsonl_path.exists():
        qrels = defaultdict(dict)
        for row in iter_jsonl(jsonl_path):
            query_id = row.get('query_id', row.get('qid', row.get('query')))
            doc_id = row.get('doc_id', row.get('document_id', row.get('pid')))
            score = row.get('score', row.get('grade', row.get('label', row.get('relevance'))))
            numeric = coerce_float(score)
            if query_id is None or doc_id is None or numeric is None:
                continue
            qrels[str(query_id)][str(doc_id)] = numeric
        return {key: dict(value) for key, value in qrels.items()}, str(jsonl_path), 'jsonl_rows'

    return {}, 'missing', 'missing'


def label_positive_doc_ids(
    doc_ids: Sequence[str],
    labels: Sequence[float],
) -> set[str]:
    return {
        str(doc_ids[index])
        for index, value in enumerate(labels)
        if index < len(doc_ids) and float(value) > 0.0
    }


def row_audit_stats(
    row: dict[str, Any],
    *,
    candidate_k: int,
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    query_id = str(row.get('query_id') or '')
    doc_ids = [str(value) for value in row.get('candidate_doc_ids', ())[:candidate_k]]
    labels = [float(value) for value in row.get('labels', ())[:candidate_k]]
    row_k = min(len(doc_ids), len(labels), candidate_k)
    doc_ids = doc_ids[:row_k]
    labels = labels[:row_k]
    qrels_for_query = qrels.get(query_id, {})
    qrel_positive_docs = {
        str(doc_id)
        for doc_id, grade in qrels_for_query.items()
        if float(grade) > 0.0
    }
    qrel_nonpositive_docs = {
        str(doc_id)
        for doc_id, grade in qrels_for_query.items()
        if float(grade) <= 0.0
    }
    label_positive_docs = label_positive_doc_ids(doc_ids, labels)
    qrel_positive_in_candidates = {
        doc_id for doc_id in doc_ids if doc_id in qrel_positive_docs
    }
    qrel_nonpositive_in_candidates = {
        doc_id for doc_id in doc_ids if doc_id in qrel_nonpositive_docs
    }
    judged_in_candidates = qrel_positive_in_candidates | qrel_nonpositive_in_candidates
    label_nonpositive_count = row_k - len(label_positive_docs)
    unjudged_docs = [doc_id for doc_id in doc_ids if doc_id not in qrels_for_query]
    unjudged_nonpositive_docs = [
        doc_id
        for doc_id, label in zip(doc_ids, labels)
        if label <= 0.0 and doc_id not in qrels_for_query
    ]
    label_positive_not_qrel_docs = label_positive_docs - qrel_positive_docs
    qrel_positive_missing_label_docs = qrel_positive_in_candidates - label_positive_docs
    return {
        'candidate_count': row_k,
        'label_positive_count': len(label_positive_docs),
        'label_nonpositive_count': label_nonpositive_count,
        'qrel_positive_in_candidate_count': len(qrel_positive_in_candidates),
        'qrel_nonpositive_in_candidate_count': len(qrel_nonpositive_in_candidates),
        'judged_candidate_count': len(judged_in_candidates),
        'judged_negative_count': len(qrel_nonpositive_in_candidates),
        'unjudged_candidate_count': len(unjudged_docs),
        'unjudged_nonpositive_count': len(unjudged_nonpositive_docs),
        'label_positive_not_qrel_count': len(label_positive_not_qrel_docs),
        'qrel_positive_missing_label_count': len(qrel_positive_missing_label_docs),
        'has_label_positive': bool(label_positive_docs),
        'has_qrel_positive_in_candidate': bool(qrel_positive_in_candidates),
    }


def add_row_stats(
    prefix: str,
    stats: dict[str, Any],
    counters: dict[str, int],
    lists: dict[str, list[float]],
) -> None:
    count_fields = (
        'candidate_count',
        'label_positive_count',
        'label_nonpositive_count',
        'qrel_positive_in_candidate_count',
        'qrel_nonpositive_in_candidate_count',
        'judged_candidate_count',
        'judged_negative_count',
        'unjudged_candidate_count',
        'unjudged_nonpositive_count',
        'label_positive_not_qrel_count',
        'qrel_positive_missing_label_count',
    )
    for field in count_fields:
        counters[f'{prefix}_{field}'] += int(stats[field])
        lists[f'{prefix}_{field}_per_row'].append(float(stats[field]))
    if stats['has_label_positive']:
        counters[f'{prefix}_rows_with_label_positive'] += 1
    if stats['has_qrel_positive_in_candidate']:
        counters[f'{prefix}_rows_with_qrel_positive_in_candidate'] += 1


def build_denominator_summary(prefix: str, counters: dict[str, int]) -> dict[str, Any]:
    candidates = counters[f'{prefix}_candidate_count']
    label_nonpositive = counters[f'{prefix}_label_nonpositive_count']
    judged_negative = counters[f'{prefix}_judged_negative_count']
    judged = counters[f'{prefix}_judged_candidate_count']
    unjudged = counters[f'{prefix}_unjudged_candidate_count']
    unjudged_nonpositive = counters[f'{prefix}_unjudged_nonpositive_count']
    return {
        'candidate_count': candidates,
        'label_positive_count': counters[f'{prefix}_label_positive_count'],
        'label_nonpositive_count': label_nonpositive,
        'qrel_positive_in_candidate_count': counters[
            f'{prefix}_qrel_positive_in_candidate_count'
        ],
        'judged_candidate_count': judged,
        'judged_negative_count': judged_negative,
        'unjudged_candidate_count': unjudged,
        'unjudged_nonpositive_count': unjudged_nonpositive,
        'unjudged_candidate_ratio': ratio(unjudged, candidates),
        'judged_negative_candidate_ratio': ratio(judged_negative, candidates),
        'judged_negative_among_judged_ratio': ratio(judged_negative, judged),
        'unjudged_among_label_nonpositive_ratio': ratio(
            unjudged_nonpositive,
            label_nonpositive,
        ),
        'label_positive_not_qrel_count': counters[
            f'{prefix}_label_positive_not_qrel_count'
        ],
        'qrel_positive_missing_label_count': counters[
            f'{prefix}_qrel_positive_missing_label_count'
        ],
    }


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

    qrels, qrels_path, qrels_format = load_qrels(args.root)
    log(f'loaded qrels: queries={len(qrels)} source={qrels_path}')
    gate_query_ids = load_query_ids(args.gate_root)

    counters: dict[str, int] = defaultdict(int)
    lists: dict[str, list[float]] = defaultdict(list)
    dataset_all: Counter[str] = Counter()
    dataset_old: Counter[str] = Counter()
    source_all: Counter[str] = Counter()
    source_old: Counter[str] = Counter()
    row_category_all: Counter[str] = Counter()
    row_category_old: Counter[str] = Counter()
    q1_bucket_all: Counter[str] = Counter()
    q1_bucket_old: Counter[str] = Counter()
    source_flags_all: Counter[str] = Counter()
    source_flags_old: Counter[str] = Counter()
    gap_class_old: Counter[str] = Counter()
    old_reference_source_counts: Counter[str] = Counter()
    negative_judgement_type_counts: Counter[str] = Counter()
    pair_negative_type_counts: Counter[str] = Counter()
    old_rows_per_query: Counter[str] = Counter()
    all_query_ids: set[str] = set()
    old_query_ids: set[str] = set()
    old_rank_samples: list[dict[str, Any]] = []
    old_already_top20 = 0
    old_student_absent = 0
    old_positive_absent_from_candidate = 0
    rows_with_pairwise_preferences = 0
    pair_preferences_total = 0

    rows_path = args.root / 'candidate_rows.jsonl'
    log(f'scanning rows: {rows_path}')
    for row_index, row in enumerate(iter_jsonl(rows_path)):
        if args.max_rows > 0 and row_index >= args.max_rows:
            break
        query_id = str(row.get('query_id') or '')
        dataset = dataset_from_query_id(query_id)
        flags = normalized_source_flags(row)
        flag_signature = source_flag_signature(flags)
        oldonly = is_oldonly_row(row)
        row_stats = row_audit_stats(
            row,
            candidate_k=args.candidate_k,
            qrels=qrels,
        )
        all_query_ids.add(query_id)
        dataset_all[dataset] += 1
        source_all[str(row.get('source_family') or 'unknown')] += 1
        row_category_all[str(row.get('row_category') or 'unknown')] += 1
        q1_bucket_all[str(row.get('q1_sampler_bucket') or 'unknown')] += 1
        source_flags_all[flag_signature] += 1
        counters['total_rows'] += 1
        add_row_stats('all', row_stats, counters, lists)

        preferences = row.get('old_teacher_pairwise_preferences') or []
        if preferences:
            rows_with_pairwise_preferences += 1
            pair_preferences_total += len(preferences)
            for preference in preferences:
                if isinstance(preference, dict):
                    pair_negative_type_counts[
                        str(preference.get('negative_judgement_type') or 'unknown')
                    ] += 1

        if not oldonly:
            continue

        counters['oldonly_rows'] += 1
        old_query_ids.add(query_id)
        old_rows_per_query[query_id] += 1
        dataset_old[dataset] += 1
        source_old[str(row.get('source_family') or 'unknown')] += 1
        row_category_old[str(row.get('row_category') or 'unknown')] += 1
        q1_bucket_old[str(row.get('q1_sampler_bucket') or 'unknown')] += 1
        source_flags_old[flag_signature] += 1
        old_reference_source_counts[str(row.get('old_reference_source') or 'missing')] += 1
        negative_judgement_type_counts[
            str(row.get('negative_judgement_type') or 'missing')
        ] += 1
        add_row_stats('old', row_stats, counters, lists)

        for gap_class in row.get('old_only_gap_classes') or []:
            gap_class_old[str(gap_class)] += 1
        teacher_rank = row.get('teacher_rank')
        student_rank = row.get('student_rank')
        if teacher_rank is not None:
            lists['old_teacher_rank'].append(float(teacher_rank))
        if student_rank is not None:
            student_rank_value = float(student_rank)
            lists['old_student_rank'].append(student_rank_value)
            if student_rank_value <= 20:
                old_already_top20 += 1
        else:
            old_student_absent += 1
        if teacher_rank is not None and student_rank is not None:
            lists['old_rank_gap'].append(float(student_rank) - float(teacher_rank))
        if not row_stats['has_label_positive']:
            old_positive_absent_from_candidate += 1

        if len(old_rank_samples) < args.sample_rows_out:
            old_rank_samples.append(
                {
                    'row_index': row_index,
                    'row_id': str(row.get('id') or row_index),
                    'query_id': query_id,
                    'dataset': dataset,
                    'row_category': str(row.get('row_category') or 'unknown'),
                    'source_family': str(row.get('source_family') or 'unknown'),
                    'teacher_rank': teacher_rank,
                    'student_rank': student_rank,
                    'old_only_gap_classes': list(row.get('old_only_gap_classes') or []),
                    'label_positive_count': row_stats['label_positive_count'],
                    'qrel_positive_in_candidate_count': row_stats[
                        'qrel_positive_in_candidate_count'
                    ],
                    'unjudged_among_label_nonpositive_ratio': ratio(
                        row_stats['unjudged_nonpositive_count'],
                        row_stats['label_nonpositive_count'],
                    ),
                },
            )

    gate_overlap_all = all_query_ids & gate_query_ids
    gate_overlap_old = old_query_ids & gate_query_ids
    old_rows_per_query_values = [float(value) for value in old_rows_per_query.values()]
    rows_per_old_dataset = dict(sorted(dataset_old.items()))

    summary: dict[str, Any] = {
        'schema_version': 1,
        'inputs': {
            'root': str(args.root),
            'gate_root': str(args.gate_root),
            'candidate_k': args.candidate_k,
            'max_rows': args.max_rows,
            'qrels_path': qrels_path,
            'qrels_format': qrels_format,
        },
        'row_counts': {
            'total_rows': counters['total_rows'],
            'old_only_rows': counters['oldonly_rows'],
            'base_rows': counters['total_rows'] - counters['oldonly_rows'],
            'old_only_query_count': len(old_query_ids),
            'all_query_count': len(all_query_ids),
            'old_only_rows_per_query': numeric_stats(old_rows_per_query_values),
        },
        'distribution': {
            'dataset_all': dict(sorted(dataset_all.items())),
            'dataset_old_only': rows_per_old_dataset,
            'source_all_top': top_counter(source_all),
            'source_old_only_top': top_counter(source_old),
            'row_category_all_top': top_counter(row_category_all),
            'row_category_old_only_top': top_counter(row_category_old),
            'q1_sampler_bucket_all': dict(sorted(q1_bucket_all.items())),
            'q1_sampler_bucket_old_only': dict(sorted(q1_bucket_old.items())),
            'candidate_source_flags_all': dict(sorted(source_flags_all.items())),
            'candidate_source_flags_old_only': dict(sorted(source_flags_old.items())),
            'old_only_gap_classes': dict(sorted(gap_class_old.items())),
            'old_reference_source': dict(sorted(old_reference_source_counts.items())),
            'negative_judgement_type': dict(
                sorted(negative_judgement_type_counts.items()),
            ),
        },
        'candidate_denominator_risk': {
            'all_rows': build_denominator_summary('all', counters),
            'old_only_rows': build_denominator_summary('old', counters),
            'per_row': {
                'all_label_positive_count': numeric_stats(
                    lists['all_label_positive_count_per_row'],
                ),
                'old_label_positive_count': numeric_stats(
                    lists['old_label_positive_count_per_row'],
                ),
                'all_unjudged_nonpositive_count': numeric_stats(
                    lists['all_unjudged_nonpositive_count_per_row'],
                ),
                'old_unjudged_nonpositive_count': numeric_stats(
                    lists['old_unjudged_nonpositive_count_per_row'],
                ),
            },
            'interpretation_note': (
                'This root uses positive-only qrels. labels==0 is treated as '
                'unjudged/nonpositive denominator pressure unless an explicit '
                'qrel grade <= 0 is present. It is not counted as judged negative.'
            ),
        },
        'old_only_rank_gap': {
            'teacher_rank_pos': numeric_stats(lists['old_teacher_rank']),
            'student_rank_pos': numeric_stats(lists['old_student_rank']),
            'rank_gap_student_minus_teacher': numeric_stats(lists['old_rank_gap']),
            'rows_where_old_positive_absent_from_candidate': (
                old_positive_absent_from_candidate
            ),
            'rows_where_old_positive_already_top20_under_a1': old_already_top20,
            'rows_where_student_rank_missing': old_student_absent,
        },
        'pairwise': {
            'rows_with_pairwise_preferences': rows_with_pairwise_preferences,
            'pair_preferences_total': pair_preferences_total,
            'pair_negative_judgement_type': dict(sorted(pair_negative_type_counts.items())),
        },
        'gate_overlap': {
            'all_rows_query_overlap_count': len(gate_overlap_all),
            'old_only_query_overlap_count': len(gate_overlap_old),
            'old_only_query_overlap_rate': ratio(len(gate_overlap_old), len(old_query_ids)),
        },
        'notes': [
            'The current CE-only overlay root has no old_teacher_pairwise_preferences.',
            'judged_negative_count is expected to be zero when quality_qrels is positive-only.',
            'This audit does not validate using old-only rows as CE data; it measures the risk surface after A2-S1 was negative.',
        ],
        'elapsed_seconds': time.perf_counter() - started,
    }

    write_json(args.output_dir / 'a2_s1_oldonly_root_audit_summary.json', summary)
    with (args.output_dir / 'a2_s1_oldonly_root_old_row_samples.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for sample in old_rank_samples:
            handle.write(json.dumps(sample, sort_keys=True) + '\n')

    old_risk = summary['candidate_denominator_risk']['old_only_rows']
    report_lines = [
        '# A2-S1 Old-Only Root Audit',
        '',
        f'- total_rows: {summary["row_counts"]["total_rows"]}',
        f'- old_only_rows: {summary["row_counts"]["old_only_rows"]}',
        f'- old_only_query_count: {summary["row_counts"]["old_only_query_count"]}',
        f'- gate_overlap_old_only_queries: {summary["gate_overlap"]["old_only_query_overlap_count"]}',
        f'- rows_with_pairwise_preferences: {summary["pairwise"]["rows_with_pairwise_preferences"]}',
        f'- pair_preferences_total: {summary["pairwise"]["pair_preferences_total"]}',
        f'- judged_negative_count_old_only: {old_risk["judged_negative_count"]}',
        f'- unjudged_among_label_nonpositive_old_only: {old_risk["unjudged_among_label_nonpositive_ratio"]:.6f}',
        '',
        '## Old-Only Dataset Distribution',
        '',
        json.dumps(summary['distribution']['dataset_old_only'], indent=2, sort_keys=True),
        '',
        '## Old-Only Gap Classes',
        '',
        json.dumps(summary['distribution']['old_only_gap_classes'], indent=2, sort_keys=True),
        '',
        '## Rank Gap',
        '',
        json.dumps(summary['old_only_rank_gap'], indent=2, sort_keys=True),
        '',
        '## Denominator Risk',
        '',
        json.dumps(summary['candidate_denominator_risk']['old_only_rows'], indent=2, sort_keys=True),
        '',
    ]
    (args.output_dir / 'a2_s1_oldonly_root_audit_report.md').write_text(
        '\n'.join(report_lines),
        encoding='utf-8',
    )
    log(f'wrote audit to {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
