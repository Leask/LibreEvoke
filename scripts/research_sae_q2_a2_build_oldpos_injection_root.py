#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import statistics
from typing import Any, Iterable, Sequence


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_BASE_ROOT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-data-mined-hard-v1'
    / 'embedded_candidate_roots_h160_clean'
    / 'q1_train_pplx_candidate_root_h160_clean'
)
DEFAULT_OLDPOS_ROOT = (
    RUNS_ROOT / 'ii42-q2-stagea-a2-strong-h160-q96oldonly-fns-ce-root-v1'
)
DEFAULT_GATE_ROOT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-data-mined-hard-v1'
    / 'embedded_candidate_roots_h160_clean'
    / 'q1_gate_dev_pplx_candidate_root_h160_clean'
)
DEFAULT_OUTPUT_ROOT = (
    RUNS_ROOT / 'ii42-q2-stagea-a2-oldpos-inject-h160-root-v1'
)


@dataclass(frozen=True)
class OldPositive:
    query_id: str
    doc_id: str
    label: float
    bm25_score: float | None
    dense_score: float | None
    embedding_status: Any
    dataset: str
    teacher_rank: int | None
    student_rank: int | None
    gap_classes: tuple[str, ...]
    source_row_id: str
    source_row_index: int | None
    source_family: str
    row_category: str


@dataclass(frozen=True)
class Injection:
    row_index: int
    query_id: str
    old_positive: OldPositive
    replace_index: int
    replaced_doc_id: str
    replaced_label: float
    replaced_bm25_score: float | None
    replaced_dense_score: float | None
    replaced_embedding_status: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a conservative A2 PositiveInjection root. Old-only rows are '
            'used only as qrel-positive discovery. Their teacher denominator '
            'is not copied. The output keeps the H160 base rows and injects at '
            'most a bounded number of old qrel positives into existing H160 '
            'rows by replacing tail nonpositive candidates.'
        ),
    )
    parser.add_argument('--base-root', type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument('--oldpos-root', type=Path, default=DEFAULT_OLDPOS_ROOT)
    parser.add_argument('--gate-root', type=Path, default=DEFAULT_GATE_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument(
        '--max-target-rows-per-query',
        type=int,
        default=1,
        help='Maximum H160 base rows modified per old-positive query. 0 means unlimited.',
    )
    parser.add_argument(
        '--max-injected-docs-per-row',
        type=int,
        default=1,
        help='Maximum old-positive docs injected into one H160 row.',
    )
    parser.add_argument(
        '--replacement-tail-min-index',
        type=int,
        default=80,
        help='Prefer replacement positions at or after this 0-based index.',
    )
    parser.add_argument(
        '--datasets',
        default='',
        help='Optional comma-separated old-positive dataset allowlist.',
    )
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[q2_a2_build_oldpos_injection_root] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.symlink(source, target)
    except OSError:
        shutil.copyfile(source, target)


def parse_allowlist(raw: str) -> set[str]:
    return {item.strip() for item in str(raw).split(',') if item.strip()}


def dataset_from_query_id(query_id: str) -> str:
    parts = str(query_id).split(':')
    if len(parts) >= 2 and parts[0] == 'beir15':
        return parts[1]
    return 'unknown'


def coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_qrels(root: Path) -> dict[str, dict[str, float]]:
    json_path = root / 'quality_qrels.json'
    jsonl_path = root / 'quality_qrels.jsonl'
    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding='utf-8'))
        output: dict[str, dict[str, float]] = {}
        for query_id, docs in raw.items():
            if not isinstance(docs, dict):
                continue
            output[str(query_id)] = {
                str(doc_id): float(score)
                for doc_id, score in docs.items()
                if coerce_float(score) is not None
            }
        return output
    if jsonl_path.exists():
        output_dd: defaultdict[str, dict[str, float]] = defaultdict(dict)
        for row in iter_jsonl(jsonl_path):
            query_id = row.get('query_id', row.get('qid', row.get('query')))
            doc_id = row.get('doc_id', row.get('document_id', row.get('pid')))
            score = row.get('score', row.get('grade', row.get('label', row.get('relevance'))))
            numeric = coerce_float(score)
            if query_id is None or doc_id is None or numeric is None:
                continue
            output_dd[str(query_id)][str(doc_id)] = numeric
        return {key: dict(value) for key, value in output_dd.items()}
    return {}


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


def is_oldonly_row(row: dict[str, Any]) -> bool:
    if bool(row.get('old_only_positive_flag')):
        return True
    flags = row.get('candidate_source_flags')
    if isinstance(flags, dict) and bool(flags.get('oldonly_q96_teacher_high_a1_low')):
        return True
    return str(row.get('id') or '').startswith('q2-a2-oldonly')


def candidate_values(row: dict[str, Any], field: str, candidate_k: int) -> list[Any]:
    values = list(row.get(field) or [])
    if len(values) < candidate_k:
        values.extend([None] * (candidate_k - len(values)))
    return values[:candidate_k]


def source_old_positive_key(item: OldPositive) -> tuple[Any, ...]:
    teacher_rank = item.teacher_rank if item.teacher_rank is not None else 10**9
    student_rank = item.student_rank if item.student_rank is not None else -1
    rank_gap = (
        student_rank - teacher_rank
        if item.teacher_rank is not None and item.student_rank is not None
        else -1
    )
    top20_bonus = 0 if 'old_only_top20_gap' in item.gap_classes else 1
    return (
        top20_bonus,
        teacher_rank,
        -rank_gap,
        -student_rank,
        item.doc_id,
    )


def normalized_source_flags(row: dict[str, Any]) -> dict[str, bool]:
    flags = row.get('candidate_source_flags')
    if not isinstance(flags, dict):
        return {'h160_clean_original_candidates': True}
    return {str(key): bool(value) for key, value in flags.items()}


def load_old_positives(
    *,
    oldpos_root: Path,
    base_qrels: dict[str, dict[str, float]],
    candidate_k: int,
    dataset_allow: set[str],
) -> tuple[dict[str, list[OldPositive]], dict[str, Any]]:
    by_query: defaultdict[str, dict[str, OldPositive]] = defaultdict(dict)
    counters: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    gap_counts: Counter[str] = Counter()
    teacher_ranks: list[float] = []
    student_ranks: list[float] = []
    rank_gaps: list[float] = []

    for row_index, row in enumerate(iter_jsonl(oldpos_root / 'candidate_rows.jsonl')):
        counters['oldpos_root_rows'] += 1
        if not is_oldonly_row(row):
            continue
        counters['oldonly_rows_seen'] += 1
        query_id = str(row.get('query_id') or '')
        dataset = dataset_from_query_id(query_id)
        if dataset_allow and dataset not in dataset_allow:
            counters['oldonly_rows_filtered_dataset'] += 1
            continue
        qrels_for_query = base_qrels.get(query_id, {})
        doc_ids = [str(value) for value in candidate_values(row, 'candidate_doc_ids', candidate_k)]
        labels = [
            float(value or 0.0)
            for value in candidate_values(row, 'labels', candidate_k)
        ]
        bm25_scores = candidate_values(row, 'bm25_scores', candidate_k)
        dense_scores = candidate_values(row, 'dense_scores', candidate_k)
        embedding_status = candidate_values(row, 'embedding_status', candidate_k)
        teacher_rank = row.get('teacher_rank')
        student_rank = row.get('student_rank')
        teacher_rank_int = int(teacher_rank) if teacher_rank is not None else None
        student_rank_int = int(student_rank) if student_rank is not None else None
        gap_classes = tuple(str(value) for value in row.get('old_only_gap_classes') or [])
        for gap_class in gap_classes:
            gap_counts[gap_class] += 1
        if teacher_rank_int is not None:
            teacher_ranks.append(float(teacher_rank_int))
        if student_rank_int is not None:
            student_ranks.append(float(student_rank_int))
        if teacher_rank_int is not None and student_rank_int is not None:
            rank_gaps.append(float(student_rank_int - teacher_rank_int))

        for index, (doc_id, label) in enumerate(zip(doc_ids, labels)):
            if label <= 0.0:
                continue
            if float(qrels_for_query.get(doc_id, 0.0)) <= 0.0:
                counters['label_positive_not_qrel_positive'] += 1
                continue
            counters['old_qrel_positive_occurrences'] += 1
            dataset_counts[dataset] += 1
            candidate = OldPositive(
                query_id=query_id,
                doc_id=doc_id,
                label=float(qrels_for_query.get(doc_id, label)),
                bm25_score=coerce_float(bm25_scores[index]),
                dense_score=coerce_float(dense_scores[index]),
                embedding_status=embedding_status[index],
                dataset=dataset,
                teacher_rank=teacher_rank_int,
                student_rank=student_rank_int,
                gap_classes=gap_classes,
                source_row_id=str(row.get('id') or row_index),
                source_row_index=(
                    int(row['q2_a2_source_row_index'])
                    if row.get('q2_a2_source_row_index') is not None
                    else None
                ),
                source_family=str(row.get('source_family') or 'unknown'),
                row_category=str(row.get('row_category') or 'unknown'),
            )
            current = by_query[query_id].get(doc_id)
            if current is None or source_old_positive_key(candidate) < source_old_positive_key(current):
                by_query[query_id][doc_id] = candidate

    compact = {
        query_id: sorted(items.values(), key=source_old_positive_key)
        for query_id, items in by_query.items()
    }
    summary = {
        'oldpos_root_rows': counters['oldpos_root_rows'],
        'oldonly_rows_seen': counters['oldonly_rows_seen'],
        'oldonly_rows_filtered_dataset': counters['oldonly_rows_filtered_dataset'],
        'old_qrel_positive_occurrences': counters['old_qrel_positive_occurrences'],
        'unique_oldpos_queries': len(compact),
        'unique_oldpos_pairs': sum(len(items) for items in compact.values()),
        'label_positive_not_qrel_positive': counters['label_positive_not_qrel_positive'],
        'dataset_distribution': dict(sorted(dataset_counts.items())),
        'gap_class_distribution': dict(sorted(gap_counts.items())),
        'teacher_rank_pos': numeric_stats(teacher_ranks),
        'student_rank_pos': numeric_stats(student_ranks),
        'rank_gap': numeric_stats(rank_gaps),
    }
    return compact, summary


def choose_replacement_index(
    *,
    row: dict[str, Any],
    base_qrels: dict[str, dict[str, float]],
    candidate_k: int,
    replacement_tail_min_index: int,
) -> int | None:
    query_id = str(row.get('query_id') or '')
    qrels_for_query = base_qrels.get(query_id, {})
    doc_ids = [str(value) for value in candidate_values(row, 'candidate_doc_ids', candidate_k)]
    labels = [
        float(value or 0.0)
        for value in candidate_values(row, 'labels', candidate_k)
    ]
    start = min(max(0, replacement_tail_min_index), candidate_k - 1)
    preferred = range(candidate_k - 1, start - 1, -1)
    fallback = range(start - 1, -1, -1)
    for indices in (preferred, fallback):
        for index in indices:
            if index >= len(doc_ids) or index >= len(labels):
                continue
            doc_id = doc_ids[index]
            label = labels[index]
            if label > 0.0:
                continue
            if float(qrels_for_query.get(doc_id, 0.0)) > 0.0:
                continue
            return index
    return None


def plan_injections(
    *,
    base_root: Path,
    oldpos_by_query: dict[str, list[OldPositive]],
    base_qrels: dict[str, dict[str, float]],
    candidate_k: int,
    max_target_rows_per_query: int,
    max_injected_docs_per_row: int,
    replacement_tail_min_index: int,
) -> tuple[dict[int, list[Injection]], dict[str, Any]]:
    planned: dict[int, list[Injection]] = {}
    target_rows_per_query: Counter[str] = Counter()
    counters: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    replaced_label_positive = 0
    replaced_qrel_positive = 0
    oldpos_pair_present_any: set[tuple[str, str]] = set()
    oldpos_queries_seen_in_base: set[str] = set()

    for row_index, row in enumerate(iter_jsonl(base_root / 'candidate_rows.jsonl')):
        counters['base_rows_scanned'] += 1
        query_id = str(row.get('query_id') or '')
        candidates = oldpos_by_query.get(query_id)
        if not candidates:
            continue
        oldpos_queries_seen_in_base.add(query_id)
        doc_ids = [str(value) for value in candidate_values(row, 'candidate_doc_ids', candidate_k)]
        doc_set = set(doc_ids)
        for candidate in candidates:
            if candidate.doc_id in doc_set:
                oldpos_pair_present_any.add((query_id, candidate.doc_id))
        if max_target_rows_per_query > 0 and target_rows_per_query[query_id] >= max_target_rows_per_query:
            counters['skipped_max_target_rows_per_query'] += 1
            continue

        row_injections: list[Injection] = []
        used_doc_ids = set(doc_ids)
        used_replace_indices: set[int] = set()
        for candidate in candidates:
            if len(row_injections) >= max_injected_docs_per_row:
                break
            if candidate.doc_id in used_doc_ids:
                counters['oldpos_already_present_in_target_row'] += 1
                continue
            replace_index = choose_replacement_index(
                row=row,
                base_qrels=base_qrels,
                candidate_k=candidate_k,
                replacement_tail_min_index=replacement_tail_min_index,
            )
            if replace_index is None or replace_index in used_replace_indices:
                counters['skipped_no_safe_replacement_slot'] += 1
                continue
            labels = [
                float(value or 0.0)
                for value in candidate_values(row, 'labels', candidate_k)
            ]
            bm25_scores = candidate_values(row, 'bm25_scores', candidate_k)
            dense_scores = candidate_values(row, 'dense_scores', candidate_k)
            embedding_status = candidate_values(row, 'embedding_status', candidate_k)
            replaced_doc_id = doc_ids[replace_index]
            replaced_label = labels[replace_index]
            if replaced_label > 0.0:
                replaced_label_positive += 1
            if float(base_qrels.get(query_id, {}).get(replaced_doc_id, 0.0)) > 0.0:
                replaced_qrel_positive += 1
            row_injections.append(
                Injection(
                    row_index=row_index,
                    query_id=query_id,
                    old_positive=candidate,
                    replace_index=replace_index,
                    replaced_doc_id=replaced_doc_id,
                    replaced_label=replaced_label,
                    replaced_bm25_score=coerce_float(bm25_scores[replace_index]),
                    replaced_dense_score=coerce_float(dense_scores[replace_index]),
                    replaced_embedding_status=embedding_status[replace_index],
                ),
            )
            used_doc_ids.add(candidate.doc_id)
            used_replace_indices.add(replace_index)

        if row_injections:
            planned[row_index] = row_injections
            target_rows_per_query[query_id] += 1
            counters['planned_rows'] += 1
            counters['planned_injections'] += len(row_injections)
            dataset_counts[dataset_from_query_id(query_id)] += len(row_injections)

    all_oldpos_pairs = {
        (query_id, candidate.doc_id)
        for query_id, candidates in oldpos_by_query.items()
        for candidate in candidates
    }
    summary = {
        'base_rows_scanned': counters['base_rows_scanned'],
        'oldpos_queries_seen_in_base': len(oldpos_queries_seen_in_base),
        'oldpos_queries_absent_from_base': len(set(oldpos_by_query) - oldpos_queries_seen_in_base),
        'oldpos_unique_pairs': len(all_oldpos_pairs),
        'oldpos_pairs_present_any_h160_before': len(oldpos_pair_present_any),
        'oldpos_pairs_missing_any_h160_before': len(all_oldpos_pairs - oldpos_pair_present_any),
        'planned_rows': counters['planned_rows'],
        'planned_injections': counters['planned_injections'],
        'planned_query_count': len(target_rows_per_query),
        'planned_injections_dataset_distribution': dict(sorted(dataset_counts.items())),
        'target_rows_per_query': numeric_stats(
            [float(value) for value in target_rows_per_query.values()],
        ),
        'oldpos_already_present_in_target_row_events': counters[
            'oldpos_already_present_in_target_row'
        ],
        'skipped_max_target_rows_per_query_events': counters[
            'skipped_max_target_rows_per_query'
        ],
        'skipped_no_safe_replacement_slot_events': counters[
            'skipped_no_safe_replacement_slot'
        ],
        'replaced_candidate_was_label_positive': replaced_label_positive,
        'replaced_candidate_was_qrel_positive': replaced_qrel_positive,
    }
    return planned, summary


def apply_injections_to_row(
    row: dict[str, Any],
    injections: list[Injection],
    *,
    candidate_k: int,
) -> dict[str, Any]:
    output = dict(row)
    doc_ids = candidate_values(output, 'candidate_doc_ids', candidate_k)
    labels = candidate_values(output, 'labels', candidate_k)
    bm25_scores = candidate_values(output, 'bm25_scores', candidate_k)
    dense_scores = candidate_values(output, 'dense_scores', candidate_k)
    embedding_status = candidate_values(output, 'embedding_status', candidate_k)
    for injection in injections:
        index = injection.replace_index
        old_positive = injection.old_positive
        doc_ids[index] = old_positive.doc_id
        labels[index] = float(old_positive.label)
        bm25_scores[index] = old_positive.bm25_score
        dense_scores[index] = old_positive.dense_score
        embedding_status[index] = old_positive.embedding_status
    output['candidate_doc_ids'] = doc_ids
    output['labels'] = labels
    output['bm25_scores'] = bm25_scores
    output['dense_scores'] = dense_scores
    output['embedding_status'] = embedding_status
    flags = normalized_source_flags(output)
    flags['old_only_positive_injected'] = True
    output['candidate_source_flags'] = flags
    base_row_category = str(output.get('row_category') or 'unknown')
    base_source_family = str(output.get('source_family') or 'unknown')
    output['q2_a2_base_row_category'] = base_row_category
    output['q2_a2_base_source_family'] = base_source_family
    output['row_category'] = f'oldpos_injected:{base_row_category}'
    output['source_family'] = (
        'q2_a2_oldpos_injection:'
        f'{dataset_from_query_id(str(output.get("query_id") or ""))}:'
        f'{base_source_family}'
    )
    output['old_positive_injection_flag'] = True
    output['old_positive_injected_doc_ids'] = [
        injection.old_positive.doc_id for injection in injections
    ]
    output['old_positive_replaced_doc_ids'] = [
        injection.replaced_doc_id for injection in injections
    ]
    output['old_positive_replaced_indices'] = [
        injection.replace_index for injection in injections
    ]
    output['old_positive_source_row_ids'] = [
        injection.old_positive.source_row_id for injection in injections
    ]
    output['old_positive_teacher_ranks'] = [
        injection.old_positive.teacher_rank for injection in injections
    ]
    output['old_positive_student_ranks'] = [
        injection.old_positive.student_rank for injection in injections
    ]
    output['old_positive_gap_classes'] = [
        list(injection.old_positive.gap_classes) for injection in injections
    ]
    output['q2_a2_positive_injection_schema_version'] = 1
    return output


def main() -> int:
    args = parse_args()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.max_injected_docs_per_row <= 0:
        raise ValueError('--max-injected-docs-per-row must be positive')
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f'{args.output_root} exists; pass --overwrite to replace it',
        )
    if args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    dataset_allow = parse_allowlist(args.datasets)
    base_qrels = load_qrels(args.base_root)
    gate_query_ids = load_query_ids(args.gate_root)
    log(f'loaded base qrels queries={len(base_qrels)}')

    oldpos_by_query, oldpos_summary = load_old_positives(
        oldpos_root=args.oldpos_root,
        base_qrels=base_qrels,
        candidate_k=args.candidate_k,
        dataset_allow=dataset_allow,
    )
    log(
        'loaded old positives: '
        f'queries={oldpos_summary["unique_oldpos_queries"]} '
        f'pairs={oldpos_summary["unique_oldpos_pairs"]}',
    )

    planned, plan_summary = plan_injections(
        base_root=args.base_root,
        oldpos_by_query=oldpos_by_query,
        base_qrels=base_qrels,
        candidate_k=args.candidate_k,
        max_target_rows_per_query=args.max_target_rows_per_query,
        max_injected_docs_per_row=args.max_injected_docs_per_row,
        replacement_tail_min_index=args.replacement_tail_min_index,
    )
    log(
        'planned injections: '
        f'rows={plan_summary["planned_rows"]} '
        f'injections={plan_summary["planned_injections"]}',
    )

    written_rows = 0
    injected_rows = 0
    injection_count = 0
    dataset_rows: Counter[str] = Counter()
    dataset_injections: Counter[str] = Counter()
    with (args.output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as handle:
        for row_index, row in enumerate(iter_jsonl(args.base_root / 'candidate_rows.jsonl')):
            injections = planned.get(row_index)
            if injections:
                output = apply_injections_to_row(
                    row,
                    injections,
                    candidate_k=args.candidate_k,
                )
                injected_rows += 1
                injection_count += len(injections)
                dataset = dataset_from_query_id(str(row.get('query_id') or ''))
                dataset_rows[dataset] += 1
                dataset_injections[dataset] += len(injections)
            else:
                output = dict(row)
                output.setdefault(
                    'candidate_source_flags',
                    {'h160_clean_original_candidates': True},
                )
                output.setdefault('old_positive_injection_flag', False)
                output.setdefault('old_positive_injected_doc_ids', [])
            handle.write(json.dumps(output, sort_keys=True) + '\n')
            written_rows += 1

    for name in ('queries.jsonl', 'documents.jsonl', 'quality_qrels.json', 'quality_qrels.jsonl', 'manifest.json'):
        source = args.base_root / name
        if source.exists():
            link_or_copy(source, args.output_root / name)

    old_query_overlap = set(oldpos_by_query) & gate_query_ids
    injected_queries = {
        injection.query_id
        for injections in planned.values()
        for injection in injections
    }
    injected_gate_overlap = injected_queries & gate_query_ids
    teacher_ranks = [
        float(injection.old_positive.teacher_rank)
        for injections in planned.values()
        for injection in injections
        if injection.old_positive.teacher_rank is not None
    ]
    student_ranks = [
        float(injection.old_positive.student_rank)
        for injections in planned.values()
        for injection in injections
        if injection.old_positive.student_rank is not None
    ]
    rank_gaps = [
        float(injection.old_positive.student_rank - injection.old_positive.teacher_rank)
        for injections in planned.values()
        for injection in injections
        if injection.old_positive.teacher_rank is not None
        and injection.old_positive.student_rank is not None
    ]
    summary = {
        'schema_version': 1,
        'inputs': {
            'base_root': str(args.base_root),
            'oldpos_root': str(args.oldpos_root),
            'gate_root': str(args.gate_root),
            'output_root': str(args.output_root),
            'candidate_k': args.candidate_k,
            'datasets': sorted(dataset_allow),
            'max_target_rows_per_query': args.max_target_rows_per_query,
            'max_injected_docs_per_row': args.max_injected_docs_per_row,
            'replacement_tail_min_index': args.replacement_tail_min_index,
        },
        'old_positive_source': oldpos_summary,
        'planning': plan_summary,
        'output': {
            'written_rows': written_rows,
            'injected_rows': injected_rows,
            'injected_query_count': len(injected_queries),
            'injected_positive_count': injection_count,
            'candidate_replacement_count': injection_count,
            'injected_row_dataset_distribution': dict(sorted(dataset_rows.items())),
            'injected_positive_dataset_distribution': dict(
                sorted(dataset_injections.items()),
            ),
            'replaced_candidate_was_qrel_positive': plan_summary[
                'replaced_candidate_was_qrel_positive'
            ],
            'replaced_candidate_was_label_positive': plan_summary[
                'replaced_candidate_was_label_positive'
            ],
            'old_only_positive_teacher_rank': numeric_stats(teacher_ranks),
            'old_only_positive_a1_rank': numeric_stats(student_ranks),
            'old_only_positive_rank_gap': numeric_stats(rank_gaps),
            'old_only_query_gate_overlap': len(old_query_overlap),
            'injected_query_gate_overlap': len(injected_gate_overlap),
        },
        'notes': [
            'This root does not append old-only rows.',
            'It copies no old teacher denominator candidates.',
            'It injects only qrel-positive old-only docs into existing H160 rows.',
            'Replacement uses tail nonpositive candidates and refuses qrel positives.',
        ],
    }
    write_json(args.output_root / 'q2_a2_oldpos_injection_root_summary.json', summary)

    report_lines = [
        '# Q2 A2 Old-Positive Injection Root',
        '',
        f'- base_rows: {written_rows}',
        f'- oldpos_unique_queries: {oldpos_summary["unique_oldpos_queries"]}',
        f'- oldpos_unique_pairs: {oldpos_summary["unique_oldpos_pairs"]}',
        f'- injected_rows: {injected_rows}',
        f'- injected_query_count: {len(injected_queries)}',
        f'- injected_positive_count: {injection_count}',
        f'- replaced_candidate_was_qrel_positive: {summary["output"]["replaced_candidate_was_qrel_positive"]}',
        f'- injected_query_gate_overlap: {summary["output"]["injected_query_gate_overlap"]}',
        '',
        '## Injected Positive Dataset Distribution',
        '',
        json.dumps(summary['output']['injected_positive_dataset_distribution'], indent=2, sort_keys=True),
        '',
        '## Rank Gap',
        '',
        json.dumps(summary['output']['old_only_positive_rank_gap'], indent=2, sort_keys=True),
        '',
        '## Planning',
        '',
        json.dumps(plan_summary, indent=2, sort_keys=True),
        '',
    ]
    (args.output_root / 'q2_a2_oldpos_injection_root_report.md').write_text(
        '\n'.join(report_lines),
        encoding='utf-8',
    )
    log(f'wrote root to {args.output_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
