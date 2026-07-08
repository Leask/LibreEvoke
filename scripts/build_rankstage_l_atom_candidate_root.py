#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from rankstage_l_common import dataset_from_id, read_jsonl, split_for_query, write_json


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a DiffSAE/M130-compatible candidate root from RankStage-L '
            'B800 rows and calibrated teacher score rows.'
        ),
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--score-file', type=Path, action='append', required=True)
    parser.add_argument('--embedding-root', type=Path, action='append', required=True)
    parser.add_argument(
        '--embedding-root-map',
        action='append',
        default=[],
        metavar='DATASET=ROOT',
        help=(
            'Optional dataset-scoped embedding root. Only ids whose BEIR '
            'dataset prefix matches DATASET are scanned from ROOT, avoiding '
            'full scans of unrelated large BEIR roots.'
        ),
    )
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test', 'all'), required=True)
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument(
        '--dataset',
        action='append',
        default=[],
        help=(
            'Optional BEIR dataset filter. Values match exactly or by prefix '
            'before a nested dataset suffix, e.g. cqadupstack matches '
            'cqadupstack:mathematica.'
        ),
    )
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--source-family', default='rankstage_l_atom_local20')
    parser.add_argument('--row-weight', type=float, default=1.0)
    parser.add_argument(
        '--row-weight-mode',
        choices=('constant', 'source'),
        default='source',
    )
    parser.add_argument(
        '--teacher-pseudo-labels',
        choices=('off', 'when_no_positive', 'always'),
        default='off',
        help=(
            'Use teacher top documents as pseudo positives for training rows. '
            'Keep this off for evaluation roots so qrel metrics remain clean.'
        ),
    )
    parser.add_argument(
        '--teacher-pseudo-positive-k',
        type=int,
        default=1,
        help='Number of teacher-top documents to mark positive when pseudo labels are enabled.',
    )
    parser.add_argument(
        '--missing-score-action',
        choices=('skip', 'fail'),
        default='skip',
    )
    parser.add_argument(
        '--missing-embedding-action',
        choices=('skip', 'fail'),
        default='fail',
    )
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--summary-name', default='m130_candidate_rows_summary.json')
    return parser.parse_args()


def load_score_rows(paths: Sequence[Path]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    duplicate_samples: list[dict[str, str]] = []
    malformed_samples: list[dict[str, str]] = []
    for path in paths:
        for row in read_jsonl(path):
            surface = str(row.get('surface') or '')
            query_id = str(row.get('query_id') or '')
            if not surface or not query_id:
                counts['malformed_rows'] += 1
                if len(malformed_samples) < 20:
                    malformed_samples.append({'path': str(path), 'query_id': query_id, 'surface': surface})
                continue
            key = (surface, query_id)
            if key in rows:
                counts['duplicate_rows'] += 1
                if len(duplicate_samples) < 20:
                    duplicate_samples.append({'surface': surface, 'query_id': query_id})
                continue
            rows[key] = row
            counts['rows'] += 1
            counts[f'rows:{surface}'] += 1
    return rows, {
        'paths': [str(path) for path in paths],
        'counts': dict(sorted(counts.items())),
        'duplicate_samples': duplicate_samples,
        'malformed_samples': malformed_samples,
    }


def numeric_list(row: dict[str, Any], key: str) -> list[float]:
    return [float(value) for value in row.get(key) or []]


def string_list(row: dict[str, Any], key: str) -> list[str]:
    return [str(value) for value in row.get(key) or []]


def build_teacher_score_map(score_row: dict[str, Any]) -> dict[str, float]:
    doc_ids = string_list(score_row, 'candidate_doc_ids')
    scores = numeric_list(score_row, 'scores')
    return {
        doc_id: scores[index]
        for index, doc_id in enumerate(doc_ids[: len(scores)])
    }


def has_positive(labels: Sequence[float]) -> bool:
    return any(float(label) > 0.0 for label in labels)


def teacher_pseudo_positive_indices(
    *,
    candidates: Sequence[str],
    teacher_by_doc: dict[str, float],
    positive_k: int,
) -> list[int]:
    top_k = min(max(1, int(positive_k)), len(candidates))

    def sort_key(item: tuple[int, str]) -> tuple[float, int]:
        index, doc_id = item
        score = float(teacher_by_doc.get(doc_id, float('-inf')))
        if not math.isfinite(score):
            score = float('-inf')
        return score, -index

    ranked = sorted(enumerate(candidates), key=sort_key, reverse=True)
    return sorted(index for index, _ in ranked[:top_k])


def include_row(row: dict[str, Any], split: str) -> bool:
    if split == 'all':
        return True
    return split_for_query(str(row.get('query_id') or '')) == split


def dataset_allowed(dataset: str, selected: set[str]) -> bool:
    if not selected:
        return True
    return any(dataset == value or dataset.startswith(value + ':') for value in selected)


def dataset_from_record_id(record_id: str) -> str:
    parts = str(record_id).split(':', 2)
    if len(parts) >= 2 and parts[0] == 'beir15':
        return parts[1]
    return ''


def parse_embedding_root_maps(values: Sequence[str]) -> list[tuple[str, Path]]:
    mappings: list[tuple[str, Path]] = []
    for value in values:
        if '=' not in value:
            raise ValueError(f'--embedding-root-map must be DATASET=ROOT, got {value!r}')
        dataset, root = value.split('=', 1)
        dataset = dataset.strip()
        root = root.strip()
        if not dataset or not root:
            raise ValueError(f'--embedding-root-map must be DATASET=ROOT, got {value!r}')
        mappings.append((dataset, Path(root)))
    return mappings


def extract_json_string_field(line: str, field: str) -> str:
    marker = f'"{field}"'
    key_start = line.find(marker)
    if key_start < 0:
        return ''
    colon = line.find(':', key_start + len(marker))
    if colon < 0:
        return ''
    value_start = line.find('"', colon + 1)
    if value_start < 0:
        return ''
    value_end = value_start + 1
    while value_end < len(line):
        if line[value_end] == '"' and line[value_end - 1] != '\\':
            return line[value_start + 1:value_end]
        value_end += 1
    return ''


def build_candidate_rows(
    *,
    manifest: dict[str, Any],
    score_rows: dict[tuple[str, str], dict[str, Any]],
    selected_surfaces: set[str],
    selected_datasets: set[str],
    split: str,
    candidate_k: int,
    source_family: str,
    row_weight_mode: str,
    row_weight: float,
    teacher_pseudo_labels: str,
    teacher_pseudo_positive_k: int,
    missing_score_action: str,
    max_rows: int,
) -> tuple[list[dict[str, Any]], set[str], set[str], dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    query_ids: set[str] = set()
    doc_ids: set[str] = set()
    counts: Counter[str] = Counter()
    missing_score_samples: list[dict[str, str]] = []
    score_mismatch_samples: list[dict[str, str]] = []

    for surface, surface_info in sorted((manifest.get('surfaces') or {}).items()):
        if selected_surfaces and surface not in selected_surfaces:
            continue
        rows_path = Path(surface_info['candidate_rows'])
        for source_row in read_jsonl(rows_path):
            if max_rows > 0 and len(output_rows) >= max_rows:
                break
            if not include_row(source_row, split):
                continue
            query_id = str(source_row.get('query_id') or '')
            dataset = dataset_from_id(query_id)
            if not dataset_allowed(dataset, selected_datasets):
                counts['dataset_filtered_rows'] += 1
                counts[f'dataset_filtered_rows:{dataset}'] += 1
                continue
            key = (surface, query_id)
            score_row = score_rows.get(key)
            if score_row is None:
                counts['missing_score_rows'] += 1
                counts[f'missing_score_rows:{surface}'] += 1
                if len(missing_score_samples) < 20:
                    missing_score_samples.append({'surface': surface, 'query_id': query_id})
                if missing_score_action == 'fail':
                    raise RuntimeError(f'missing score row for {surface} {query_id}')
                continue

            candidates = string_list(source_row, 'candidate_doc_ids')[:candidate_k]
            labels = numeric_list(source_row, 'labels')[:candidate_k]
            qrel_labels = labels[:]
            qrel_grades = (
                numeric_list(source_row, 'qrel_grades')[:candidate_k]
                if 'qrel_grades' in source_row
                else None
            )
            source_graded_labels = (
                numeric_list(source_row, 'graded_labels')[:candidate_k]
                if 'graded_labels' in source_row
                else None
            )
            bm25_scores = numeric_list(source_row, 'bm25_scores')[:candidate_k]
            if len(candidates) < candidate_k or len(labels) < candidate_k or len(bm25_scores) < candidate_k:
                counts['short_source_rows'] += 1
                counts[f'short_source_rows:{surface}'] += 1
                continue

            teacher_by_doc = build_teacher_score_map(score_row)
            missing_doc_scores = [doc_id for doc_id in candidates if doc_id not in teacher_by_doc]
            if missing_doc_scores:
                counts['score_doc_mismatch_rows'] += 1
                counts[f'score_doc_mismatch_rows:{surface}'] += 1
                if len(score_mismatch_samples) < 20:
                    score_mismatch_samples.append({
                        'surface': surface,
                        'query_id': query_id,
                        'missing_doc_id': missing_doc_scores[0],
                    })
                if missing_score_action == 'fail':
                    raise RuntimeError(f'score/doc mismatch for {surface} {query_id}')
                continue

            qrel_has_positive = has_positive(qrel_labels)
            pseudo_indices: list[int] = []
            label_source = 'qrel'
            graded_labels = source_graded_labels or qrel_grades
            should_pseudo_label = (
                teacher_pseudo_labels != 'off'
                and (teacher_pseudo_labels == 'always' or not qrel_has_positive)
            )
            if should_pseudo_label:
                pseudo_indices = teacher_pseudo_positive_indices(
                    candidates=candidates,
                    teacher_by_doc=teacher_by_doc,
                    positive_k=teacher_pseudo_positive_k,
                )
                pseudo_set = set(pseudo_indices)
                labels = [
                    1.0 if index in pseudo_set else 0.0
                    for index in range(candidate_k)
                ]
                graded_labels = labels[:]
                label_source = 'qwen_teacher_pseudo'

            row: dict[str, Any] = {
                'bm25_scores': bm25_scores,
                'candidate_doc_ids': candidates,
                'dense_scores': [teacher_by_doc[doc_id] for doc_id in candidates],
                'id': f'rankstage-l-atom:{split}:{surface}:{query_id}',
                'label_source': label_source,
                'labels': labels,
                'query_id': query_id,
                'dataset': dataset,
                'row_category': str(source_row.get('row_category') or 'rankstage_l'),
                'row_weight': (
                    max(0.0, float(source_row.get('row_weight') or 1.0))
                    if row_weight_mode == 'source'
                    else float(row_weight)
                ),
                'source_family': source_family,
                'split': split_for_query(query_id),
                'surface': surface,
            }
            if qrel_grades is not None:
                row['qrel_grades'] = qrel_grades
            if graded_labels is not None:
                row['graded_labels'] = graded_labels
            if pseudo_indices:
                row['qrel_labels'] = qrel_labels
                if source_graded_labels is not None:
                    row['qrel_graded_labels'] = source_graded_labels
                row['teacher_pseudo_positive_indices'] = pseudo_indices
                row['teacher_pseudo_positive_doc_ids'] = [
                    candidates[index] for index in pseudo_indices
                ]
                row['teacher_pseudo_positive_k'] = int(teacher_pseudo_positive_k)

            output_rows.append(row)
            query_ids.add(query_id)
            doc_ids.update(candidates)
            counts['rows'] += 1
            counts[f'rows:{surface}'] += 1
            counts[f'rows:{row["split"]}'] += 1
            counts[f'rows_dataset:{dataset}'] += 1
            counts[f'label_source_rows:{label_source}'] += 1
            counts[f'label_source_rows:{label_source}:{surface}'] += 1
            counts['qrel_positive_rows'] += int(qrel_has_positive)
            counts[f'qrel_positive_rows:{surface}'] += int(qrel_has_positive)
            counts['positive_rows_after_labeling'] += int(has_positive(labels))
            counts[f'positive_rows:{surface}'] += int(has_positive(labels))
            counts['teacher_pseudo_rows'] += int(bool(pseudo_indices))
            counts[f'teacher_pseudo_rows:{surface}'] += int(bool(pseudo_indices))
        if max_rows > 0 and len(output_rows) >= max_rows:
            break

    summary = {
        'counts': dict(sorted(counts.items())),
        'missing_score_samples': missing_score_samples,
        'score_mismatch_samples': score_mismatch_samples,
        'needed_queries': len(query_ids),
        'needed_documents': len(doc_ids),
    }
    return output_rows, query_ids, doc_ids, summary


def stream_matching_jsonl(
    *,
    roots: Sequence[Path],
    root_maps: Sequence[tuple[str, Path]],
    filename: str,
    wanted_ids: set[str],
    output_path: Path,
) -> tuple[dict[str, Any], set[str]]:
    found_ids: set[str] = set()
    duplicate_ids = 0
    rows_written = 0
    by_root: dict[str, dict[str, int]] = {}

    sources: list[tuple[str, Path, set[str]]] = []
    for dataset, root in root_maps:
        scoped_wanted = {
            row_id for row_id in wanted_ids
            if dataset_from_record_id(row_id) == dataset
        }
        if scoped_wanted:
            sources.append((f'{dataset}={root}', root, scoped_wanted))
    sources.extend((str(root), root, set(wanted_ids)) for root in roots)

    with output_path.open('w', encoding='utf-8') as handle:
        for source_label, root, source_wanted in sources:
            path = root / filename
            root_wanted = source_wanted - found_ids
            root_counts = {
                'scanned': 0,
                'wanted': len(root_wanted),
                'written': 0,
            }
            if not root_wanted:
                by_root[source_label] = root_counts
                continue
            if not path.is_file():
                by_root[source_label] = root_counts
                continue
            with path.open(encoding='utf-8') as input_handle:
                for line in input_handle:
                    line = line.strip()
                    if not line:
                        continue
                    root_counts['scanned'] += 1
                    row_id = extract_json_string_field(line, 'id')
                    if not row_id:
                        row = json.loads(line)
                        row_id = str(row.get('id') or '')
                    if row_id not in root_wanted:
                        continue
                    if row_id in found_ids:
                        duplicate_ids += 1
                        continue
                    handle.write(line + '\n')
                    found_ids.add(row_id)
                    rows_written += 1
                    root_counts['written'] += 1
                    if len(found_ids) >= len(wanted_ids):
                        break
            by_root[source_label] = root_counts
            if len(found_ids) >= len(wanted_ids):
                break
    missing_ids = sorted(wanted_ids - found_ids)
    return {
        'filename': filename,
        'wanted': len(wanted_ids),
        'written': rows_written,
        'missing': len(missing_ids),
        'missing_samples': missing_ids[:50],
        'duplicate_ids_skipped': duplicate_ids,
        'by_root': by_root,
    }, found_ids


def filter_rows_with_embeddings(
    rows: Sequence[dict[str, Any]],
    *,
    found_query_ids: set[str],
    found_doc_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    for row in rows:
        query_id = str(row.get('query_id') or '')
        missing_docs = [
            str(doc_id)
            for doc_id in row.get('candidate_doc_ids') or []
            if str(doc_id) not in found_doc_ids
        ]
        if query_id not in found_query_ids or missing_docs:
            counts['filtered_rows'] += 1
            if query_id not in found_query_ids:
                counts['missing_query_embedding_rows'] += 1
            if missing_docs:
                counts['missing_doc_embedding_rows'] += 1
            if len(samples) < 20:
                samples.append({
                    'query_id': query_id,
                    'missing_docs': missing_docs[:10],
                })
            continue
        filtered.append(dict(row))
    counts['kept_rows'] = len(filtered)
    return filtered, {
        'counts': dict(sorted(counts.items())),
        'samples': samples,
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
            count += 1
    return count


def main() -> int:
    args = parse_args()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.teacher_pseudo_positive_k <= 0:
        raise ValueError('--teacher-pseudo-positive-k must be positive')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or [])
    embedding_root_maps = parse_embedding_root_maps(args.embedding_root_map)
    score_rows, score_summary = load_score_rows(args.score_file)

    rows, query_ids, doc_ids, build_summary = build_candidate_rows(
        manifest=manifest,
        score_rows=score_rows,
        selected_surfaces=selected_surfaces,
        selected_datasets=set(str(value) for value in args.dataset),
        split=str(args.split),
        candidate_k=int(args.candidate_k),
        source_family=str(args.source_family),
        row_weight_mode=str(args.row_weight_mode),
        row_weight=float(args.row_weight),
        teacher_pseudo_labels=str(args.teacher_pseudo_labels),
        teacher_pseudo_positive_k=int(args.teacher_pseudo_positive_k),
        missing_score_action=str(args.missing_score_action),
        max_rows=int(args.max_rows),
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    query_extract, found_query_ids = stream_matching_jsonl(
        roots=args.embedding_root,
        root_maps=embedding_root_maps,
        filename='queries.jsonl',
        wanted_ids=query_ids,
        output_path=args.output_root / 'queries.jsonl',
    )
    doc_extract, found_doc_ids = stream_matching_jsonl(
        roots=args.embedding_root,
        root_maps=embedding_root_maps,
        filename='documents.jsonl',
        wanted_ids=doc_ids,
        output_path=args.output_root / 'documents.jsonl',
    )
    if (
        (query_extract['missing'] or doc_extract['missing'])
        and args.missing_embedding_action == 'fail'
    ):
        write_json(args.output_root / args.summary_name, {
            'candidate_rows_before_embedding_filter': len(rows),
            'document_embedding_extract': doc_extract,
            'embedding_root_maps': [
                {'dataset': dataset, 'root': str(root)}
                for dataset, root in embedding_root_maps
            ],
            'query_embedding_extract': query_extract,
        })
        raise RuntimeError(
            'missing embeddings: '
            f"queries={query_extract['missing']} docs={doc_extract['missing']}"
        )
    embedding_filter: dict[str, Any] = {'enabled': False}
    if query_extract['missing'] or doc_extract['missing']:
        rows, embedding_filter = filter_rows_with_embeddings(
            rows,
            found_query_ids=found_query_ids,
            found_doc_ids=found_doc_ids,
        )
        embedding_filter['enabled'] = True

    row_count = write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)

    summary = {
        'schema_version': 1,
        'kind': 'rankstage_l_atom_candidate_root',
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'manifest': str(args.manifest),
        'manifest_id': manifest.get('manifest_id'),
        'score_inputs': score_summary,
        'embedding_roots': [str(root) for root in args.embedding_root],
        'embedding_root_maps': [
            {'dataset': dataset, 'root': str(root)}
            for dataset, root in embedding_root_maps
        ],
        'output_root': str(args.output_root),
        'candidate_rows': row_count,
        'candidate_k': int(args.candidate_k),
        'split': str(args.split),
        'selected_surfaces': sorted(selected_surfaces or (manifest.get('surfaces') or {}).keys()),
        'selected_datasets': sorted(str(value) for value in args.dataset),
        'source_family': str(args.source_family),
        'row_weight_mode': str(args.row_weight_mode),
        'row_weight': float(args.row_weight),
        'teacher_pseudo_labels': str(args.teacher_pseudo_labels),
        'teacher_pseudo_positive_k': int(args.teacher_pseudo_positive_k),
        'missing_score_action': str(args.missing_score_action),
        'missing_embedding_action': str(args.missing_embedding_action),
        'build': build_summary,
        'query_embedding_extract': query_extract,
        'document_embedding_extract': doc_extract,
        'embedding_filter': embedding_filter,
    }
    write_json(args.output_root / args.summary_name, summary)
    write_json(args.output_root / 'manifest.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
