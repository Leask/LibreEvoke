#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import statistics
from typing import Any, Iterable, Sequence


DEFAULT_RUN_ROOT = Path(
    '/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1',
)
DEFAULT_LABELS = (
    'm150_a1_c6_dense_miss',
    'b2_recall020_broad_step12000',
)
DEFAULT_SOURCES = (
    'bm25',
    'dense',
    'bm25_dense_score_fusion',
    'sae',
    'bm25_sae_score_fusion',
)
DEFAULT_TEACHER_SOURCE = 'bm25_dense_score_fusion'


TASK_SHAPES = {
    'ArguAna': 'long_argument',
    'CQADupstackGamingRetrieval': 'short_qa_dense_neighbor',
    'CQADupstackUnixRetrieval': 'short_qa_dense_neighbor',
    'ClimateFEVERHardNegatives': 'claim_fact_verification',
    'FEVERHardNegatives': 'claim_fact_verification',
    'FiQA2018': 'finance_semantic_qa',
    'HotpotQAHardNegatives': 'short_qa_dense_neighbor',
    'SCIDOCS': 'citation_related_paper',
    'TRECCOVID': 'short_topic_high_recall',
    'Touche2020Retrieval.v3': 'short_topic_high_recall',
}

SHAPE_WEIGHTS = {
    'short_topic_high_recall': 1.50,
    'short_qa_dense_neighbor': 1.30,
    'claim_fact_verification': 1.25,
    'citation_related_paper': 1.20,
    'finance_semantic_qa': 1.00,
    'long_argument': 1.00,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build MTEB weak-shape candidate roots from existing local '
            'm110 full-corpus rankings. The output is intended for audit and '
            'short training ablations; this script does not train models.'
        ),
    )
    parser.add_argument('--run-root', type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--labels', nargs='+', default=list(DEFAULT_LABELS))
    parser.add_argument('--tasks', nargs='+', default=[])
    parser.add_argument('--sources', nargs='+', default=list(DEFAULT_SOURCES))
    parser.add_argument('--teacher-score-source', default=DEFAULT_TEACHER_SOURCE)
    parser.add_argument('--source-top-k', type=int, default=200)
    parser.add_argument('--max-candidates', type=int, default=192)
    parser.add_argument('--max-qrel-positives-per-query', type=int, default=64)
    parser.add_argument('--max-pairwise-preferences', type=int, default=16)
    parser.add_argument('--max-queries-per-task', type=int, default=0)
    parser.add_argument('--write-embeddings', action='store_true')
    parser.add_argument(
        '--shared-embeddings',
        action='store_true',
        help=(
            'Write one shared embedding JSONL pair under '
            'OUTPUT_ROOT/_shared_embeddings and symlink each label root to it. '
            'This implies --write-embeddings.'
        ),
    )
    parser.add_argument(
        '--rich-only',
        action='store_true',
        help='Write rich_candidate_rows.jsonl only; skip m109/m130 rows.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[mteb_weakshape] {message}', flush=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def text_tokens(value: str) -> list[str]:
    return re.findall(r'[A-Za-z0-9]+', value.lower())


def text_of(row: dict[str, Any]) -> str:
    parts = []
    for key in ('title', 'text', 'query', 'contents', 'body'):
        value = row.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    return ' '.join(parts)


def minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1.0e-12:
        return [1.0 if hi > 0.0 else 0.0 for _value in values]
    return [(value - lo) / (hi - lo) for value in values]


def score_rank_map(
    ranking: Sequence[Sequence[Any]],
) -> tuple[dict[str, float], dict[str, int]]:
    scores: dict[str, float] = {}
    ranks: dict[str, int] = {}
    for rank, pair in enumerate(ranking, start=1):
        if not isinstance(pair, Sequence) or len(pair) < 2:
            continue
        doc_id = str(pair[0])
        if doc_id in ranks:
            continue
        try:
            score = float(pair[1])
        except (TypeError, ValueError):
            score = 0.0
        scores[doc_id] = score
        ranks[doc_id] = rank
    return scores, ranks


def load_rankings(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        query_id = str(row['query_id'])
        rows[query_id] = row
    return rows


def task_root(run_root: Path, task: str) -> Path:
    return run_root / '_shared' / 'tasks' / task


def label_task_eval_root(run_root: Path, label: str, task: str) -> Path:
    return run_root / label / 'tasks' / task / 'eval'


def available_tasks(run_root: Path) -> list[str]:
    root = run_root / '_shared' / 'tasks'
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and (path / 'quality_qrels.json').is_file()
    )


def infer_shape(
    *,
    task: str,
    query_token_count: int,
    qrel_count: int,
) -> str:
    mapped = TASK_SHAPES.get(task)
    if mapped:
        return mapped
    if qrel_count >= 32 and query_token_count <= 16:
        return 'short_topic_high_recall'
    if query_token_count <= 16 and qrel_count <= 4:
        return 'short_qa_dense_neighbor'
    return 'general_retrieval'


def source_presence(
    doc_id: str,
    ranks_by_source: dict[str, dict[str, int]],
) -> set[str]:
    return {
        source for source, ranks in ranks_by_source.items()
        if doc_id in ranks
    }


def candidate_bucket(
    *,
    doc_id: str,
    label: float,
    ranks_by_source: dict[str, dict[str, int]],
) -> str:
    present = source_presence(doc_id, ranks_by_source)
    has_bm25 = 'bm25' in present
    has_dense = 'dense' in present
    has_sae = 'sae' in present or 'bm25_sae_score_fusion' in present
    if label > 0.0:
        if has_bm25 and has_dense:
            return 'bm25_dense_overlap_positive'
        if has_bm25:
            return 'bm25_hit_positive'
        if has_dense:
            return 'dense_only_positive'
        if has_sae:
            return 'sae_only_positive'
        return 'qrel_only_positive'
    if has_bm25 and not has_dense:
        return 'lexical_false_positive'
    if has_dense and not has_bm25:
        return 'semantic_false_positive'
    if has_sae and not has_dense and not has_bm25:
        return 'current_sae_false_positive'
    if has_bm25 and has_dense:
        return 'overlap_negative'
    return 'unlabeled_candidate'


def best_rank(
    doc_id: str,
    ranks_by_source: dict[str, dict[str, int]],
    preferred_sources: Sequence[str],
) -> int:
    values = [
        ranks_by_source[source][doc_id]
        for source in preferred_sources
        if source in ranks_by_source and doc_id in ranks_by_source[source]
    ]
    if values:
        return min(values)
    return 10**9


def selected_qrel_positives(
    qrels: dict[str, float],
    *,
    ranks_by_source: dict[str, dict[str, int]],
    limit: int,
) -> list[str]:
    positives = [
        (doc_id, float(grade))
        for doc_id, grade in qrels.items()
        if float(grade) > 0.0
    ]
    positives.sort(
        key=lambda item: (
            -item[1],
            best_rank(
                item[0],
                ranks_by_source,
                (
                    'bm25_dense_score_fusion',
                    'dense',
                    'bm25_sae_score_fusion',
                    'sae',
                    'bm25',
                ),
            ),
            item[0],
        ),
    )
    if limit > 0:
        positives = positives[:limit]
    return [doc_id for doc_id, _grade in positives]


def collect_candidate_ids(
    *,
    ranking_row: dict[str, Any],
    qrels: dict[str, float],
    sources: Sequence[str],
    source_top_k: int,
    max_qrel_positives: int,
) -> tuple[list[str], dict[str, dict[str, float]], dict[str, dict[str, int]]]:
    scores_by_source: dict[str, dict[str, float]] = {}
    ranks_by_source: dict[str, dict[str, int]] = {}
    ordered: list[str] = []
    seen: set[str] = set()
    for source in sources:
        scores, ranks = score_rank_map(ranking_row.get(source) or [])
        scores_by_source[source] = scores
        ranks_by_source[source] = ranks
    for doc_id in selected_qrel_positives(
        qrels,
        ranks_by_source=ranks_by_source,
        limit=max_qrel_positives,
    ):
        if doc_id not in seen:
            ordered.append(doc_id)
            seen.add(doc_id)
    for source in sources:
        for pair in (ranking_row.get(source) or [])[:source_top_k]:
            if not isinstance(pair, Sequence) or not pair:
                continue
            doc_id = str(pair[0])
            if doc_id in seen:
                continue
            ordered.append(doc_id)
            seen.add(doc_id)
    return ordered, scores_by_source, ranks_by_source


def build_pairwise_preferences(
    *,
    labels: Sequence[float],
    rich_candidates: Sequence[dict[str, Any]],
    max_pairs: int,
) -> list[dict[str, Any]]:
    if max_pairs <= 0:
        return []
    positives = [
        index for index, label in enumerate(labels)
        if float(label) > 0.0
    ]
    negatives = [
        index for index, label in enumerate(labels)
        if float(label) <= 0.0
    ]
    if not positives or not negatives:
        return []
    negatives.sort(
        key=lambda index: (
            min(
                (
                    source_row.get('rank', 10**9)
                    for source_row in rich_candidates[index]['sources'].values()
                ),
                default=10**9,
            ),
            index,
        ),
    )
    pairs: list[dict[str, Any]] = []
    cursor = 0
    while len(pairs) < max_pairs and cursor < len(negatives) * max(1, len(positives)):
        positive_index = positives[cursor % len(positives)]
        negative_index = negatives[(cursor // len(positives)) % len(negatives)]
        pairs.append(
            {
                'positive_index': positive_index,
                'negative_index': negative_index,
                'reason': rich_candidates[negative_index]['candidate_bucket'],
            },
        )
        cursor += 1
    return pairs


def build_row(
    *,
    label: str,
    task: str,
    split: str,
    query_id: str,
    query_text: str,
    qrels: dict[str, float],
    ranking_row: dict[str, Any],
    sources: Sequence[str],
    teacher_source: str,
    source_top_k: int,
    max_candidates: int,
    max_qrel_positives: int,
    max_pairwise_preferences: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    query_tokens = text_tokens(query_text)
    shape = infer_shape(
        task=task,
        query_token_count=len(query_tokens),
        qrel_count=sum(1 for value in qrels.values() if float(value) > 0.0),
    )
    candidate_ids, scores_by_source, ranks_by_source = collect_candidate_ids(
        ranking_row=ranking_row,
        qrels=qrels,
        sources=sources,
        source_top_k=source_top_k,
        max_qrel_positives=max_qrel_positives,
    )
    candidate_ids = candidate_ids[:max_candidates]
    labels = [1.0 if float(qrels.get(doc_id, 0.0)) > 0.0 else 0.0 for doc_id in candidate_ids]
    qrel_grades = [float(qrels.get(doc_id, 0.0)) for doc_id in candidate_ids]
    teacher_raw = [
        float(scores_by_source.get(teacher_source, {}).get(doc_id, 0.0))
        for doc_id in candidate_ids
    ]
    bm25_raw = [
        float(scores_by_source.get('bm25', {}).get(doc_id, 0.0))
        for doc_id in candidate_ids
    ]
    teacher_scores = minmax(teacher_raw)
    bm25_scores = minmax(bm25_raw)

    rich_candidates = []
    for doc_id, label_value, grade in zip(candidate_ids, labels, qrel_grades, strict=True):
        source_payload = {}
        for source in sources:
            rank = ranks_by_source.get(source, {}).get(doc_id)
            if rank is None:
                continue
            source_payload[source] = {
                'rank': int(rank),
                'score': float(scores_by_source[source].get(doc_id, 0.0)),
            }
        rich_candidates.append(
            {
                'candidate_bucket': candidate_bucket(
                    doc_id=doc_id,
                    label=label_value,
                    ranks_by_source=ranks_by_source,
                ),
                'doc_id': doc_id,
                'label': label_value,
                'qrel_grade': grade,
                'sources': source_payload,
            },
        )

    row_id = f'mteb-weakshape:{label}:{task}:{query_id}'
    compatible = {
        'bm25_scores': bm25_scores,
        'candidate_doc_ids': candidate_ids,
        'dense_scores': teacher_scores,
        'graded_labels': qrel_grades,
        'id': row_id,
        'labels': labels,
        'qrel_grades': qrel_grades,
        'query_id': query_id,
        'row_category': shape,
        'row_weight': float(SHAPE_WEIGHTS.get(shape, 1.0)),
        'source_family': f'mteb_weakshape:{label}:{task}:{shape}',
        'split': split,
    }
    preferences = build_pairwise_preferences(
        labels=labels,
        rich_candidates=rich_candidates,
        max_pairs=max_pairwise_preferences,
    )
    if preferences:
        compatible['old_teacher_pairwise_preferences'] = preferences
    rich = {
        'candidate_count': len(candidate_ids),
        'candidates': rich_candidates,
        'id': row_id,
        'label': label,
        'positive_count': int(sum(1 for value in labels if value > 0.0)),
        'query_id': query_id,
        'query_shape': shape,
        'query_text': query_text,
        'query_token_count': len(query_tokens),
        'qrel_positive_count': int(
            sum(1 for value in qrels.values() if float(value) > 0.0),
        ),
        'split': split,
        'task': task,
        'teacher_score_source': teacher_source,
    }
    return compatible, rich


def write_filtered_jsonl(
    *,
    source_path: Path,
    output_path: Path,
    wanted_ids: set[str],
) -> int:
    if not wanted_ids:
        return write_jsonl(output_path, [])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with source_path.open(encoding='utf-8') as source, output_path.open(
        'w',
        encoding='utf-8',
    ) as output:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row.get('id') or row.get('_id'))
            if row_id in wanted_ids:
                output.write(json.dumps(row, sort_keys=True) + '\n')
                count += 1
    missing = len(wanted_ids) - count
    if missing:
        log(f'warning: {output_path} missing {missing} wanted ids')
    return count


def symlink_or_replace(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    relative = os.path.relpath(source, start=target.parent)
    target.symlink_to(relative)


def write_embeddings_for_tasks(
    *,
    run_root: Path,
    output_root: Path,
    query_ids_by_task: dict[str, set[str]],
    doc_ids_by_task: dict[str, set[str]],
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    query_count = 0
    doc_count = 0
    missing_queries: dict[str, int] = {}
    missing_docs: dict[str, int] = {}
    queries_path = output_root / 'queries.jsonl'
    docs_path = output_root / 'documents.jsonl'
    with queries_path.open('w', encoding='utf-8') as query_out:
        for task, ids in sorted(query_ids_by_task.items()):
            seen: set[str] = set()
            source_path = task_root(run_root, task) / 'queries.jsonl'
            for row in read_jsonl(source_path):
                row_id = str(row.get('id'))
                if row_id in ids and row_id not in seen:
                    query_out.write(json.dumps(row, sort_keys=True) + '\n')
                    query_count += 1
                    seen.add(row_id)
            missing = len(ids - seen)
            if missing:
                missing_queries[task] = missing
    with docs_path.open('w', encoding='utf-8') as doc_out:
        for task, ids in sorted(doc_ids_by_task.items()):
            seen = set()
            source_path = task_root(run_root, task) / 'documents.jsonl'
            for row in read_jsonl(source_path):
                row_id = str(row.get('id'))
                if row_id in ids and row_id not in seen:
                    doc_out.write(json.dumps(row, sort_keys=True) + '\n')
                    doc_count += 1
                    seen.add(row_id)
            missing = len(ids - seen)
            if missing:
                missing_docs[task] = missing
    return {
        'documents_jsonl': doc_count,
        'documents_path': str(docs_path),
        'missing_docs_by_task': missing_docs,
        'missing_queries_by_task': missing_queries,
        'queries_jsonl': query_count,
        'queries_path': str(queries_path),
    }


def task_query_texts(root: Path) -> dict[str, str]:
    output = {}
    for row in read_jsonl(root / 'queries.input.jsonl'):
        output[str(row['id'])] = text_of(row)
    return output


def build_for_label(
    *,
    args: argparse.Namespace,
    label: str,
    tasks: Sequence[str],
) -> tuple[dict[str, Any], dict[str, dict[str, set[str]]]]:
    label_root = args.output_root / label
    compatible_rows: list[dict[str, Any]] = []
    rich_rows: list[dict[str, Any]] = []
    wanted_query_ids: set[str] = set()
    wanted_doc_ids: set[str] = set()
    wanted_query_ids_by_task: dict[str, set[str]] = defaultdict(set)
    wanted_doc_ids_by_task: dict[str, set[str]] = defaultdict(set)
    qrels_output: dict[str, dict[str, float]] = {}
    task_stats: dict[str, Any] = {}
    shape_counter: Counter[str] = Counter()
    bucket_counter: Counter[str] = Counter()

    for task in tasks:
        shared_root = task_root(args.run_root, task)
        rankings_path = (
            label_task_eval_root(args.run_root, label, task)
            / 'm110_full_corpus_rankings.jsonl'
        )
        if not rankings_path.is_file():
            raise FileNotFoundError(f'missing rankings: {rankings_path}')
        qrels_by_query = read_json(shared_root / 'quality_qrels.json')
        prepare_summary = read_json(shared_root / 'mteb_retrieval_prepare_summary.json')
        split = str(prepare_summary.get('split') or 'unknown')
        query_text_by_id = task_query_texts(shared_root)
        rankings_by_query = load_rankings(rankings_path)
        task_rows = []
        for query_index, query_id in enumerate(sorted(qrels_by_query)):
            if args.max_queries_per_task > 0 and query_index >= args.max_queries_per_task:
                break
            ranking_row = rankings_by_query.get(query_id)
            if ranking_row is None:
                continue
            row, rich = build_row(
                label=label,
                task=task,
                split=split,
                query_id=query_id,
                query_text=query_text_by_id.get(query_id)
                or str(ranking_row.get('query_text') or ''),
                qrels={
                    str(doc_id): float(grade)
                    for doc_id, grade in qrels_by_query[query_id].items()
                },
                ranking_row=ranking_row,
                sources=args.sources,
                teacher_source=args.teacher_score_source,
                source_top_k=args.source_top_k,
                max_candidates=args.max_candidates,
                max_qrel_positives=args.max_qrel_positives_per_query,
                max_pairwise_preferences=args.max_pairwise_preferences,
            )
            if not row['candidate_doc_ids'] or not any(row['labels']):
                continue
            compatible_rows.append(row)
            rich_rows.append(rich)
            task_rows.append(rich)
            wanted_query_ids.add(query_id)
            wanted_doc_ids.update(row['candidate_doc_ids'])
            wanted_query_ids_by_task[task].add(query_id)
            wanted_doc_ids_by_task[task].update(row['candidate_doc_ids'])
            qrels_output[query_id] = {
                str(doc_id): float(grade)
                for doc_id, grade in qrels_by_query[query_id].items()
                if float(grade) > 0.0
            }
            shape_counter.update([rich['query_shape']])
            bucket_counter.update(
                candidate['candidate_bucket']
                for candidate in rich['candidates']
            )
        task_positive_counts = [row['positive_count'] for row in task_rows]
        task_candidate_counts = [row['candidate_count'] for row in task_rows]
        task_stats[task] = {
            'rows': len(task_rows),
            'shape_counts': dict(Counter(row['query_shape'] for row in task_rows)),
            'candidate_count_mean': (
                statistics.mean(task_candidate_counts)
                if task_candidate_counts
                else 0.0
            ),
            'positive_count_mean': (
                statistics.mean(task_positive_counts)
                if task_positive_counts
                else 0.0
            ),
            'qrel_positive_count_mean': (
                statistics.mean(row['qrel_positive_count'] for row in task_rows)
                if task_rows
                else 0.0
            ),
        }
        log(f'{label} {task}: rows={len(task_rows)}')

    if not args.rich_only:
        write_jsonl(label_root / 'candidate_rows.jsonl', compatible_rows)
    write_jsonl(label_root / 'rich_candidate_rows.jsonl', rich_rows)
    write_json(label_root / 'quality_qrels.json', qrels_output)

    embedding_counts = {}
    if args.write_embeddings and not args.shared_embeddings:
        embedding_counts = write_embeddings_for_tasks(
            run_root=args.run_root,
            output_root=label_root,
            query_ids_by_task=wanted_query_ids_by_task,
            doc_ids_by_task=wanted_doc_ids_by_task,
        )

    summary = {
        'bucket_counts': dict(bucket_counter),
        'candidate_rows': len(compatible_rows),
        'embedding_counts': embedding_counts,
        'label': label,
        'query_ids': len(wanted_query_ids),
        'shape_counts': dict(shape_counter),
        'task_stats': task_stats,
        'unique_candidate_doc_ids': len(wanted_doc_ids),
    }
    write_json(label_root / 'weakshape_candidate_summary.json', summary)
    return summary, {
        'doc_ids_by_task': wanted_doc_ids_by_task,
        'query_ids_by_task': wanted_query_ids_by_task,
    }


def render_markdown(output_path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# MTEB Weak-Shape Candidate Root Summary',
        '',
        f"Run root: `{payload['run_root']}`",
        f"Teacher score source: `{payload['config']['teacher_score_source']}`",
        f"Source top-k: `{payload['config']['source_top_k']}`",
        f"Max candidates: `{payload['config']['max_candidates']}`",
        '',
        '## Labels',
        '',
        '| Label | Rows | Query IDs | Unique candidate docs |',
        '|---|---:|---:|---:|',
    ]
    for label, row in payload['labels'].items():
        lines.append(
            f"| `{label}` | {row['candidate_rows']} | {row['query_ids']} | "
            f"{row['unique_candidate_doc_ids']} |",
        )
    lines.extend(['', '## Shape Counts', ''])
    for label, row in payload['labels'].items():
        lines.extend([
            f'### `{label}`',
            '',
            '| Shape | Rows |',
            '|---|---:|',
        ])
        for shape, count in sorted(row['shape_counts'].items()):
            lines.append(f'| `{shape}` | {count} |')
        lines.append('')
    lines.extend(['## Task Stats', ''])
    for label, row in payload['labels'].items():
        lines.extend([
            f'### `{label}`',
            '',
            '| Task | Rows | Shape | Candidate mean | Positive mean | Qrel positive mean |',
            '|---|---:|---|---:|---:|---:|',
        ])
        for task, stats in sorted(row['task_stats'].items()):
            shape = ', '.join(
                f'{key}:{value}' for key, value in sorted(stats['shape_counts'].items())
            )
            lines.append(
                f"| {task} | {stats['rows']} | `{shape}` | "
                f"{float(stats['candidate_count_mean']):.1f} | "
                f"{float(stats['positive_count_mean']):.1f} | "
                f"{float(stats['qrel_positive_count_mean']):.1f} |",
            )
        lines.append('')
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.shared_embeddings:
        args.write_embeddings = True
    if args.source_top_k <= 0:
        raise SystemExit('--source-top-k must be positive')
    if args.max_candidates <= 0:
        raise SystemExit('--max-candidates must be positive')
    if args.teacher_score_source not in args.sources:
        args.sources = list(args.sources) + [args.teacher_score_source]
    tasks = args.tasks or available_tasks(args.run_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_root / 'weakshape_candidate_build_config.json',
        {
            'labels': args.labels,
            'max_candidates': args.max_candidates,
            'max_pairwise_preferences': args.max_pairwise_preferences,
            'max_qrel_positives_per_query': args.max_qrel_positives_per_query,
            'max_queries_per_task': args.max_queries_per_task,
            'rich_only': args.rich_only,
            'run_root': str(args.run_root),
            'shared_embeddings': args.shared_embeddings,
            'source_top_k': args.source_top_k,
            'sources': args.sources,
            'tasks': tasks,
            'teacher_score_source': args.teacher_score_source,
            'write_embeddings': args.write_embeddings,
        },
    )
    label_summaries = {}
    label_indexes = {}
    for label in args.labels:
        log(f'building label={label}')
        label_summaries[label], label_indexes[label] = build_for_label(
            args=args,
            label=label,
            tasks=tasks,
        )
    shared_embedding_counts = {}
    if args.shared_embeddings:
        shared_query_ids_by_task: dict[str, set[str]] = defaultdict(set)
        shared_doc_ids_by_task: dict[str, set[str]] = defaultdict(set)
        for indexes in label_indexes.values():
            for task, ids in indexes['query_ids_by_task'].items():
                shared_query_ids_by_task[task].update(ids)
            for task, ids in indexes['doc_ids_by_task'].items():
                shared_doc_ids_by_task[task].update(ids)
        shared_root = args.output_root / '_shared_embeddings'
        log(f'writing shared embeddings {shared_root}')
        shared_embedding_counts = write_embeddings_for_tasks(
            run_root=args.run_root,
            output_root=shared_root,
            query_ids_by_task=shared_query_ids_by_task,
            doc_ids_by_task=shared_doc_ids_by_task,
        )
        write_json(
            shared_root / 'weakshape_shared_embedding_summary.json',
            shared_embedding_counts,
        )
        for label in args.labels:
            label_root = args.output_root / label
            symlink_or_replace(shared_root / 'queries.jsonl', label_root / 'queries.jsonl')
            symlink_or_replace(
                shared_root / 'documents.jsonl',
                label_root / 'documents.jsonl',
            )
            label_summaries[label]['embedding_counts'] = {
                'documents_jsonl': shared_embedding_counts['documents_jsonl'],
                'mode': 'shared_symlink',
                'queries_jsonl': shared_embedding_counts['queries_jsonl'],
                'shared_root': str(shared_root),
            }
            write_json(
                label_root / 'weakshape_candidate_summary.json',
                label_summaries[label],
            )
    payload = {
        'config': {
            'max_candidates': args.max_candidates,
            'shared_embeddings': args.shared_embeddings,
            'source_top_k': args.source_top_k,
            'teacher_score_source': args.teacher_score_source,
            'write_embeddings': args.write_embeddings,
        },
        'labels': label_summaries,
        'run_root': str(args.run_root),
        'shared_embedding_counts': shared_embedding_counts,
        'tasks': tasks,
    }
    write_json(args.output_root / 'weakshape_candidate_summary.json', payload)
    render_markdown(args.output_root / 'weakshape_candidate_summary.md', payload)
    log(f'wrote {args.output_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
