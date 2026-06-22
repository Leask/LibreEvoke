#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import torch

from research_sae_common import write_json


DEFAULT_OFFICIAL_ROOT = Path(
    '/home/adam/src/psql_bm25s-dev-data/m310b_official_roots_subset_v1',
)
DEFAULT_SURFACE_ROOT = Path(
    '/home/adam/src/psql_bm25s-dev-runs/ii42-m310b-official-subset-v1/full/base_m190',
)
DEFAULT_QUORA_SURFACE_ROOT = Path(
    '/home/adam/src/psql_bm25s-dev-runs/ii42-m310b-official-subset-v1/quora1000/base_m190/quora',
)
DEFAULT_OUTPUT_ROOT = Path(
    '/home/adam/src/psql_bm25s-dev-data/m310_stratified_official_surface_v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build stratified M310 official posting-surface candidate rows.',
    )
    parser.add_argument('--official-root', type=Path, default=DEFAULT_OFFICIAL_ROOT)
    parser.add_argument('--surface-root', type=Path, default=DEFAULT_SURFACE_ROOT)
    parser.add_argument(
        '--quora-surface-root',
        type=Path,
        default=DEFAULT_QUORA_SURFACE_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        '--datasets',
        default='arguana,fiqa,nfcorpus,scidocs,scifact,trec-covid,quora',
    )
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--train-frac', type=float, default=0.70)
    parser.add_argument('--val-frac', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=31022)
    parser.add_argument(
        '--teacher-score',
        choices=('dense_cosine', 'posting_score', 'sae_score', 'latent_posting_score'),
        default='dense_cosine',
    )
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def split_key(seed: int, dataset: str, query_id: str) -> str:
    payload = f'{seed}\t{dataset}\t{query_id}'.encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def surface_path(args: argparse.Namespace, dataset: str) -> Path:
    if dataset == 'quora':
        return args.quora_surface_root / 'posting_surface.jsonl'
    return args.surface_root / dataset / 'posting_surface.jsonl'


def positive_doc_ids(row: dict[str, Any]) -> set[str]:
    relevant = row.get('relevant') or []
    output: set[str] = set()
    for value in relevant:
        if isinstance(value, dict):
            doc_id = value.get('doc_id') or value.get('id')
        else:
            doc_id = value
        if doc_id is not None:
            output.add(str(doc_id))
    for candidate in row.get('candidates') or []:
        if float(candidate.get('label') or 0.0) > 0.0:
            output.add(str(candidate.get('doc_id')))
    return output


def candidate_score(candidate: dict[str, Any], key: str) -> float:
    value = candidate.get(key)
    if value is None:
        value = candidate.get('posting_traversal_score')
    if value is None:
        value = candidate.get('posting_score')
    if value is None:
        value = 0.0
    return float(value)


def row_from_surface(
    *,
    raw: dict[str, Any],
    dataset: str,
    split: str,
    candidate_k: int,
    teacher_score: str,
) -> tuple[dict[str, Any] | None, str]:
    candidates = list(raw.get('candidates') or [])
    if len(candidates) < candidate_k:
        return None, 'short_candidates'
    positives = positive_doc_ids(raw)
    if not positives:
        return None, 'no_positive'

    candidates.sort(key=lambda item: candidate_score(item, 'posting_score'), reverse=True)
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        doc_id = str(candidate.get('doc_id'))
        if doc_id in seen:
            continue
        selected.append(candidate)
        seen.add(doc_id)
        if len(selected) >= candidate_k:
            break
    if len(selected) < candidate_k:
        return None, 'short_unique_candidates'

    selected_doc_ids = {str(candidate.get('doc_id')) for candidate in selected}
    has_positive = bool(selected_doc_ids & positives)
    category = 'official_surface_hit'
    if not has_positive:
        positive_candidates = [
            candidate for candidate in candidates
            if str(candidate.get('doc_id')) in positives
        ]
        if not positive_candidates:
            return None, 'positive_absent_from_surface'
        positive_candidates.sort(
            key=lambda item: candidate_score(item, 'posting_score'),
            reverse=True,
        )
        best_positive = positive_candidates[0]
        best_positive_id = str(best_positive.get('doc_id'))
        if best_positive_id not in selected_doc_ids:
            selected[-1] = best_positive
        category = 'official_surface_positive_injected'

    doc_ids = [str(candidate.get('doc_id')) for candidate in selected]
    labels = [
        max(float(candidate.get('label') or 0.0), 1.0 if doc_id in positives else 0.0)
        for candidate, doc_id in zip(selected, doc_ids)
    ]
    if not any(value > 0.0 for value in labels):
        return None, 'no_selected_positive'

    bm25_scores = [candidate_score(candidate, 'bm25_score') for candidate in selected]
    if teacher_score == 'dense_cosine':
        dense_scores = [0.0 for _candidate in selected]
    else:
        dense_scores = [candidate_score(candidate, teacher_score) for candidate in selected]
    query_id = str(raw.get('query_id'))
    return {
        'bm25_scores': bm25_scores,
        'candidate_doc_ids': doc_ids,
        'dense_scores': dense_scores,
        'id': f'm310_stratified:{dataset}:{split}:{query_id}',
        'labels': labels,
        'query_id': query_id,
        'row_category': category,
        'row_weight': 1.0,
        'source_family': f'm310_stratified_official:{dataset}',
        'split': split,
    }, category


def assign_splits(
    rows: list[dict[str, Any]],
    *,
    dataset: str,
    seed: int,
    train_frac: float,
    val_frac: float,
) -> dict[str, str]:
    ordered = sorted(
        rows,
        key=lambda row: split_key(seed, dataset, str(row.get('query_id'))),
    )
    total = len(ordered)
    train_n = int(round(total * train_frac))
    val_n = int(round(total * val_frac))
    if total >= 3:
        train_n = min(max(train_n, 1), total - 2)
        val_n = min(max(val_n, 1), total - train_n - 1)
    assignments: dict[str, str] = {}
    for index, row in enumerate(ordered):
        if index < train_n:
            split = 'train'
        elif index < train_n + val_n:
            split = 'validation'
        else:
            split = 'test'
        assignments[str(row.get('query_id'))] = split
    return assignments


def collect_rows(args: argparse.Namespace) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    split_rows: dict[str, list[dict[str, Any]]] = {
        'train': [],
        'validation': [],
        'test': [],
    }
    summary: dict[str, Any] = {
        'candidate_k': args.candidate_k,
        'datasets': {},
        'teacher_score': args.teacher_score,
    }
    for dataset in [item.strip() for item in args.datasets.split(',') if item.strip()]:
        path = surface_path(args, dataset)
        raw_rows = list(read_jsonl(path))
        assignments = assign_splits(
            raw_rows,
            dataset=dataset,
            seed=args.seed,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        )
        dropped: Counter[str] = Counter()
        categories: Counter[str] = Counter()
        split_counts: Counter[str] = Counter()
        for raw in raw_rows:
            split = assignments[str(raw.get('query_id'))]
            row, status = row_from_surface(
                raw=raw,
                dataset=dataset,
                split=split,
                candidate_k=args.candidate_k,
                teacher_score=args.teacher_score,
            )
            if row is None:
                dropped[status] += 1
                continue
            categories[status] += 1
            split_counts[split] += 1
            split_rows[split].append(row)
        summary['datasets'][dataset] = {
            'categories': dict(sorted(categories.items())),
            'dropped': dict(sorted(dropped.items())),
            'input_rows': len(raw_rows),
            'output_rows': int(sum(split_counts.values())),
            'split_counts': dict(sorted(split_counts.items())),
            'surface_path': str(path),
        }
    return split_rows, summary


def dataset_from_query_id(query_id: str) -> str:
    parts = query_id.split(':')
    if len(parts) >= 4 and parts[0] == 'beir15':
        return parts[1]
    raise ValueError(f'cannot infer dataset from query id: {query_id}')


def load_query_vectors(path: Path, query_ids: set[str]) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for row in read_jsonl(path):
        query_id = str(row.get('id'))
        if query_id not in query_ids:
            continue
        embedding = row.get('embedding')
        if not isinstance(embedding, list):
            continue
        vector = torch.tensor(embedding, dtype=torch.float32)
        norm = torch.linalg.vector_norm(vector).clamp_min(1.0e-12)
        output[query_id] = vector / norm
        if len(output) == len(query_ids):
            break
    return output


def fill_dense_cosine_scores(
    *,
    args: argparse.Namespace,
    split_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    rows_by_dataset: dict[str, list[tuple[str, int, dict[str, Any]]]] = defaultdict(list)
    for split, rows in split_rows.items():
        for index, row in enumerate(rows):
            rows_by_dataset[dataset_from_query_id(str(row['query_id']))].append(
                (split, index, row),
            )

    output: dict[str, Any] = {}
    for dataset, rows in sorted(rows_by_dataset.items()):
        dataset_root = args.official_root / dataset
        query_ids = {str(row['query_id']) for _split, _index, row in rows}
        query_vectors = load_query_vectors(dataset_root / 'queries.jsonl', query_ids)
        missing_queries = query_ids - set(query_vectors)
        if missing_queries:
            raise ValueError(
                f'missing query embeddings for {dataset}: '
                f'{sorted(missing_queries)[:5]}',
            )

        doc_refs: dict[str, list[tuple[dict[str, Any], int, str]]] = defaultdict(list)
        for _split, _index, row in rows:
            query_id = str(row['query_id'])
            row['dense_scores'] = [0.0 for _doc_id in row['candidate_doc_ids']]
            for pos, doc_id in enumerate(row['candidate_doc_ids']):
                doc_refs[str(doc_id)].append((row, pos, query_id))

        found_docs: set[str] = set()
        for doc_row in read_jsonl(dataset_root / 'documents.jsonl'):
            doc_id = str(doc_row.get('id'))
            refs = doc_refs.get(doc_id)
            if not refs:
                continue
            embedding = doc_row.get('embedding')
            if not isinstance(embedding, list):
                continue
            vector = torch.tensor(embedding, dtype=torch.float32)
            norm = torch.linalg.vector_norm(vector).clamp_min(1.0e-12)
            vector = vector / norm
            for row, pos, query_id in refs:
                row['dense_scores'][pos] = float(torch.dot(query_vectors[query_id], vector))
            found_docs.add(doc_id)
            if len(found_docs) == len(doc_refs):
                break

        missing_docs = set(doc_refs) - found_docs
        if missing_docs:
            raise ValueError(
                f'missing document embeddings for {dataset}: '
                f'{sorted(missing_docs)[:5]}',
            )
        output[dataset] = {
            'documents_scored': len(found_docs),
            'query_count': len(query_ids),
            'row_count': len(rows),
        }
    return output


def needed_ids(rows: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    query_ids = {str(row['query_id']) for row in rows}
    doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids', ())
    }
    return query_ids, doc_ids


def copy_filtered_jsonl(
    *,
    source: Path,
    target: Path,
    wanted_ids: set[str],
) -> int:
    return write_jsonl(
        target,
        (row for row in read_jsonl(source) if str(row.get('id')) in wanted_ids),
    )


def copy_embeddings(args: argparse.Namespace, split_rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    datasets = [item.strip() for item in args.datasets.split(',') if item.strip()]
    output: dict[str, Any] = {}
    for split, rows in split_rows.items():
        root = args.output_root / f'{split}-candidate-rows'
        root.mkdir(parents=True, exist_ok=True)
        query_ids, doc_ids = needed_ids(rows)
        query_count = 0
        doc_count = 0
        qrels: dict[str, dict[str, float]] = {}
        for dataset in datasets:
            dataset_root = args.official_root / dataset
            dataset_query_ids = {
                query_id for query_id in query_ids
                if query_id.startswith(f'beir15:{dataset}:q:')
            }
            dataset_doc_ids = {
                doc_id for doc_id in doc_ids
                if doc_id.startswith(f'beir15:{dataset}:d:')
            }
            query_count += copy_filtered_jsonl(
                source=dataset_root / 'queries.jsonl',
                target=root / f'.tmp_queries_{dataset}.jsonl',
                wanted_ids=dataset_query_ids,
            )
            doc_count += copy_filtered_jsonl(
                source=dataset_root / 'documents.jsonl',
                target=root / f'.tmp_documents_{dataset}.jsonl',
                wanted_ids=dataset_doc_ids,
            )
            raw_qrels_path = dataset_root / 'quality_qrels.json'
            if raw_qrels_path.is_file():
                payload = json.loads(raw_qrels_path.read_text(encoding='utf-8'))
                for query_id in dataset_query_ids:
                    if query_id in payload:
                        qrels[query_id] = payload[query_id]
        with (root / 'queries.jsonl').open('w', encoding='utf-8') as out:
            for dataset in datasets:
                tmp = root / f'.tmp_queries_{dataset}.jsonl'
                if tmp.exists():
                    out.write(tmp.read_text(encoding='utf-8'))
                    tmp.unlink()
        with (root / 'documents.jsonl').open('w', encoding='utf-8') as out:
            for dataset in datasets:
                tmp = root / f'.tmp_documents_{dataset}.jsonl'
                if tmp.exists():
                    out.write(tmp.read_text(encoding='utf-8'))
                    tmp.unlink()
        write_json(root / 'quality_qrels.json', qrels)
        output[split] = {
            'candidate_rows': len(rows),
            'documents': doc_count,
            'queries': query_count,
            'root': str(root),
        }
    return output


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f'output root exists: {args.output_root}')
    args.output_root.mkdir(parents=True, exist_ok=True)
    split_rows, summary = collect_rows(args)
    if args.teacher_score == 'dense_cosine':
        summary['dense_cosine_scores'] = fill_dense_cosine_scores(
            args=args,
            split_rows=split_rows,
        )
    for split, rows in split_rows.items():
        root = args.output_root / f'{split}-candidate-rows'
        root.mkdir(parents=True, exist_ok=True)
        write_jsonl(root / 'candidate_rows.jsonl', rows)
        families = Counter(str(row['source_family']) for row in rows)
        categories = Counter(str(row['row_category']) for row in rows)
        write_json(root / 'm130_candidate_rows_summary.json', {
            'candidate_k': args.candidate_k,
            'row_category_counts': dict(sorted(categories.items())),
            'rows': len(rows),
            'source_family_counts': dict(sorted(families.items())),
            'split': split,
        })
    summary['embedding_copy'] = copy_embeddings(args, split_rows)
    summary['split_totals'] = {
        split: len(rows) for split, rows in split_rows.items()
    }
    write_json(args.output_root / 'stratified_surface_rows_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
