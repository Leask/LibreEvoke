#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import heapq
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a BEIR train/dev subset root for RankStage-L2 atom-reranker '
            'teacher synthesis. The output is embedding-free input JSONL: '
            'documents.input.jsonl, queries.input.jsonl, and quality_qrels.json.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, default=Path('/home/huoju/leask/data/beir_official'))
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--splits', default='train,dev')
    parser.add_argument('--max-queries', type=int, default=20000)
    parser.add_argument('--max-background-docs', type=int, default=150000)
    parser.add_argument('--max-text-chars', type=int, default=6000)
    parser.add_argument('--min-text-chars', type=int, default=1)
    parser.add_argument('--doc-id-prefix-template', default='beir15:{dataset}:d:')
    parser.add_argument('--query-id-prefix-template', default='beir15:{dataset}:q:')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[beir_train_subset] {message}', flush=True)


def stable_hash(value: str) -> int:
    digest = hashlib.sha256(value.encode('utf-8')).hexdigest()
    return int(digest[:16], 16)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def clean_text(value: Any, *, limit: int) -> str:
    text = ' '.join(str(value or '').replace('\x00', ' ').split())
    return text[:limit].strip()


def doc_text(row: dict[str, Any], *, limit: int) -> str:
    title = clean_text(row.get('title'), limit=512)
    body = clean_text(row.get('text'), limit=limit)
    if title and body and title.lower() not in body[:512].lower():
        return clean_text(f'{title}\n{body}', limit=limit)
    return body or title


def prefixed_id(template: str, *, dataset: str, raw_id: str) -> str:
    return f'{template.format(dataset=dataset)}{raw_id}'


def load_query_texts(path: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    for row in read_jsonl(path):
        raw_id = str(row.get('_id') or row.get('id') or '')
        if raw_id:
            texts[raw_id] = str(row.get('text') or '')
    return texts


def read_split_qrels(
    *,
    dataset_root: Path,
    dataset: str,
    splits: list[str],
    query_id_template: str,
    doc_id_template: str,
    query_texts: dict[str, str],
) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    qrels: dict[str, dict[str, float]] = {}
    stats = {
        'input_qrels': 0,
        'positive_input_qrels': 0,
        'missing_query_text_qrels': 0,
        'non_positive_qrels': 0,
    }
    for split in splits:
        path = dataset_root / 'qrels' / f'{split}.tsv'
        if not path.exists():
            log(f'skip missing qrels split: {path}')
            continue
        with path.open(encoding='utf-8') as handle:
            reader = csv.DictReader(handle, delimiter='\t')
            for row in reader:
                stats['input_qrels'] += 1
                score = float(row.get('score') or 0.0)
                if score <= 0.0:
                    stats['non_positive_qrels'] += 1
                    continue
                stats['positive_input_qrels'] += 1
                raw_query_id = str(row['query-id'])
                if raw_query_id not in query_texts:
                    stats['missing_query_text_qrels'] += 1
                    continue
                raw_doc_id = str(row['corpus-id'])
                query_id = prefixed_id(query_id_template, dataset=dataset, raw_id=raw_query_id)
                doc_id = prefixed_id(doc_id_template, dataset=dataset, raw_id=raw_doc_id)
                current = qrels.setdefault(query_id, {}).get(doc_id)
                if current is None or score > current:
                    qrels[query_id][doc_id] = score
    return qrels, stats


def limit_qrels(qrels: dict[str, dict[str, float]], *, max_queries: int) -> dict[str, dict[str, float]]:
    if max_queries <= 0 or len(qrels) <= max_queries:
        return dict(sorted(qrels.items()))
    selected = sorted(qrels, key=lambda value: (stable_hash(value), value))[:max_queries]
    return {query_id: qrels[query_id] for query_id in sorted(selected)}


def background_doc_ids(
    *,
    corpus_path: Path,
    dataset: str,
    doc_id_template: str,
    positive_doc_ids: set[str],
    max_background_docs: int,
) -> set[str]:
    if max_background_docs <= 0:
        return set()

    selected: list[tuple[int, str]] = []
    rows = 0
    positives_seen = 0
    for row in read_jsonl(corpus_path):
        rows += 1
        raw_id = str(row.get('_id') or row.get('id') or '')
        if not raw_id:
            continue
        doc_id = prefixed_id(doc_id_template, dataset=dataset, raw_id=raw_id)
        if doc_id in positive_doc_ids:
            positives_seen += 1
            continue
        key = stable_hash(doc_id)
        if len(selected) < max_background_docs:
            heapq.heappush(selected, (-key, doc_id))
            continue
        worst_key = -selected[0][0]
        if key >= worst_key:
            continue
        heapq.heapreplace(selected, (-key, doc_id))
    log(
        'background sample scan '
        f'rows={rows} positives_seen={positives_seen} selected={len(selected)}'
    )
    return {doc_id for _negative_key, doc_id in selected}


def write_documents(
    *,
    corpus_path: Path,
    output_path: Path,
    dataset: str,
    doc_id_template: str,
    selected_doc_ids: set[str],
    positive_doc_ids: set[str],
    max_text_chars: int,
    min_text_chars: int,
) -> tuple[int, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    empty_text = 0
    with output_path.open('w', encoding='utf-8') as handle:
        for row in read_jsonl(corpus_path):
            raw_id = str(row.get('_id') or row.get('id') or '')
            if not raw_id:
                continue
            doc_id = prefixed_id(doc_id_template, dataset=dataset, raw_id=raw_id)
            if doc_id not in selected_doc_ids:
                continue
            text = doc_text(row, limit=max_text_chars)
            if len(text) < min_text_chars:
                empty_text += 1
                continue
            handle.write(
                json.dumps(
                    {
                        'id': doc_id,
                        'metadata': {
                            'beir_dataset': dataset,
                            'raw_id': raw_id,
                            'subset_source': (
                                'qrel_positive'
                                if doc_id in positive_doc_ids
                                else 'background'
                            ),
                            'title': clean_text(row.get('title'), limit=512),
                        },
                        'text': text,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + '\n',
            )
            written += 1
    return written, empty_text


def write_queries(
    *,
    query_texts: dict[str, str],
    qrels: dict[str, dict[str, float]],
    output_path: Path,
    dataset: str,
    query_id_template: str,
    max_text_chars: int,
    min_text_chars: int,
) -> tuple[int, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    empty_text = 0
    with output_path.open('w', encoding='utf-8') as handle:
        for query_id in sorted(qrels):
            raw_query_id = query_id.rsplit(':', 1)[-1]
            text = clean_text(query_texts.get(raw_query_id), limit=max_text_chars)
            if len(text) < min_text_chars:
                empty_text += 1
                continue
            expected_query_id = prefixed_id(query_id_template, dataset=dataset, raw_id=raw_query_id)
            if expected_query_id != query_id:
                raise ValueError(f'query id mismatch: {expected_query_id} != {query_id}')
            handle.write(
                json.dumps(
                    {
                        'id': query_id,
                        'metadata': {
                            'beir_dataset': dataset,
                            'raw_query_id': raw_query_id,
                            'subset_source': 'train_dev_qrels',
                        },
                        'text': text,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + '\n',
            )
            written += 1
    return written, empty_text


def main() -> int:
    args = parse_args()
    dataset_root = args.beir_root / args.dataset
    corpus_path = dataset_root / 'corpus.jsonl'
    queries_path = dataset_root / 'queries.jsonl'
    for path in (corpus_path, queries_path):
        if not path.exists():
            raise FileNotFoundError(path)

    splits = [item.strip() for item in args.splits.split(',') if item.strip()]
    if not splits:
        raise ValueError('--splits must include at least one split name')

    doc_id_template = args.doc_id_prefix_template
    query_id_template = args.query_id_prefix_template
    query_texts = load_query_texts(queries_path)
    qrels_all, qrel_stats = read_split_qrels(
        dataset_root=dataset_root,
        dataset=args.dataset,
        splits=splits,
        query_id_template=query_id_template,
        doc_id_template=doc_id_template,
        query_texts=query_texts,
    )
    qrels = limit_qrels(qrels_all, max_queries=args.max_queries)
    positive_doc_ids = {
        doc_id
        for values in qrels.values()
        for doc_id, score in values.items()
        if float(score) > 0.0
    }
    background_ids = background_doc_ids(
        corpus_path=corpus_path,
        dataset=args.dataset,
        doc_id_template=doc_id_template,
        positive_doc_ids=positive_doc_ids,
        max_background_docs=args.max_background_docs,
    )
    selected_doc_ids = positive_doc_ids | background_ids

    args.output_root.mkdir(parents=True, exist_ok=True)
    documents, empty_documents = write_documents(
        corpus_path=corpus_path,
        output_path=args.output_root / 'documents.input.jsonl',
        dataset=args.dataset,
        doc_id_template=doc_id_template,
        selected_doc_ids=selected_doc_ids,
        positive_doc_ids=positive_doc_ids,
        max_text_chars=args.max_text_chars,
        min_text_chars=args.min_text_chars,
    )
    queries, empty_queries = write_queries(
        query_texts=query_texts,
        qrels=qrels,
        output_path=args.output_root / 'queries.input.jsonl',
        dataset=args.dataset,
        query_id_template=query_id_template,
        max_text_chars=args.max_text_chars,
        min_text_chars=args.min_text_chars,
    )
    written_doc_ids = {
        str(row['id'])
        for row in read_jsonl(args.output_root / 'documents.input.jsonl')
    }
    filtered_qrels = {
        query_id: {
            doc_id: score
            for doc_id, score in values.items()
            if doc_id in written_doc_ids
        }
        for query_id, values in qrels.items()
    }
    filtered_qrels = {
        query_id: values
        for query_id, values in filtered_qrels.items()
        if values
    }
    write_json(args.output_root / 'quality_qrels.json', filtered_qrels)

    summary = {
        'background_docs_requested': args.max_background_docs,
        'background_docs_selected': len(background_ids),
        'beir_root': str(args.beir_root),
        'dataset': args.dataset,
        'doc_id_prefix_template': args.doc_id_prefix_template,
        'documents': documents,
        'empty_documents_skipped': empty_documents,
        'empty_queries_skipped': empty_queries,
        'input_qrel_queries': len(qrels_all),
        'max_queries': args.max_queries,
        'output_root': str(args.output_root),
        'positive_docs_selected': len(positive_doc_ids),
        'qrel_pairs': sum(len(values) for values in filtered_qrels.values()),
        'qrel_queries': len(filtered_qrels),
        'queries': queries,
        'query_id_prefix_template': args.query_id_prefix_template,
        'selected_docs_requested': len(selected_doc_ids),
        'splits': splits,
        **qrel_stats,
    }
    write_json(args.output_root / 'beir_train_subset_summary.json', summary)
    log(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
