#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare one official BEIR dataset for the full-corpus dense/SAE '
            'evaluator. The output keeps full corpus documents but only uses '
            'the requested qrels split as evaluable queries.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--exclude-query-ids-json',
        type=Path,
        help=(
            'Optional JSON object mapping dataset names to raw query ids that '
            'must be removed from qrels-backed evaluation.'
        ),
    )
    parser.add_argument(
        '--split-name',
        default='all-test',
        help='Human-readable split name written into the summary.',
    )
    parser.add_argument(
        '--qrel-split',
        default='test',
        help=(
            'BEIR qrels split to load, for example train, dev, or test. '
            'Qa train roots must not use test.'
        ),
    )
    parser.add_argument(
        '--max-eval-queries',
        type=int,
        default=0,
        help=(
            'Optional deterministic query sample size for canary evaluation. '
            'Documents remain full corpus; only qrels-backed eval queries are '
            'sampled.'
        ),
    )
    parser.add_argument(
        '--query-sample-seed',
        type=int,
        default=130,
        help='Seed used with --max-eval-queries.',
    )
    parser.add_argument(
        '--qrel-doc-id-prefix',
        default='',
        help=(
            'Optional prefix applied to qrel document ids. This is needed '
            'when reusing materialized corpus files whose document ids wrap '
            'the raw BEIR id.'
        ),
    )
    parser.add_argument(
        '--qrel-query-id-prefix',
        default='',
        help=(
            'Optional prefix applied to qrel and output query ids. This is '
            'needed when reusing materialized query files whose ids wrap the '
            'raw BEIR query id.'
        ),
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def doc_text(row: dict[str, Any]) -> str:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return title or text


def read_qrels(
    path: Path,
    *,
    doc_id_prefix: str = '',
    query_id_prefix: str = '',
) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open(encoding='utf-8') as handle:
        header = next(handle, '').rstrip('\n').split('\t')
        if len(header) < 3:
            raise ValueError(f'invalid qrels header: {path}')
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            query_id, doc_id, score_text = parts[:3]
            if query_id_prefix:
                query_id = f'{query_id_prefix}{query_id}'
            if doc_id_prefix:
                doc_id = f'{doc_id_prefix}{doc_id}'
            score = float(score_text)
            qrels.setdefault(query_id, {})
            current = qrels[query_id].get(doc_id)
            if current is None or score > current:
                qrels[query_id][doc_id] = score
    return qrels


def write_documents(src: Path, dst: Path) -> int:
    count = 0
    with dst.open('w', encoding='utf-8') as output:
        for row in read_jsonl(src):
            output.write(
                json.dumps(
                    {
                        'id': str(row['_id']),
                        'metadata': row.get('metadata') or {},
                        'text': doc_text(row),
                    },
                    sort_keys=True,
                )
                + '\n',
            )
            count += 1
    return count


def write_queries(
    src: Path,
    dst: Path,
    qrels: dict[str, dict[str, float]],
    *,
    query_id_prefix: str = '',
) -> tuple[int, int]:
    total = 0
    evaluable = 0
    with dst.open('w', encoding='utf-8') as output:
        for row in read_jsonl(src):
            total += 1
            raw_query_id = str(row['_id'])
            query_id = (
                f'{query_id_prefix}{raw_query_id}'
                if query_id_prefix
                else raw_query_id
            )
            if query_id not in qrels:
                continue
            output.write(
                json.dumps(
                    {
                        'id': query_id,
                        'metadata': row.get('metadata') or {},
                        'text': str(row.get('text') or ''),
                    },
                    sort_keys=True,
                )
                + '\n',
            )
            evaluable += 1
    return total, evaluable


def load_excluded_query_ids(
    path: Path | None,
    *,
    dataset: str,
) -> set[str]:
    if path is None:
        return set()
    payload = json.loads(path.read_text(encoding='utf-8'))
    values = payload.get(dataset, [])
    return {str(value) for value in values}


def filter_qrels(
    qrels: dict[str, dict[str, float]],
    *,
    excluded_query_ids: set[str],
    max_eval_queries: int,
    query_sample_seed: int,
) -> dict[str, dict[str, float]]:
    if not excluded_query_ids:
        filtered = dict(qrels)
    else:
        filtered = {
            query_id: values
            for query_id, values in qrels.items()
            if query_id not in excluded_query_ids
        }
    if max_eval_queries <= 0 or len(filtered) <= max_eval_queries:
        return filtered
    query_ids = sorted(filtered)
    rng = random.Random(query_sample_seed)
    sampled = set(rng.sample(query_ids, k=max_eval_queries))
    return {
        query_id: values
        for query_id, values in filtered.items()
        if query_id in sampled
    }


def main() -> int:
    args = parse_args()
    dataset_root = args.beir_root / args.dataset
    corpus_path = dataset_root / 'corpus.jsonl'
    queries_path = dataset_root / 'queries.jsonl'
    qrels_path = dataset_root / 'qrels' / f'{args.qrel_split}.tsv'
    if not corpus_path.exists():
        raise FileNotFoundError(corpus_path)
    if not queries_path.exists():
        raise FileNotFoundError(queries_path)
    if not qrels_path.exists():
        raise FileNotFoundError(qrels_path)

    args.output_root.mkdir(parents=True, exist_ok=True)
    qrels = read_qrels(
        qrels_path,
        doc_id_prefix=args.qrel_doc_id_prefix,
        query_id_prefix=args.qrel_query_id_prefix,
    )
    excluded_query_ids = load_excluded_query_ids(
        args.exclude_query_ids_json,
        dataset=args.dataset,
    )
    qrels = filter_qrels(
        qrels,
        excluded_query_ids=excluded_query_ids,
        max_eval_queries=args.max_eval_queries,
        query_sample_seed=args.query_sample_seed,
    )
    documents = write_documents(
        corpus_path,
        args.output_root / 'documents.input.jsonl',
    )
    total_queries, evaluable_queries = write_queries(
        queries_path,
        args.output_root / 'queries.input.jsonl',
        qrels,
        query_id_prefix=args.qrel_query_id_prefix,
    )
    (args.output_root / 'quality_qrels.json').write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    summary = {
        'beir_root': str(args.beir_root),
        'dataset': args.dataset,
        'documents': documents,
        'evaluable_queries': evaluable_queries,
        'evaluable_test_queries': (
            evaluable_queries if args.qrel_split == 'test' else 0
        ),
        'excluded_query_ids': len(excluded_query_ids),
        'output_root': str(args.output_root),
        'qrels': sum(len(row) for row in qrels.values()),
        'qrel_split': args.qrel_split,
        'qrel_doc_id_prefix': args.qrel_doc_id_prefix,
        'qrel_query_id_prefix': args.qrel_query_id_prefix,
        'qrels_queries': len(qrels),
        'requested_max_eval_queries': args.max_eval_queries,
        'query_sample_seed': args.query_sample_seed,
        'split_name': args.split_name,
        'test_qrels_used_for_training': args.qrel_split == 'test',
        'total_queries': total_queries,
    }
    (args.output_root / 'official_prepare_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
