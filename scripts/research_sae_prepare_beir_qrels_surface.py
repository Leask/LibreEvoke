#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare a qrels-backed BEIR surface over an already materialized '
            'M150 dataset. This is intended for non-test train/dev qrels used '
            'by targeted Stage-C training rows.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--materialized-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--qrel-split',
        action='append',
        required=True,
        help='Qrels split to include. Repeat for multiple splits.',
    )
    parser.add_argument(
        '--max-queries',
        type=int,
        default=0,
        help='Optional deterministic cap after qrel loading.',
    )
    return parser.parse_args()


def read_jsonl_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ids.add(str(row['id']))
    return ids


def read_qrels(
    *,
    beir_root: Path,
    dataset: str,
    splits: Iterable[str],
    valid_queries: set[str],
    valid_docs: set[str],
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    qrels: dict[str, dict[str, float]] = {}
    raw_queries = 0
    raw_qrels = 0
    dropped_queries = 0
    dropped_docs = 0
    for split in splits:
        path = beir_root / dataset / 'qrels' / f'{split}.tsv'
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(encoding='utf-8') as handle:
            header = next(handle, '').rstrip('\n').split('\t')
            if header[:3] != ['query-id', 'corpus-id', 'score']:
                raise ValueError(f'invalid qrels header: {path}')
            seen_split_queries: set[str] = set()
            for line in handle:
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 3:
                    continue
                raw_query_id, raw_doc_id, score_text = parts[:3]
                seen_split_queries.add(raw_query_id)
                raw_qrels += 1
                query_id = f'beir15:{dataset}:q:{raw_query_id}'
                doc_id = f'beir15:{dataset}:d:{raw_doc_id}'
                if query_id not in valid_queries:
                    dropped_queries += 1
                    continue
                if doc_id not in valid_docs:
                    dropped_docs += 1
                    continue
                score = float(score_text)
                current = qrels.setdefault(query_id, {}).get(doc_id)
                if current is None or score > current:
                    qrels[query_id][doc_id] = score
            raw_queries += len(seen_split_queries)
    summary = {
        'dropped_doc_qrels': dropped_docs,
        'dropped_query_qrels': dropped_queries,
        'raw_qrels': raw_qrels,
        'raw_split_queries': raw_queries,
    }
    return qrels, summary


def symlink_or_replace(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def main() -> int:
    args = parse_args()
    dataset_root = args.materialized_root / args.dataset
    docs_path = dataset_root / 'documents.jsonl'
    queries_path = dataset_root / 'queries.jsonl'
    if not docs_path.exists():
        raise FileNotFoundError(docs_path)
    if not queries_path.exists():
        raise FileNotFoundError(queries_path)

    valid_queries = read_jsonl_ids(queries_path)
    valid_docs = read_jsonl_ids(docs_path)
    qrels, read_summary = read_qrels(
        beir_root=args.beir_root,
        dataset=args.dataset,
        splits=args.qrel_split,
        valid_queries=valid_queries,
        valid_docs=valid_docs,
    )
    if args.max_queries > 0 and len(qrels) > args.max_queries:
        selected = sorted(qrels)[: args.max_queries]
        qrels = {query_id: qrels[query_id] for query_id in selected}
    if not qrels:
        raise ValueError(
            f'no qrels survived materialized-id filtering for {args.dataset}',
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    symlink_or_replace(docs_path, args.output_root / 'documents.jsonl')
    symlink_or_replace(queries_path, args.output_root / 'queries.jsonl')
    (args.output_root / 'quality_qrels.json').write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    summary = {
        **read_summary,
        'beir_root': str(args.beir_root),
        'dataset': args.dataset,
        'materialized_root': str(dataset_root),
        'output_root': str(args.output_root),
        'qrel_splits': list(args.qrel_split),
        'qrels': sum(len(values) for values in qrels.values()),
        'qrels_queries': len(qrels),
        'test_qrels_used_for_training': 'test' in set(args.qrel_split),
    }
    (args.output_root / 'beir_qrels_surface_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
