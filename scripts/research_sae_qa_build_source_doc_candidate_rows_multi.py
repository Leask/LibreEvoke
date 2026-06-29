#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from research_sae_qa_build_source_doc_candidate_rows import (
    build_rows,
    compact_jsonl_by_id,
    load_qrels,
    positive_doc_ids,
    read_jsonl,
    sample_query_ids,
    utc_now,
    write_json,
    write_jsonl,
    write_marker,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build source-doc candidate roots for multiple datasets while '
            'scanning each dataset documents.jsonl only once for train/dev.'
        ),
    )
    parser.add_argument('--safe-root', type=Path, required=True)
    parser.add_argument('--output-base', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--splits', nargs='+', default=['train', 'dev'])
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument('--source-family-prefix', default='qa_m2_source_doc')
    parser.add_argument(
        '--row-category',
        default='synthetic_source_doc_infamily_negatives',
    )
    parser.add_argument('--fallback-document-negatives', action='store_true')
    parser.add_argument('--progress-every', type=int, default=500000)
    return parser.parse_args()


def compact_documents_once(
    *,
    source_path: Path,
    outputs: dict[str, Path],
    wanted_by_split: dict[str, set[str]],
    progress_label: str,
    progress_every: int,
) -> tuple[dict[str, int], int]:
    remaining = {
        split: set(wanted)
        for split, wanted in wanted_by_split.items()
    }
    handles = {
        split: path.open('w', encoding='utf-8')
        for split, path in outputs.items()
    }
    written = {split: 0 for split in outputs}
    scanned = 0
    try:
        for row in read_jsonl(source_path):
            scanned += 1
            row_id = str(row['id'])
            matched = False
            for split, ids in remaining.items():
                if row_id not in ids:
                    continue
                handles[split].write(json.dumps(row, sort_keys=True) + '\n')
                ids.remove(row_id)
                written[split] += 1
                matched = True
            if all(not ids for ids in remaining.values()):
                break
            if progress_every > 0 and scanned % progress_every == 0:
                missing = sum(len(ids) for ids in remaining.values())
                print(
                    f'[{progress_label}] scanned_docs={scanned} '
                    f'missing_doc_rows={missing}',
                    flush=True,
                )
    finally:
        for handle in handles.values():
            handle.close()

    missing_total = sum(len(ids) for ids in remaining.values())
    if missing_total:
        samples = {
            split: sorted(ids)[:5]
            for split, ids in remaining.items()
            if ids
        }
        raise ValueError(
            f'{progress_label}: missing {missing_total} document ids; '
            f'samples={samples}',
        )
    return written, scanned


def write_filtered_qrels(
    *,
    output_path: Path,
    selected_qrels: dict[str, dict[str, float]],
    used_query_ids: set[str],
    used_doc_ids: set[str],
) -> int:
    filtered = {
        query_id: {
            doc_id: score
            for doc_id, score in values.items()
            if doc_id in used_doc_ids
        }
        for query_id, values in selected_qrels.items()
        if query_id in used_query_ids
    }
    write_json(output_path, filtered)
    return sum(len(values) for values in filtered.values())


def source_doc_negative_pool(split_roots: list[Path]) -> set[str]:
    negative_ids: set[str] = set()
    for root in split_roots:
        negative_ids.update(positive_doc_ids(load_qrels(root / 'quality_qrels.json')))
    return negative_ids


def add_document_fallback_ids(
    *,
    documents_path: Path,
    negative_ids: set[str],
    candidate_k: int,
) -> int:
    if len(negative_ids) >= candidate_k:
        return 0
    before = len(negative_ids)
    for doc in read_jsonl(documents_path):
        negative_ids.add(str(doc['id']))
    return len(negative_ids) - before


def build_dataset(args: argparse.Namespace, dataset: str) -> dict[str, Any]:
    split_roots = [
        args.safe_root / 'splits' / dataset / split
        for split in args.splits
    ]
    documents_path = split_roots[0] / 'documents.jsonl'
    negative_ids = source_doc_negative_pool(split_roots)
    fallback_document_negative_docs = 0
    if args.fallback_document_negatives:
        fallback_document_negative_docs = add_document_fallback_ids(
            documents_path=documents_path,
            negative_ids=negative_ids,
            candidate_k=int(args.candidate_k),
        )
    negative_pool = sorted(negative_ids)

    by_split: dict[str, dict[str, Any]] = {}
    doc_ids_by_split: dict[str, set[str]] = {}
    doc_outputs: dict[str, Path] = {}
    for split in args.splits:
        split_root = args.safe_root / 'splits' / dataset / split
        output_root = args.output_base / dataset / split
        output_root.mkdir(parents=True, exist_ok=True)
        split_qrels = load_qrels(split_root / 'quality_qrels.json')
        selected_query_ids = sample_query_ids(
            sorted(split_qrels),
            limit=int(args.max_rows),
            seed=int(args.seed) + 13,
        )
        selected_qrels = {
            query_id: split_qrels[query_id]
            for query_id in selected_query_ids
        }
        source_family = f'{args.source_family_prefix}:{dataset}:{split}'
        rows, row_stats = build_rows(
            qrels=selected_qrels,
            query_ids=selected_query_ids,
            negative_pool=negative_pool,
            candidate_k=int(args.candidate_k),
            dataset=dataset,
            split=split,
            source_family=source_family,
            row_category=str(args.row_category),
            seed=int(args.seed) + 29,
        )
        if not rows:
            raise ValueError(
                f'{dataset}/{split}: no candidate rows built; stats={row_stats}',
            )
        write_jsonl(output_root / 'candidate_rows.jsonl', rows)
        used_query_ids = {str(row['query_id']) for row in rows}
        used_doc_ids = {
            str(doc_id)
            for row in rows
            for doc_id in row.get('candidate_doc_ids', ())
        }
        query_count, query_scanned = compact_jsonl_by_id(
            source_path=split_root / 'queries.jsonl',
            output_path=output_root / 'queries.jsonl',
            wanted_ids=used_query_ids,
        )
        qrel_pairs = write_filtered_qrels(
            output_path=output_root / 'quality_qrels.json',
            selected_qrels=selected_qrels,
            used_query_ids=used_query_ids,
            used_doc_ids=used_doc_ids,
        )
        write_marker(
            output_root / 'TRAINING_DATA_DO_NOT_DELETE.md',
            dataset=dataset,
            split=split,
            output_root=output_root,
        )
        by_split[split] = {
            'output_root': str(output_root),
            'qrel_pairs': qrel_pairs,
            'queries': query_count,
            'query_source_rows_scanned': query_scanned,
            'raw_split_queries': len(split_qrels),
            'rows': len(rows),
            'selected_queries': len(selected_query_ids),
            'source_family': source_family,
            **row_stats,
        }
        doc_ids_by_split[split] = used_doc_ids
        doc_outputs[split] = output_root / 'documents.jsonl'

    doc_written, doc_scanned = compact_documents_once(
        source_path=documents_path,
        outputs=doc_outputs,
        wanted_by_split=doc_ids_by_split,
        progress_label=dataset,
        progress_every=int(args.progress_every),
    )

    for split in args.splits:
        output_root = Path(by_split[split]['output_root'])
        summary = {
            'candidate_k': int(args.candidate_k),
            'dataset': dataset,
            'doc_embeddings': doc_written[split],
            'doc_source_rows_scanned': doc_scanned,
            'fallback_document_negative_docs': fallback_document_negative_docs,
            'fallback_document_negatives': bool(args.fallback_document_negatives),
            'generated_at': utc_now(),
            'negative_pool_docs': len(negative_pool),
            'negative_roots': [str(root) for root in split_roots],
            'row_category': str(args.row_category),
            'seed': int(args.seed),
            'split': split,
            **by_split[split],
        }
        write_json(output_root / 'source_doc_candidate_rows_summary.json', summary)
        write_json(output_root / 'm130_candidate_rows_summary.json', summary)
        print(json.dumps(summary, sort_keys=True), flush=True)

    return {
        'dataset': dataset,
        'doc_source_rows_scanned': doc_scanned,
        'fallback_document_negative_docs': fallback_document_negative_docs,
        'negative_pool_docs': len(negative_pool),
        'splits': by_split,
    }


def main() -> int:
    args = parse_args()
    if int(args.candidate_k) <= 1:
        raise ValueError('--candidate-k must be > 1')
    args.output_base.mkdir(parents=True, exist_ok=True)
    summary = {
        'candidate_k': int(args.candidate_k),
        'datasets': {},
        'generated_at': utc_now(),
        'output_base': str(args.output_base),
        'safe_root': str(args.safe_root),
        'splits': list(args.splits),
    }
    for dataset in args.datasets:
        print(f'[source-doc-multi] dataset={dataset} start', flush=True)
        summary['datasets'][dataset] = build_dataset(args, dataset)
        print(f'[source-doc-multi] dataset={dataset} done', flush=True)
    write_json(args.output_base / 'source_doc_candidate_rows_multi_summary.json', summary)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
