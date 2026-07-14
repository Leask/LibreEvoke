#!/usr/bin/env python3
"""Compact an M1917 source without changing the encoded text surface."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_m1520_ursi_codebook import TextRow, iter_text_rows  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--baseline-surface', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return {
        'path': str(path.resolve()),
        'sha256': digest.hexdigest(),
        'size': path.stat().st_size,
    }


def write_compact_rows(path: Path, rows: Iterable[TextRow]) -> int:
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    {'id': row.row_id, 'metadata': {}, 'text': row.text},
                    ensure_ascii=False,
                    separators=(',', ':'),
                )
            )
            handle.write('\n')
            count += 1
    return count


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    manifest_path = args.baseline_surface / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('dataset') != args.dataset:
        raise ValueError('baseline dataset mismatch')
    source_documents = Path(manifest['source_documents']['path'])
    source_queries = Path(manifest['source_queries']['path'])
    source_qrels = Path(manifest['source_qrels']['path'])
    args.output_dir.mkdir(parents=True)
    documents = args.output_dir / 'documents.jsonl'
    queries = args.output_dir / 'queries.jsonl'
    qrels = args.output_dir / 'quality_qrels.json'
    document_count = write_compact_rows(
        documents,
        iter_text_rows(source_documents, allow_empty=True),
    )
    query_count = write_compact_rows(queries, iter_text_rows(source_queries))
    shutil.copy2(source_qrels, qrels)
    payload = {
        'schema': 'm1918_exact_baseline_source_v1',
        'dataset': args.dataset,
        'document_count': document_count,
        'query_count': query_count,
        'source': {
            'documents': file_signature(source_documents),
            'queries': file_signature(source_queries),
            'qrels': file_signature(source_qrels),
        },
        'compact': {
            'documents': file_signature(documents),
            'queries': file_signature(queries),
            'qrels': file_signature(qrels),
        },
    }
    (args.output_dir / 'manifest.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return payload


def main() -> int:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
