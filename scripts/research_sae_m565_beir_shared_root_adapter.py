#!/usr/bin/env python3
"""Build a validated BEIR-style shared root for M551 broader gates.

M551 only needs task directories with ``documents.jsonl``, ``queries.jsonl``
and ``quality_qrels.json``.  This adapter creates a symlinked shared root from
an existing BEIR materialization, validates qrel/id coverage, and writes a
small manifest so a later M551 run has an auditable data surface.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any


DEFAULT_SOURCE_ROOT = Path(
    '/home/huoju/leask/data/psql_bm25s_sae_beir15_shared',
)
DEFAULT_OUTPUT_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-m565-m551-beir-shared-root-v1/_shared/tasks',
)
DEFAULT_DATASETS = (
    'arguana,nfcorpus,fiqa,scidocs,scifact,trec-covid,'
    'webis-touche2020,cqadupstack'
)
REQUIRED_FILES = ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Create a validated symlink shared root for M551 BEIR runs.',
    )
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--mode',
        choices=('symlink', 'hardlink'),
        default='symlink',
        help='How to expose source files in the output root.',
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Replace existing generated links/files in the output root.',
    )
    parser.add_argument(
        '--manifest-name',
        default='m565_beir_shared_root_manifest.json',
    )
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def iter_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def inspect_matrix_file(path: Path) -> dict[str, Any]:
    ids: set[str] = set()
    count = 0
    dim = 0
    first_id: str | None = None
    for row in iter_jsonl(path):
        vector = row.get('embedding') or []
        if not isinstance(vector, list) or not vector:
            continue
        row_id = str(row.get('id') or row.get('record_id'))
        if first_id is None:
            first_id = row_id
            dim = len(vector)
        elif len(vector) != dim:
            raise ValueError(f'{path}: inconsistent embedding dims')
        ids.add(row_id)
        count += 1
    if count == 0 or dim <= 0:
        raise ValueError(f'{path}: no embedding rows')
    if len(ids) != count:
        raise ValueError(f'{path}: duplicate ids detected')
    return {
        'count': count,
        'dim': dim,
        'first_id': first_id,
        'ids': ids,
    }


def inspect_qrels(
    path: Path,
    *,
    query_ids: set[str],
    doc_ids: set[str],
) -> dict[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: qrels payload must be a dict')
    covered_queries = 0
    covered_pairs = 0
    raw_pairs = 0
    missing_query_ids = []
    for query_id, rels in payload.items():
        if not isinstance(rels, dict):
            continue
        raw_pairs += len(rels)
        query_id = str(query_id)
        if query_id not in query_ids:
            if len(missing_query_ids) < 5:
                missing_query_ids.append(query_id)
            continue
        present = [
            doc_id
            for doc_id, score in rels.items()
            if str(doc_id) in doc_ids and float(score) > 0.0
        ]
        if present:
            covered_queries += 1
            covered_pairs += len(present)
    if covered_queries == 0 or covered_pairs == 0:
        raise ValueError(
            f'{path}: qrels do not overlap matrix ids; '
            f'missing_query_examples={missing_query_ids}',
        )
    return {
        'covered_pairs': covered_pairs,
        'covered_queries': covered_queries,
        'raw_pairs': raw_pairs,
        'raw_queries': len(payload),
    }


def expose_file(source: Path, target: Path, *, mode: str, force: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if not force:
            if target.is_symlink() and target.resolve() == source.resolve():
                return
            raise FileExistsError(f'{target} already exists; pass --force')
        target.unlink()
    if mode == 'symlink':
        target.symlink_to(source)
    elif mode == 'hardlink':
        os.link(source, target)
    else:
        raise ValueError(f'unknown mode: {mode}')


def validate_dataset(
    source_root: Path,
    output_root: Path,
    dataset: str,
    *,
    mode: str,
    force: bool,
) -> dict[str, Any]:
    source_dir = source_root / dataset
    if not source_dir.is_dir():
        raise FileNotFoundError(f'missing dataset directory: {source_dir}')
    for name in REQUIRED_FILES:
        path = source_dir / name
        if not path.exists():
            raise FileNotFoundError(f'missing required file: {path}')

    docs = inspect_matrix_file(source_dir / 'documents.jsonl')
    queries = inspect_matrix_file(source_dir / 'queries.jsonl')
    if docs['dim'] != queries['dim']:
        raise ValueError(
            f'{dataset}: doc/query dim mismatch '
            f"{docs['dim']} != {queries['dim']}",
        )
    qrels = inspect_qrels(
        source_dir / 'quality_qrels.json',
        query_ids=queries['ids'],
        doc_ids=docs['ids'],
    )

    target_dir = output_root / dataset
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_FILES:
        expose_file(
            source_dir / name,
            target_dir / name,
            mode=mode,
            force=force,
        )

    summary = {
        'dataset': dataset,
        'doc_count': docs['count'],
        'embedding_dim': docs['dim'],
        'first_doc_id': docs['first_id'],
        'first_query_id': queries['first_id'],
        'query_count': queries['count'],
        'qrels': qrels,
        'source_dir': str(source_dir),
        'target_dir': str(target_dir),
    }
    write_json(target_dir / 'm565_dataset_manifest.json', summary)
    return summary


def main() -> None:
    args = parse_args()
    datasets = parse_csv(args.datasets)
    if not datasets:
        raise ValueError('--datasets must not be empty')
    manifest = {
        'config': {
            'datasets': datasets,
            'mode': args.mode,
            'output_root': str(args.output_root),
            'source_root': str(args.source_root),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'datasets': [],
    }
    for dataset in datasets:
        print(f'[m565] validate {dataset}', flush=True)
        manifest['datasets'].append(
            validate_dataset(
                args.source_root,
                args.output_root,
                dataset,
                mode=args.mode,
                force=args.force,
            ),
        )
    manifest['summary'] = {
        'datasets': len(manifest['datasets']),
        'embedding_dims': sorted(
            {int(row['embedding_dim']) for row in manifest['datasets']},
        ),
        'total_docs': sum(int(row['doc_count']) for row in manifest['datasets']),
        'total_queries': sum(
            int(row['query_count']) for row in manifest['datasets']
        ),
        'total_qrel_queries': sum(
            int(row['qrels']['covered_queries'])
            for row in manifest['datasets']
        ),
    }
    write_json(args.output_root.parent / args.manifest_name, manifest)
    print(
        '[m565] wrote '
        f'{args.output_root.parent / args.manifest_name}',
        flush=True,
    )


if __name__ == '__main__':
    main()
