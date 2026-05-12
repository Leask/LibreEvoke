#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    read_json,
    write_embedding_records,
    write_latent_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a smoke test for the block-max SQL sidecar.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--keep-output', action='store_true')
    return parser.parse_args()


def make_records(base: Path) -> tuple[Path, Path, Path, Path, Path]:
    documents = [
        EmbeddingRecord(
            record_id='doc-a1',
            text='alpha graph retrieval',
            embedding=[1.0, 0.0],
            metadata={},
        ),
        EmbeddingRecord(
            record_id='doc-a2',
            text='alpha sparse memory',
            embedding=[0.9, 0.1],
            metadata={},
        ),
        EmbeddingRecord(
            record_id='doc-b1',
            text='beta vector search',
            embedding=[0.0, 1.0],
            metadata={},
        ),
        EmbeddingRecord(
            record_id='doc-b2',
            text='beta block max',
            embedding=[0.1, 0.9],
            metadata={},
        ),
        EmbeddingRecord(
            record_id='doc-c1',
            text='gamma policy memory',
            embedding=[0.5, 0.5],
            metadata={},
        ),
        EmbeddingRecord(
            record_id='doc-c2',
            text='gamma latent pruning',
            embedding=[0.4, 0.6],
            metadata={},
        ),
    ]
    queries = [
        EmbeddingRecord(
            record_id='query-alpha',
            text='alpha retrieval',
            embedding=[1.0, 0.0],
            relevant_ids=['doc-a1', 'doc-a2'],
            metadata={},
        ),
        EmbeddingRecord(
            record_id='query-beta',
            text='beta search',
            embedding=[0.0, 1.0],
            relevant_ids=['doc-b1', 'doc-b2'],
            metadata={},
        ),
        EmbeddingRecord(
            record_id='query-gamma',
            text='gamma memory',
            embedding=[0.5, 0.5],
            relevant_ids=['doc-c1', 'doc-c2'],
            metadata={},
        ),
    ]
    doc_latents = [
        LatentRecord('doc-a1', [1, 10], [1.0, 0.2], 1.0, {}),
        LatentRecord('doc-a2', [1, 11], [0.8, 0.3], 1.0, {}),
        LatentRecord('doc-b1', [2, 10], [1.0, 0.1], 1.0, {}),
        LatentRecord('doc-b2', [2, 12], [0.9, 0.2], 1.0, {}),
        LatentRecord('doc-c1', [3, 11], [1.0, 0.2], 1.0, {}),
        LatentRecord('doc-c2', [3, 12], [0.7, 0.5], 1.0, {}),
    ]
    query_latents = [
        LatentRecord('query-alpha', [1, 10], [1.0, 0.2], 1.0, {}),
        LatentRecord('query-beta', [2, 10], [1.0, 0.1], 1.0, {}),
        LatentRecord('query-gamma', [3, 12], [1.0, 0.2], 1.0, {}),
    ]

    documents_path = base / 'documents.jsonl'
    queries_path = base / 'queries.jsonl'
    doc_latents_path = base / 'doc_latents.jsonl'
    query_latents_path = base / 'query_latents.jsonl'
    output_dir = base / 'output'
    write_embedding_records(documents_path, documents)
    write_embedding_records(queries_path, queries)
    write_latent_records(doc_latents_path, doc_latents)
    write_latent_records(query_latents_path, query_latents)
    return (
        documents_path,
        queries_path,
        doc_latents_path,
        query_latents_path,
        output_dir,
    )


def run_smoke(base: Path, dsn: str) -> None:
    (
        documents_path,
        queries_path,
        doc_latents_path,
        query_latents_path,
        output_dir,
    ) = make_records(base)
    script = Path(__file__).with_name('research_sae_block_max_sql_sidecar.py')
    subprocess.run(
        [
            sys.executable,
            str(script),
            '--dsn',
            dsn,
            '--schema',
            'sae_research_block_max_smoke',
            '--run-id',
            'smoke',
            '--documents',
            str(documents_path),
            '--queries',
            str(queries_path),
            '--doc-latents',
            str(doc_latents_path),
            '--query-latents',
            str(query_latents_path),
            '--output-dir',
            str(output_dir),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            '3',
            '--layout',
            'sae_tree',
            '--block-size',
            '2',
            '--reset',
        ],
        check=True,
    )
    metrics = read_json(
        output_dir / 'block_max_sql_sidecar_metrics.json'
    )
    summary = metrics['summary']
    if summary['sql_exact_matches'] != summary['queries']:
        raise SystemExit(f'SQL parity failed: {summary}')
    if summary['python_exact_matches'] != summary['queries']:
        raise SystemExit(f'Python parity failed: {summary}')
    if summary['mean_opened_blocks'] <= 0.0:
        raise SystemExit(f'Expected opened blocks: {summary}')
    print('block-max SQL sidecar smoke passed')


def main() -> int:
    args = parse_args()
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_block_max_sql_'))
        print(f'keeping smoke output in {base}')
        run_smoke(base, args.dsn)
        return 0
    with tempfile.TemporaryDirectory(prefix='sae_block_max_sql_') as tmp:
        run_smoke(Path(tmp), args.dsn)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
