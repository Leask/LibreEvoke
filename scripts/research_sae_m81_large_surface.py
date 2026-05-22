#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json, write_jsonl
from research_sae_m80_neutral_corpus import (
    DEFAULT_BEIR_DATASETS,
    DEFAULT_M39_DATASETS,
    read_representation_dataset,
    read_supervised_dataset,
)


TMP_ROOT = Path('/Volumes/Betty/Tmp')
DEFAULT_OUTPUT_DIR = TMP_ROOT / 'psql_bm25s_sae_m81' / 'large-stage-a-v0'
DEFAULT_BEIR_ROOT = TMP_ROOT / 'psql_bm25s_sae_beir15_shared'
DEFAULT_M39_ROOT = (
    TMP_ROOT
    / 'psql_bm25s_sae_m60_sources'
    / 'm39-broad-plus-nfcorpus-expanded'
)
DEFAULT_M60_ROOT = (
    TMP_ROOT
    / 'psql_bm25s_sae_m60_splits'
    / 'm32-train-20k-q300'
)
DEFAULT_M52_ROOT = (
    TMP_ROOT
    / 'psql_bm25s_sae_m52'
    / 'stage_a'
    / 'm52f-balanced-wiki-1m'
    / 'm52-stage-a-balanced'
)
DEFAULT_M60_DATASETS = ['msmarco']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the M81 large Stage-A corpus surface.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--beir-root', type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument('--m39-root', type=Path, default=DEFAULT_M39_ROOT)
    parser.add_argument('--m60-root', type=Path, default=DEFAULT_M60_ROOT)
    parser.add_argument('--m52-root', type=Path, default=DEFAULT_M52_ROOT)
    parser.add_argument('--beir-datasets', nargs='+', default=DEFAULT_BEIR_DATASETS)
    parser.add_argument('--m39-datasets', nargs='+', default=DEFAULT_M39_DATASETS)
    parser.add_argument('--m60-datasets', nargs='+', default=DEFAULT_M60_DATASETS)
    parser.add_argument('--max-docs-per-beir-dataset', type=int, default=0)
    parser.add_argument('--max-queries-per-beir-dataset', type=int, default=0)
    parser.add_argument('--max-docs-per-m39-dataset', type=int, default=0)
    parser.add_argument('--max-queries-per-m39-dataset', type=int, default=0)
    parser.add_argument('--max-docs-per-m60-dataset', type=int, default=20_000)
    parser.add_argument('--max-queries-per-m60-dataset', type=int, default=300)
    parser.add_argument('--max-m52-docs', type=int, default=200_000)
    parser.add_argument('--max-m52-queries', type=int, default=50_000)
    parser.add_argument('--candidate-k', type=int, default=128)
    parser.add_argument('--dense-negative-k', type=int, default=48)
    parser.add_argument('--bm25-negative-k', type=int, default=48)
    parser.add_argument('--random-negative-k', type=int, default=32)
    parser.add_argument('--min-text-chars', type=int, default=40)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--seed', type=int, default=81)
    return parser.parse_args()


def append_supervised_group(
    *,
    root: Path,
    datasets: list[str],
    source_prefix: str,
    source_family: str,
    max_docs: int,
    max_queries: int,
    args: argparse.Namespace,
    documents: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    source_stats: list[dict[str, Any]],
) -> None:
    if not root.exists():
        source_stats.append(
            {
                'source': source_prefix,
                'source_family': source_family,
                'documents': 0,
                'queries': 0,
                'candidate_queries': 0,
                'skipped_queries': 0,
                'skipped_reason': 'missing_supervised_root',
                'path': str(root),
            }
        )
        return

    for dataset in datasets:
        dataset_dir = root / dataset
        if not dataset_dir.exists():
            source_stats.append(
                {
                    'source': f'{source_prefix}:{dataset}',
                    'source_family': source_family,
                    'documents': 0,
                    'queries': 0,
                    'candidate_queries': 0,
                    'skipped_queries': 0,
                    'skipped_reason': 'missing_supervised_dataset',
                    'path': str(dataset_dir),
                }
            )
            continue
        docs, qs, cands, stats = read_supervised_dataset(
            root=root,
            dataset=dataset,
            source_prefix=source_prefix,
            source_family=source_family,
            max_docs=max_docs,
            max_queries=max_queries,
            args=args,
        )
        documents.extend(docs)
        queries.extend(qs)
        candidates.extend(cands)
        source_stats.append(stats)


def build(args: argparse.Namespace) -> dict[str, Any]:
    ensure_dir(args.output_dir)
    documents: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    source_stats: list[dict[str, Any]] = []

    append_supervised_group(
        root=args.beir_root,
        datasets=args.beir_datasets,
        source_prefix='beir15',
        source_family='beir15_current_eval_surface',
        max_docs=args.max_docs_per_beir_dataset,
        max_queries=args.max_queries_per_beir_dataset,
        args=args,
        documents=documents,
        queries=queries,
        candidates=candidates,
        source_stats=source_stats,
    )
    append_supervised_group(
        root=args.m39_root,
        datasets=args.m39_datasets,
        source_prefix='m39',
        source_family='broad_generated_query_surface',
        max_docs=args.max_docs_per_m39_dataset,
        max_queries=args.max_queries_per_m39_dataset,
        args=args,
        documents=documents,
        queries=queries,
        candidates=candidates,
        source_stats=source_stats,
    )
    append_supervised_group(
        root=args.m60_root,
        datasets=args.m60_datasets,
        source_prefix='m60',
        source_family='large_supervised_split_surface',
        max_docs=args.max_docs_per_m60_dataset,
        max_queries=args.max_queries_per_m60_dataset,
        args=args,
        documents=documents,
        queries=queries,
        candidates=candidates,
        source_stats=source_stats,
    )

    if args.m52_root.exists():
        docs, qs, stats = read_representation_dataset(
            path=args.m52_root,
            source='m52:balanced-stage-a',
            source_family='neutral_representation_mix',
            max_docs=args.max_m52_docs,
            max_queries=args.max_m52_queries,
            group_method='synthetic_neutral',
            args=args,
        )
        documents.extend(docs)
        queries.extend(qs)
        source_stats.append(stats)
    else:
        source_stats.append(
            {
                'source': 'm52:balanced-stage-a',
                'source_family': 'neutral_representation_mix',
                'documents': 0,
                'queries': 0,
                'candidate_queries': 0,
                'skipped_queries': 0,
                'quality_claim_allowed': False,
                'skipped_reason': 'missing_representation_root',
                'path': str(args.m52_root),
            }
        )

    write_jsonl(args.output_dir / 'documents.jsonl', documents)
    write_jsonl(args.output_dir / 'queries.jsonl', queries)
    write_jsonl(args.output_dir / 'candidate_rows.jsonl', candidates)

    manifest = {
        'status': 'm81_large_stage_a_surface',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'output_dir': str(args.output_dir),
        'documents': len(documents),
        'queries': len(queries),
        'candidate_rows': len(candidates),
        'splits': {
            split: sum(1 for row in documents if row['split'] == split)
            for split in ['train', 'validation', 'holdout']
        },
        'source_stats': source_stats,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'quality_claim_policy': {
            'supervised_candidates': 'candidate-set training/evaluation only',
            'm52_representation': 'representation and sparse preservation only',
            'real_corpus': 'not included in M81-A0 unless explicitly added',
        },
    }
    write_json(args.output_dir / 'manifest.json', manifest)
    return manifest


def render_summary(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        '# M81 Large Stage-A Surface Summary',
        '',
        f"- `created_at`: `{manifest['created_at']}`",
        f"- `output_dir`: `{manifest['output_dir']}`",
        f"- `documents`: `{manifest['documents']}`",
        f"- `queries`: `{manifest['queries']}`",
        f"- `candidate_rows`: `{manifest['candidate_rows']}`",
        '',
        '| Source | Family | Docs | Queries | Candidate rows | Status |',
        '| --- | --- | ---: | ---: | ---: | --- |',
    ]
    for row in manifest['source_stats']:
        lines.append(
            f"| `{row.get('source')}` | `{row.get('source_family')}` | "
            f"{int(row.get('documents') or 0)} | "
            f"{int(row.get('queries') or 0)} | "
            f"{int(row.get('candidate_queries') or 0)} | "
            f"`{row.get('skipped_reason', 'ok')}` |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    manifest = build(args)
    render_summary(args.output_dir / 'summary.md', manifest)
    print(f'wrote M81 large surface -> {args.output_dir}')
    print(
        f"documents={manifest['documents']} "
        f"queries={manifest['queries']} "
        f"candidate_rows={manifest['candidate_rows']}"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
