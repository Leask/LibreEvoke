#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m52/data-manifest'
DEFAULT_BEIR_SHARED_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_beir15_shared'
)
DEFAULT_BEIR_OFFICIAL_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_dataset_cache' / 'beir_official'
)
DEFAULT_M39_TRAIN_ROOT = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m39_train_merged'
    / 'm39-broad-plus-nfcorpus-expanded'
)
DEFAULT_REAL_CORPUS_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_real_m20_pilot'
)

FULL15_DATASETS = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]
M39_TRAIN_DATASETS = [
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'quora',
    'scifact',
    'm39-trec-covid-broad-neighborhood',
]
PRIMARY_STAGE_A_SOURCES = [
    {
        'source': 'wikipedia',
        'share': 0.25,
        'target_units_smoke': 25_000,
        'target_units_medium': 250_000,
        'target_units_large': 750_000,
        'local_status': 'download_or_stream_required',
        'role': 'neutral encyclopedic language and entities',
    },
    {
        'source': 'arxiv',
        'share': 0.25,
        'target_units_smoke': 25_000,
        'target_units_medium': 250_000,
        'target_units_large': 750_000,
        'local_status': 'available_as_real_corpus_pilot_plus_db_dump_needed',
        'role': 'scientific and technical discourse',
    },
    {
        'source': 'pubmed',
        'share': 0.25,
        'target_units_smoke': 25_000,
        'target_units_medium': 250_000,
        'target_units_large': 750_000,
        'local_status': 'available_as_real_corpus_pilot_plus_db_dump_needed',
        'role': 'biomedical language and evidence-heavy abstracts',
    },
    {
        'source': 'beir15_non_heldout_corpus',
        'share': 0.25,
        'target_units_smoke': 25_000,
        'target_units_medium': 250_000,
        'target_units_large': 750_000,
        'local_status': 'available_locally',
        'role': 'retrieval-domain variety without heldout query labels',
    },
]
SUPERVISED_SOURCES = [
    {
        'source': 'beir15',
        'status': 'partially_available_locally',
        'use': 'official train/dev where available; existing full15 as regression',
    },
    {
        'source': 'msmarco_passage',
        'status': 'local_partial_cache_or_download_required',
        'use': 'web passage ranking and hard negatives',
    },
    {
        'source': 'trec_deep_learning',
        'status': 'download_required',
        'use': 'high-quality judged labels over MS MARCO style queries',
    },
    {
        'source': 'natural_questions_retrieval',
        'status': 'download_required',
        'use': 'Wikipedia QA retrieval supervision',
    },
    {
        'source': 'lotte',
        'status': 'download_required',
        'use': 'long-tail topic retrieval robustness',
    },
    {
        'source': 'trec_covid_cord19',
        'status': 'eval_available_locally_train_folds_needed',
        'use': 'biomedical broad-query relevance via folds or heldout splits',
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Create the M52 data and training-source manifest.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--beir-shared-root', type=Path, default=DEFAULT_BEIR_SHARED_ROOT)
    parser.add_argument(
        '--beir-official-root',
        type=Path,
        default=DEFAULT_BEIR_OFFICIAL_ROOT,
    )
    parser.add_argument('--m39-train-root', type=Path, default=DEFAULT_M39_TRAIN_ROOT)
    parser.add_argument('--real-corpus-root', type=Path, default=DEFAULT_REAL_CORPUS_ROOT)
    return parser.parse_args()


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open('r', encoding='utf-8') as handle:
        return sum(1 for line in handle if line.strip())


def quality_qrel_counts(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    payload = json.loads(path.read_text(encoding='utf-8'))
    return len(payload), sum(len(row) for row in payload.values())


def dataset_counts(root: Path, dataset: str) -> dict[str, Any]:
    source = root / dataset
    qrel_queries, qrel_pairs = quality_qrel_counts(source / 'quality_qrels.json')
    return {
        'dataset': dataset,
        'exists': source.exists(),
        'documents': count_jsonl(source / 'documents.jsonl'),
        'queries': count_jsonl(source / 'queries.jsonl'),
        'qrels_jsonl': count_jsonl(source / 'qrels.jsonl'),
        'qrel_queries': qrel_queries,
        'qrel_pairs': qrel_pairs,
        'path': str(source),
    }


def real_corpus_counts(root: Path) -> list[dict[str, Any]]:
    rows = []
    if not root.exists():
        return rows
    for child in sorted(path for path in root.iterdir() if path.is_dir()):
        rows.append(
            {
                'source': child.name,
                'documents': count_jsonl(child / 'documents.jsonl'),
                'queries': count_jsonl(child / 'queries.jsonl'),
                'qrel_queries': quality_qrel_counts(
                    child / 'quality_qrels.json',
                )[0],
                'qrel_pairs': quality_qrel_counts(
                    child / 'quality_qrels.json',
                )[1],
                'path': str(child),
            }
        )
    return rows


def beir_split_table(
    *,
    train_root: Path,
    eval_root: Path,
) -> list[dict[str, Any]]:
    names = sorted(set(FULL15_DATASETS) | set(M39_TRAIN_DATASETS))
    rows = []
    for dataset in names:
        train = dataset_counts(train_root, dataset)
        eval_row = dataset_counts(eval_root, dataset)
        train_queries = train['queries']
        eval_queries = eval_row['queries']
        train_qrels = train['qrel_pairs']
        eval_qrels = eval_row['qrel_pairs']
        rows.append(
            {
                'dataset': dataset,
                'train_queries': train_queries,
                'eval_queries': eval_queries,
                'train_query_share': (
                    train_queries / (train_queries + eval_queries)
                    if train_queries + eval_queries > 0
                    else 0.0
                ),
                'train_qrel_pairs': train_qrels,
                'eval_qrel_pairs': eval_qrels,
                'train_qrel_share': (
                    train_qrels / (train_qrels + eval_qrels)
                    if train_qrels + eval_qrels > 0
                    else 0.0
                ),
            }
        )
    return rows


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M52 Data Manifest',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        '',
        '## Stage A Corpus Mix',
        '',
        '| Source | Share | Smoke units | Medium units | Large units | Local status |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for source in payload['stage_a_sources']:
        lines.append(
            f"| `{source['source']}` | {source['share']:.2f} | "
            f"{source['target_units_smoke']:,} | "
            f"{source['target_units_medium']:,} | "
            f"{source['target_units_large']:,} | "
            f"{source['local_status']} |"
        )
    lines.extend(
        [
            '',
            '## Supervised Sources',
            '',
            '| Source | Status | Use |',
            '| --- | --- | --- |',
        ]
    )
    for source in payload['supervised_sources']:
        lines.append(
            f"| `{source['source']}` | {source['status']} | {source['use']} |"
        )
    lines.extend(
        [
            '',
            '## Current BEIR/M39 Train-Eval Split',
            '',
            '| Dataset | Train q | Eval q | Train q % | Train qrels | Eval qrels | Train qrel % |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in payload['current_beir_split']:
        lines.append(
            f"| `{row['dataset']}` | {row['train_queries']:,} | "
            f"{row['eval_queries']:,} | "
            f"{100.0 * row['train_query_share']:.1f}% | "
            f"{row['train_qrel_pairs']:,} | "
            f"{row['eval_qrel_pairs']:,} | "
            f"{100.0 * row['train_qrel_share']:.1f}% |"
        )
    lines.extend(
        [
            '',
            '## Available Real Corpus Roots',
            '',
            '| Source | Docs | Queries | Qrel pairs | Path |',
            '| --- | ---: | ---: | ---: | --- |',
        ]
    )
    for row in payload['real_corpus_counts']:
        lines.append(
            f"| `{row['source']}` | {row['documents']:,} | "
            f"{row['queries']:,} | {row['qrel_pairs']:,} | "
            f"`{row['path']}` |"
        )
    lines.extend(
        [
            '',
            '## Immediate Execution',
            '',
            '1. Copy the compact existing BEIR/shared artifacts to `xiaoni`.',
            '2. Build M52A-smoke shards with equal source quotas.',
            '3. Materialize Snowflake-SAE teacher atoms for the smoke shards.',
            '4. Train a teacher-imitation smoke checkpoint.',
            '5. Scale only after teacher-fidelity metrics improve.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'paths': {
            'beir_shared_root': str(args.beir_shared_root),
            'beir_official_root': str(args.beir_official_root),
            'm39_train_root': str(args.m39_train_root),
            'real_corpus_root': str(args.real_corpus_root),
        },
        'stage_a_sources': PRIMARY_STAGE_A_SOURCES,
        'supervised_sources': SUPERVISED_SOURCES,
        'current_beir_split': beir_split_table(
            train_root=args.m39_train_root,
            eval_root=args.beir_shared_root,
        ),
        'beir_shared_counts': [
            dataset_counts(args.beir_shared_root, dataset)
            for dataset in FULL15_DATASETS
        ],
        'm39_train_counts': [
            dataset_counts(args.m39_train_root, dataset)
            for dataset in M39_TRAIN_DATASETS
        ],
        'real_corpus_counts': real_corpus_counts(args.real_corpus_root),
    }
    write_json(args.output_dir / 'm52_data_manifest.json', payload)
    render_markdown(payload, args.output_dir / 'm52_data_manifest.md')
    print(f'wrote M52 data manifest -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
