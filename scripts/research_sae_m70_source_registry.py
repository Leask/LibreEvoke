#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = Path('/Volumes/Betty/Tmp')
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m70/source-registry'


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    role: str
    family: str
    root: Path
    quality_claim_allowed: bool
    split_policy: str
    notes: str


DEFAULT_SOURCES = [
    SourceSpec(
        source_id='beir15_current_eval',
        role='eval',
        family='beir15',
        root=TMP_ROOT / 'psql_bm25s_sae_beir15_shared',
        quality_claim_allowed=True,
        split_policy='current full15 regression, no training labels',
        notes='Anchor regression surface from prior SAE milestones.',
    ),
    SourceSpec(
        source_id='m32_official_train_dev',
        role='train',
        family='beir_official',
        root=TMP_ROOT / 'psql_bm25s_sae_m32_teacher' / 'm32-train-20k-q300',
        quality_claim_allowed=True,
        split_policy='official train/dev only where available',
        notes='Clean official BEIR train/dev artifact used by M32.',
    ),
    SourceSpec(
        source_id='m39_broad_plus_nfcorpus',
        role='train',
        family='broad_generated',
        root=TMP_ROOT / 'psql_bm25s_sae_m39_train_merged'
        / 'm39-broad-plus-nfcorpus-expanded',
        quality_claim_allowed=True,
        split_policy='generated and expanded training source, eval excluded',
        notes='Broad query generator plus expanded nfcorpus training source.',
    ),
    SourceSpec(
        source_id='m60_official_msmarco_train',
        role='train',
        family='web_passage',
        root=TMP_ROOT / 'psql_bm25s_sae_m60_splits'
        / 'm32-train-20k-q300',
        quality_claim_allowed=True,
        split_policy='official train/dev or source-specific query fold',
        notes='M60 source-expanded MS MARCO slim train source.',
    ),
    SourceSpec(
        source_id='m20_real_corpus_efficiency',
        role='representation',
        family='commons_proxy',
        root=TMP_ROOT / 'psql_bm25s_sae_real_m20_pilot',
        quality_claim_allowed=False,
        split_policy='efficiency and distribution only, no quality claim',
        notes='Real arXiv/PubMed/policy proxy corpus for fanout/cost signals.',
    ),
]

PLANNED_SOURCES = [
    {
        'source_id': 'wikipedia_passages',
        'role': 'representation',
        'family': 'general_web_encyclopedic',
        'status': 'planned',
        'quality_claim_allowed': False,
        'target_units': '1M-5M passages',
        'notes': 'Broad semantic pretraining; no quality claim by itself.',
    },
    {
        'source_id': 'arxiv_pubmed_commons_large',
        'role': 'representation',
        'family': 'scientific_biomedical_target_proxy',
        'status': 'planned',
        'quality_claim_allowed': False,
        'target_units': '1M-4M passages',
        'notes': 'Representation, atom DF, and fanout distribution training.',
    },
    {
        'source_id': 'trec_deep_learning',
        'role': 'train_eval',
        'family': 'web_high_quality',
        'status': 'planned',
        'quality_claim_allowed': True,
        'target_units': 'all available judged years',
        'notes': 'High-quality judged labels for ranking calibration.',
    },
    {
        'source_id': 'natural_questions_retrieval',
        'role': 'train_eval',
        'family': 'qa_wikipedia',
        'status': 'planned',
        'quality_claim_allowed': True,
        'target_units': 'official train/dev/test if available',
        'notes': 'Natural question semantic retrieval supervision.',
    },
    {
        'source_id': 'lotte',
        'role': 'train_eval',
        'family': 'long_tail_domain',
        'status': 'planned',
        'quality_claim_allowed': True,
        'target_units': 'domain holdout splits',
        'notes': 'Long-tail robustness outside BEIR.',
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the M70 source registry and leakage summary.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--include-planned', action='store_true', default=True)
    parser.add_argument('--no-planned', action='store_false', dest='include_planned')
    return parser.parse_args()


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open('r', encoding='utf-8') as handle:
        return sum(1 for line in handle if line.strip())


def load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def qrel_counts(path: Path) -> tuple[int, int]:
    payload = load_json(path)
    if not isinstance(payload, dict):
        return 0, 0
    pair_count = 0
    for values in payload.values():
        if isinstance(values, dict):
            pair_count += len(values)
        else:
            pair_count += len(list(values))
    return len(payload), pair_count


def dataset_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    rows = []
    for item in sorted(root.iterdir(), key=lambda path: path.name):
        if not item.is_dir():
            continue
        if (item / 'documents.jsonl').exists() and (item / 'queries.jsonl').exists():
            rows.append(item)
    return rows


def query_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = row.get('id', row.get('record_id'))
            if row_id is not None:
                ids.add(str(row_id))
    return ids


def scan_source(source: SourceSpec, *, teacher_run: str) -> dict[str, Any]:
    datasets = []
    for path in dataset_dirs(source.root):
        qrel_queries, qrel_pairs = qrel_counts(path / 'quality_qrels.json')
        teacher_dir = path / teacher_run
        datasets.append(
            {
                'dataset': path.name,
                'path': str(path),
                'documents': count_jsonl(path / 'documents.jsonl'),
                'queries': count_jsonl(path / 'queries.jsonl'),
                'qrel_queries': qrel_queries,
                'qrel_pairs': qrel_pairs,
                'has_quality_qrels': (path / 'quality_qrels.json').exists(),
                'has_teacher_doc_latents': (teacher_dir / 'doc_latents.jsonl').exists(),
                'has_teacher_query_latents': (
                    teacher_dir / 'query_latents.jsonl'
                ).exists(),
            }
        )
    return {
        **asdict(source),
        'root': str(source.root),
        'status': 'available' if datasets else 'missing_or_empty',
        'datasets': datasets,
        'totals': {
            'datasets': len(datasets),
            'documents': sum(row['documents'] for row in datasets),
            'queries': sum(row['queries'] for row in datasets),
            'qrel_queries': sum(row['qrel_queries'] for row in datasets),
            'qrel_pairs': sum(row['qrel_pairs'] for row in datasets),
            'missing_doc_latents': sum(
                0 if row['has_teacher_doc_latents'] else 1
                for row in datasets
            ),
            'missing_query_latents': sum(
                0 if row['has_teacher_query_latents'] else 1
                for row in datasets
            ),
        },
    }


def leakage_summary(sources: list[dict[str, Any]]) -> dict[str, Any]:
    train_queries: dict[tuple[str, str], list[str]] = defaultdict_list()
    eval_queries: dict[tuple[str, str], list[str]] = defaultdict_list()
    for source in sources:
        if source['status'] != 'available':
            continue
        role = source['role']
        if role not in {'train', 'eval', 'train_eval'}:
            continue
        for dataset in source['datasets']:
            qids = query_ids(Path(dataset['path']) / 'queries.jsonl')
            target = eval_queries if role == 'eval' else train_queries
            for qid in qids:
                target[(dataset['dataset'], qid)].append(source['source_id'])
    overlaps = []
    for key, train_source_ids in train_queries.items():
        eval_source_ids = eval_queries.get(key)
        if not eval_source_ids:
            continue
        overlaps.append(
            {
                'dataset': key[0],
                'query_id': key[1],
                'train_sources': sorted(set(train_source_ids)),
                'eval_sources': sorted(set(eval_source_ids)),
            }
        )
    return {
        'train_query_keys': len(train_queries),
        'eval_query_keys': len(eval_queries),
        'overlap_count': len(overlaps),
        'sample_overlaps': overlaps[:20],
        'status': 'blocked' if overlaps else 'passed',
    }


def defaultdict_list() -> dict[tuple[str, str], list[str]]:
    return defaultdict(list)


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# SAE M70 Source Registry',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `teacher_run`: `{payload['teacher_run']}`",
        f"- `leakage_status`: `{payload['leakage']['status']}`",
        f"- `leakage_overlap_count`: `{payload['leakage']['overlap_count']}`",
        '',
        '## Available Source Totals',
        '',
        '| Source | Role | Family | Status | Datasets | Docs | Queries | Qrel pairs | Missing doc latents | Missing query latents |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in payload['sources']:
        totals = source['totals']
        lines.append(
            f"| `{source['source_id']}` | `{source['role']}` | "
            f"`{source['family']}` | `{source['status']}` | "
            f"{totals['datasets']} | {totals['documents']} | "
            f"{totals['queries']} | {totals['qrel_pairs']} | "
            f"{totals['missing_doc_latents']} | "
            f"{totals['missing_query_latents']} |"
        )
    if payload['planned_sources']:
        lines.extend(
            [
                '',
                '## Planned Sources',
                '',
                '| Source | Role | Family | Quality claim | Target |',
                '| --- | --- | --- | --- | --- |',
            ]
        )
        for source in payload['planned_sources']:
            lines.append(
                f"| `{source['source_id']}` | `{source['role']}` | "
                f"`{source['family']}` | "
                f"`{source['quality_claim_allowed']}` | "
                f"{source['target_units']} |"
            )
    lines.extend(
        [
            '',
            '## Leakage Check',
            '',
            'This check is intentionally conservative: any identical',
            '`dataset/query_id` present in both train and eval source roles is',
            'reported before expensive training starts.',
            '',
        ]
    )
    if payload['leakage']['sample_overlaps']:
        lines.extend(
            [
                '| Dataset | Query ID | Train sources | Eval sources |',
                '| --- | --- | --- | --- |',
            ]
        )
        for row in payload['leakage']['sample_overlaps']:
            lines.append(
                f"| `{row['dataset']}` | `{row['query_id']}` | "
                f"`{','.join(row['train_sources'])}` | "
                f"`{','.join(row['eval_sources'])}` |"
            )
    else:
        lines.append('No train/eval query-id overlap was detected.')
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    sources = [
        scan_source(source, teacher_run=args.teacher_run)
        for source in DEFAULT_SOURCES
    ]
    payload = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'teacher_run': args.teacher_run,
        'sources': sources,
        'planned_sources': PLANNED_SOURCES if args.include_planned else [],
        'leakage': leakage_summary(sources),
    }
    write_json(args.output_dir / 'm70_source_registry.json', payload)
    render_markdown(args.output_dir / 'summary.md', payload)
    print(json.dumps(payload['leakage'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
