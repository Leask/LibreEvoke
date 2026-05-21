#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json


TMP_ROOT = Path('/Volumes/Betty/Tmp')
DEFAULT_OUTPUT_DIR = Path('results/sae/m60/source-registry')
DEFAULT_ARTIFACT_ROOT = TMP_ROOT / 'psql_bm25s_sae_m60_artifacts'
DEFAULT_TRAIN_SOURCE = (
    'm39_broad_plus_nfc='
    '/Volumes/Betty/Tmp/psql_bm25s_sae_m39_train_merged/'
    'm39-broad-plus-nfcorpus-expanded'
)
DEFAULT_EVAL_SOURCE = (
    'beir15_current=/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared'
)
PLANNED_SOURCES = [
    {
        'source_id': 'msmarco_passage_full',
        'family': 'web',
        'label_type': 'human_qrel',
        'quality_claim_allowed': True,
        'split_policy': 'official_train_dev_or_query_fold',
        'status': 'planned',
        'notes': 'Use larger MS MARCO passage ranking labels beyond BEIR msmarco.',
    },
    {
        'source_id': 'trec_deep_learning',
        'family': 'web_high_quality',
        'label_type': 'human_qrel',
        'quality_claim_allowed': True,
        'split_policy': 'heldout_year_or_query_fold',
        'status': 'planned',
        'notes': 'High-quality judged labels over MS MARCO style retrieval.',
    },
    {
        'source_id': 'natural_questions_retrieval',
        'family': 'qa_wikipedia',
        'label_type': 'human_qrel',
        'quality_claim_allowed': True,
        'split_policy': 'official_or_query_fold',
        'status': 'planned',
        'notes': 'Question-answer style semantic retrieval source.',
    },
    {
        'source_id': 'lotte',
        'family': 'long_tail_domain',
        'label_type': 'human_qrel',
        'quality_claim_allowed': True,
        'split_policy': 'domain_holdout',
        'status': 'planned',
        'notes': 'Long-tail topic/domain robustness source.',
    },
    {
        'source_id': 'trec_covid_cord19_folds',
        'family': 'biomedical',
        'label_type': 'human_qrel',
        'quality_claim_allowed': True,
        'split_policy': 'query_level_cross_validation',
        'status': 'planned',
        'notes': 'Biomedical broad-query folds; no held-out label leakage.',
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the M60 source registry and symlink smoke roots.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--artifact-root', type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument('--train-source', action='append', default=[])
    parser.add_argument('--eval-source', action='append', default=[])
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--include-planned', action='store_true', default=True)
    parser.add_argument('--no-planned', action='store_false', dest='include_planned')
    parser.add_argument('--rebuild-links', action='store_true')
    return parser.parse_args()


def parse_source(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise ValueError(f'source must be source_id=/path: {value}')
    source_id, raw_path = value.split('=', 1)
    source_id = source_id.strip()
    if not source_id:
        raise ValueError(f'source_id cannot be empty: {value}')
    return source_id, Path(raw_path).expanduser()


def safe_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r'[^a-z0-9._-]+', '-', value)
    return value.strip('-') or 'source'


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open('r', encoding='utf-8') as handle:
        return sum(1 for line in handle if line.strip())


def qrel_pair_count(path: Path) -> int:
    if not path.exists():
        return 0
    payload = json.loads(path.read_text(encoding='utf-8'))
    return sum(len(value) for value in payload.values())


def dataset_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    rows = []
    for item in sorted(root.iterdir(), key=lambda row: row.name):
        if not item.is_dir():
            continue
        if (item / 'documents.jsonl').exists() and (item / 'queries.jsonl').exists():
            rows.append(item)
    return rows


def dataset_row(
    *,
    source_id: str,
    role: str,
    path: Path,
    teacher_run: str,
) -> dict[str, Any]:
    manifest_path = path / 'manifest.json'
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    teacher_dir = path / teacher_run
    return {
        'source_id': source_id,
        'role': role,
        'dataset': path.name,
        'path': str(path),
        'artifact_kind': manifest.get('artifact_kind'),
        'documents': count_jsonl(path / 'documents.jsonl'),
        'queries': count_jsonl(path / 'queries.jsonl'),
        'qrel_pairs': qrel_pair_count(path / 'quality_qrels.json'),
        'has_quality_qrels': (path / 'quality_qrels.json').exists(),
        'has_doc_latents': (teacher_dir / 'doc_latents.jsonl').exists(),
        'has_query_latents': (teacher_dir / 'query_latents.jsonl').exists(),
        'teacher_run': teacher_run,
    }


def scan_source(
    *,
    source_id: str,
    role: str,
    root: Path,
    teacher_run: str,
) -> dict[str, Any]:
    rows = [
        dataset_row(
            source_id=source_id,
            role=role,
            path=path,
            teacher_run=teacher_run,
        )
        for path in dataset_dirs(root)
    ]
    return {
        'source_id': source_id,
        'role': role,
        'root': str(root),
        'status': 'available' if rows else 'missing_or_empty',
        'datasets': rows,
        'totals': {
            'datasets': len(rows),
            'documents': sum(int(row['documents']) for row in rows),
            'queries': sum(int(row['queries']) for row in rows),
            'qrel_pairs': sum(int(row['qrel_pairs']) for row in rows),
            'missing_doc_latents': sum(0 if row['has_doc_latents'] else 1 for row in rows),
            'missing_query_latents': sum(
                0 if row['has_query_latents'] else 1 for row in rows
            ),
        },
    }


def reset_dir(path: Path, *, rebuild: bool) -> None:
    if path.exists() and rebuild:
        shutil.rmtree(path)
    ensure_dir(path)


def link_dataset(source_path: Path, target_path: Path, *, rebuild: bool) -> None:
    if target_path.exists() or target_path.is_symlink():
        if not rebuild:
            return
        if target_path.is_dir() and not target_path.is_symlink():
            shutil.rmtree(target_path)
        else:
            target_path.unlink()
    os.symlink(source_path, target_path, target_is_directory=True)


def build_smoke_root(
    *,
    role: str,
    sources: list[tuple[str, Path]],
    output_root: Path,
    rebuild: bool,
) -> dict[str, Any]:
    reset_dir(output_root, rebuild=rebuild)
    aliases = []
    for source_id, root in sources:
        for dataset_dir in dataset_dirs(root):
            alias = f'{safe_name(source_id)}__{safe_name(dataset_dir.name)}'
            target = output_root / alias
            link_dataset(dataset_dir.resolve(), target, rebuild=rebuild)
            aliases.append(
                {
                    'alias': alias,
                    'role': role,
                    'source_id': source_id,
                    'dataset': dataset_dir.name,
                    'source_path': str(dataset_dir.resolve()),
                    'target_path': str(target),
                }
            )
    write_json(output_root / 'dataset_aliases.json', {'aliases': aliases})
    return {
        'role': role,
        'root': str(output_root),
        'datasets': len(aliases),
        'aliases': aliases,
    }


def source_totals(sources: list[dict[str, Any]]) -> dict[str, int]:
    return {
        'sources': len(sources),
        'datasets': sum(int(row['totals']['datasets']) for row in sources),
        'documents': sum(int(row['totals']['documents']) for row in sources),
        'queries': sum(int(row['totals']['queries']) for row in sources),
        'qrel_pairs': sum(int(row['totals']['qrel_pairs']) for row in sources),
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M60 Source Registry',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `teacher_run`: `{payload['teacher_run']}`",
        '',
        '## Source Totals',
        '',
        '| Role | Sources | Datasets | Docs | Queries | Qrel pairs |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for role in ('train', 'eval'):
        totals = payload['totals'][role]
        lines.append(
            f"| `{role}` | {totals['sources']} | {totals['datasets']} | "
            f"{totals['documents']} | {totals['queries']} | "
            f"{totals['qrel_pairs']} |"
        )
    lines.extend(
        [
            '',
            '## Sources',
            '',
            '| Role | Source | Status | Datasets | Queries | Missing latents |',
            '| --- | --- | --- | ---: | ---: | ---: |',
        ]
    )
    for role in ('train', 'eval'):
        for source in payload['sources'][role]:
            totals = source['totals']
            missing = totals['missing_doc_latents'] + totals['missing_query_latents']
            lines.append(
                f"| `{role}` | `{source['source_id']}` | `{source['status']}` | "
                f"{totals['datasets']} | {totals['queries']} | {missing} |"
            )
    lines.extend(
        [
            '',
            '## Smoke Roots',
            '',
            f"- train: `{payload['smoke_roots']['train']['root']}`",
            f"- eval: `{payload['smoke_roots']['eval']['root']}`",
            '',
            '## Planned External Sources',
            '',
            '| Source | Family | Label type | Split policy | Status |',
            '| --- | --- | --- | --- | --- |',
        ]
    )
    for source in payload['planned_sources']:
        lines.append(
            f"| `{source['source_id']}` | `{source['family']}` | "
            f"`{source['label_type']}` | `{source['split_policy']}` | "
            f"`{source['status']}` |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    train_sources = [parse_source(row) for row in (args.train_source or [])]
    eval_sources = [parse_source(row) for row in (args.eval_source or [])]
    if not train_sources:
        train_sources = [parse_source(DEFAULT_TRAIN_SOURCE)]
    if not eval_sources:
        eval_sources = [parse_source(DEFAULT_EVAL_SOURCE)]

    ensure_dir(args.output_dir)
    train_root = args.artifact_root / 'm60a-train-smoke'
    eval_root = args.artifact_root / 'm60a-eval-smoke'
    sources = {
        'train': [
            scan_source(
                source_id=source_id,
                role='train',
                root=root,
                teacher_run=args.teacher_run,
            )
            for source_id, root in train_sources
        ],
        'eval': [
            scan_source(
                source_id=source_id,
                role='eval',
                root=root,
                teacher_run=args.teacher_run,
            )
            for source_id, root in eval_sources
        ],
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'teacher_run': args.teacher_run,
        'sources': sources,
        'totals': {
            'train': source_totals(sources['train']),
            'eval': source_totals(sources['eval']),
        },
        'smoke_roots': {
            'train': build_smoke_root(
                role='train',
                sources=train_sources,
                output_root=train_root,
                rebuild=args.rebuild_links,
            ),
            'eval': build_smoke_root(
                role='eval',
                sources=eval_sources,
                output_root=eval_root,
                rebuild=args.rebuild_links,
            ),
        },
        'planned_sources': PLANNED_SOURCES if args.include_planned else [],
    }
    write_json(args.output_dir / 'm60_source_registry.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote M60 source registry -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
