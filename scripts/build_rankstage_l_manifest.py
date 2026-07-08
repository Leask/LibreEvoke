#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from rankstage_l_common import (
    SURFACE_ROOTS,
    cohort_for_first_positive,
    count_distribution,
    dataset_from_id,
    file_record,
    first_positive_rank,
    read_jsonl,
    split_for_query,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Freeze RankStage-L B800 evaluation manifest.'
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        '--manifest-name',
        default='rankstage_l_eval_manifest.json',
    )
    parser.add_argument('--surface-root', action='append', default=[])
    return parser.parse_args()


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def parse_surface_root(value: str) -> tuple[str, Path]:
    if '=' not in value:
        path = Path(value)
        return path.parent.name, path
    surface, path = value.split('=', 1)
    return surface, Path(path)


def surface_roots(values: list[str]) -> dict[str, Path]:
    if not values:
        return dict(SURFACE_ROOTS)
    return dict(parse_surface_root(value) for value in values)


def summarize_surface(surface: str, root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    candidate_rows_path = root / 'candidate_rows.jsonl'
    depth_counts: Counter[int] = Counter()
    split_counts: Counter[str] = Counter()
    source_family_counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    cohort_counts: Counter[str] = Counter()
    first_positive_buckets: Counter[str] = Counter()
    query_ids: set[str] = set()
    doc_ids: set[str] = set()
    missing_depth_rows: list[dict[str, Any]] = []
    row_summaries: list[dict[str, Any]] = []

    for row_index, row in enumerate(read_jsonl(candidate_rows_path), start=1):
        query_id = str(row.get('query_id') or '')
        docs = [str(value) for value in row.get('candidate_doc_ids') or []]
        labels = [float(value) for value in row.get('labels') or []]
        depth = len(docs)
        rank = first_positive_rank(labels)
        split = split_for_query(query_id)
        dataset = dataset_from_id(query_id)
        source_family = str(row.get('source_family') or f'{surface}:B800')
        cohort = cohort_for_first_positive(rank)

        query_ids.add(query_id)
        doc_ids.update(docs)
        depth_counts[depth] += 1
        split_counts[split] += 1
        source_family_counts[source_family] += 1
        dataset_counts[dataset] += 1
        cohort_counts[cohort] += 1
        if rank is None:
            first_positive_buckets['missing'] += 1
        elif rank <= 20:
            first_positive_buckets['001-020'] += 1
        elif rank <= 50:
            first_positive_buckets['021-050'] += 1
        elif rank <= 100:
            first_positive_buckets['051-100'] += 1
        elif rank <= 200:
            first_positive_buckets['101-200'] += 1
        elif rank <= 400:
            first_positive_buckets['201-400'] += 1
        else:
            first_positive_buckets['401-800'] += 1
        if depth != 800:
            missing_depth_rows.append({
                'surface': surface,
                'row_index': row_index,
                'query_id': query_id,
                'candidate_depth': depth,
            })
        row_summaries.append({
            'surface': surface,
            'query_id': query_id,
            'split': split,
            'source_family': source_family,
            'dataset': dataset,
            'candidate_depth': depth,
            'first_positive_rank': rank,
            'cohort': cohort,
        })

    summary = {
        'surface': surface,
        'root': str(root),
        'candidate_rows': str(candidate_rows_path),
        'input_files': {
            'candidate_rows': file_record(candidate_rows_path),
            'candidate_metadata': file_record(root / 'candidate_metadata.jsonl'),
            'documents': file_record(root / 'documents.jsonl'),
            'queries': file_record(root / 'queries.jsonl'),
            'quality_qrels': file_record(root / 'quality_qrels.json'),
            'summary': file_record(root / 'm130_candidate_rows_summary.json'),
        },
        'rows': len(row_summaries),
        'queries': len(query_ids),
        'unique_docs': len(doc_ids),
        'candidate_depth_distribution': dict(sorted(depth_counts.items())),
        'split_counts': dict(sorted(split_counts.items())),
        'source_family_counts': dict(sorted(source_family_counts.items())),
        'dataset_counts': dict(sorted(dataset_counts.items())),
        'cohort_counts': dict(sorted(cohort_counts.items())),
        'first_positive_rank_buckets': dict(sorted(first_positive_buckets.items())),
        'depth_preserved': set(depth_counts) == {800},
        'missing_depth_rows': missing_depth_rows[:50],
        'missing_depth_row_count': len(missing_depth_rows),
    }
    return summary, row_summaries


def make_manifest_id(surface_summaries: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for surface in sorted(surface_summaries):
        rows = surface_summaries[surface]
        digest.update(surface.encode('utf-8'))
        digest.update(str(rows['input_files']['candidate_rows'].get('sha256')).encode('utf-8'))
        digest.update(json.dumps(rows['split_counts'], sort_keys=True).encode('utf-8'))
    return 'rankstage-l-eval-' + digest.hexdigest()[:16]


def render_markdown(manifest: dict[str, Any]) -> str:
    lines = [
        '# RankStage-L P0 Eval Freeze Report',
        '',
        f"- Generated at: `{manifest['generated_at']}`",
        f"- Manifest id: `{manifest['manifest_id']}`",
        f"- Git SHA: `{manifest.get('git_sha') or 'unknown'}`",
        '',
        '## Surface Summary',
        '',
        '| surface | rows | queries | unique docs | depth ok | split train/val/test | hit cohort | boundary 51-100 | pool miss |',
        '|---|---:|---:|---:|---|---|---:|---:|---:|',
    ]
    for surface, row in manifest['surfaces'].items():
        split = row['split_counts']
        cohort = row['cohort_counts']
        lines.append(
            f"| {surface} | {row['rows']} | {row['queries']} | {row['unique_docs']} | "
            f"{row['depth_preserved']} | "
            f"{split.get('train', 0)}/{split.get('validation', 0)}/{split.get('test', 0)} | "
            f"{cohort.get('rrf_hit_control', 0)} | "
            f"{cohort.get('boundary_51_100', 0)} | "
            f"{cohort.get('pool_miss', 0)} |"
        )
    lines.extend(['', '## Input Files', ''])
    for surface, row in manifest['surfaces'].items():
        lines.append(f"### {surface}")
        for name, info in row['input_files'].items():
            sha = info.get('sha256') or 'missing'
            lines.append(
                f"- `{name}`: `{info['path']}` exists={info['exists']} "
                f"symlink={info['is_symlink']} sha256=`{sha}`"
            )
        lines.append('')
    lines.extend([
        '## Notes',
        '',
        '- Split assignment is deterministic by `sha256(query_id) % 1000`: train < 800, validation < 900, else test.',
        '- Cohorts are derived from the B800/RRF candidate order and positive labels in `candidate_rows.jsonl`.',
        '- Broken `documents.jsonl` / `queries.jsonl` symlinks are recorded but do not block P0/P1 candidate-order evaluation.',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    surfaces: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for surface, root in surface_roots(args.surface_root).items():
        summary, row_summaries = summarize_surface(surface, root)
        surfaces[surface] = summary
        rows.extend(row_summaries)

    manifest = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'git_sha': git_sha(),
        'run_root': str(args.output_root),
        'candidate_policy': 'B800 frozen order treated as B800 RRF baseline',
        'split_policy': 'sha256(query_id) % 1000: train<800 validation<900 test otherwise',
        'surfaces': surfaces,
    }
    manifest['manifest_id'] = make_manifest_id(surfaces)
    manifest_path = args.output_root / args.manifest_name
    write_json(manifest_path, manifest)
    write_csv(args.output_root / 'rankstage_l_eval_rows.csv', rows)
    report = render_markdown(manifest)
    (args.output_root / 'rankstage-l-p0-eval-freeze-report.zh.md').write_text(
        report + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'manifest': str(manifest_path),
        'manifest_id': manifest['manifest_id'],
        'surfaces': {
            surface: {
                'rows': row['rows'],
                'queries': row['queries'],
                'depth_preserved': row['depth_preserved'],
            }
            for surface, row in surfaces.items()
        },
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
