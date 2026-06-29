#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_named_path(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise argparse.ArgumentTypeError(f'expected NAME=PATH, got {value!r}')
    name, raw_path = value.split('=', 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError(f'missing name in {value!r}')
    return name, Path(raw_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Join QA train/dev/heldout family coverage with per-query delta reports.',
    )
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--dev-root', type=Path, required=True)
    parser.add_argument('--heldout-root', type=Path, required=True)
    parser.add_argument('--delta', type=parse_named_path, action='append', default=[])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--rows-file', default='candidate_rows.jsonl')
    return parser.parse_args()


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def infer_family(row: dict[str, Any]) -> str:
    for key in ('family', 'row_family'):
        value = str(row.get(key) or '').strip().lower()
        if value:
            return value
    query_id = str(row.get('query_id') or '').strip().lower()
    if ':q:' in query_id:
        return query_id.split(':q:', 1)[0]
    if query_id:
        parts = query_id.split(':')
        if len(parts) >= 2:
            return ':'.join(parts[:2])
        return parts[0]
    source_family = str(row.get('source_family') or '').strip().lower()
    if source_family:
        return source_family
    return 'unknown'


def row_weight(row: dict[str, Any]) -> float:
    try:
        return max(0.0, float(row.get('row_weight') or 1.0))
    except (TypeError, ValueError):
        return 1.0


def positive_count(row: dict[str, Any]) -> int:
    labels = row.get('labels')
    if isinstance(labels, list):
        return sum(1 for value in labels if value)
    for key in ('positive_doc_ids', 'positive_ids'):
        values = row.get(key)
        if isinstance(values, list):
            return len(values)
    return 0


def collect_root(root: Path, rows_file: str) -> dict[str, dict[str, Any]]:
    rows_path = root / rows_file
    if not rows_path.is_file():
        raise FileNotFoundError(f'missing rows file: {rows_path}')
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            'rows': 0,
            'queries': set(),
            'positive_labels': 0,
            'candidates': 0,
            'row_weight': 0.0,
            'buckets': defaultdict(int),
            'categories': defaultdict(int),
        },
    )
    for row in read_jsonl(rows_path):
        family = infer_family(row)
        item = stats[family]
        item['rows'] += 1
        query_id = str(row.get('query_id') or '')
        if query_id:
            item['queries'].add(query_id)
        item['positive_labels'] += positive_count(row)
        candidates = row.get('candidate_doc_ids')
        if isinstance(candidates, list):
            item['candidates'] += len(candidates)
        item['row_weight'] += row_weight(row)
        item['buckets'][str(row.get('q1_sampler_bucket') or 'unknown').lower()] += 1
        item['categories'][str(row.get('row_category') or 'unknown').lower()] += 1
    out: dict[str, dict[str, Any]] = {}
    for family, item in stats.items():
        out[family] = {
            'rows': item['rows'],
            'queries': len(item['queries']),
            'positive_labels': item['positive_labels'],
            'candidates': item['candidates'],
            'row_weight': item['row_weight'],
            'buckets': dict(sorted(item['buckets'].items())),
            'categories': dict(sorted(item['categories'].items())),
        }
    return dict(sorted(out.items()))


def add_shares(stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    total_rows = sum(item['rows'] for item in stats.values())
    total_weight = sum(item['row_weight'] for item in stats.values())
    for item in stats.values():
        item['row_share'] = item['rows'] / total_rows if total_rows else 0.0
        item['weight_share'] = item['row_weight'] / total_weight if total_weight else 0.0
    return stats


def read_delta_family(path: Path) -> dict[str, dict[str, Any]]:
    family_path = path / 'family_delta.tsv' if path.is_dir() else path
    if not family_path.is_file():
        raise FileNotFoundError(f'missing family delta tsv: {family_path}')
    with family_path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        out: dict[str, dict[str, Any]] = {}
        for row in reader:
            family = row.pop('family').strip().lower()
            parsed: dict[str, Any] = {}
            for key, value in row.items():
                value = value.strip()
                try:
                    if key in {'queries', 'top20_gain', 'top20_loss', 'top100_gain', 'top100_loss',
                               'inclusion_gain', 'inclusion_loss'}:
                        parsed[key] = int(float(value))
                    else:
                        parsed[key] = float(value)
                except ValueError:
                    parsed[key] = value
            out[family] = parsed
        return out


def proposed_scales(train: dict[str, dict[str, Any]], heldout: dict[str, dict[str, Any]]) -> dict[str, Any]:
    family_scales: dict[str, float] = {}
    bucket_scales: dict[str, float] = {}
    notes: list[str] = []

    if 'beir15:fiqa' in train and 'beir15:fiqa' not in heldout:
        family_scales['beir15:fiqa'] = 0.85
        notes.append('fiqa is a large train family but absent from heldout proxy; reduce weight mildly.')
    if 'beir15:hotpotqa' in train:
        family_scales['beir15:hotpotqa'] = 1.15
        notes.append('hotpotqa is present in train and heldout and shows repeated top20 losses.')
    if 'beir15:msmarco' in train:
        family_scales['beir15:msmarco'] = 1.10
        notes.append('msmarco heldout row share is higher than train share; increase moderately.')
    if 'beir15:scifact' in train and 'beir15:scidocs' in heldout:
        family_scales['beir15:scifact'] = 1.10
        notes.append('scifact is the available scientific proxy for missing scidocs/trec-covid coverage.')
    if any(name.startswith('stackexchange:') for name in train):
        bucket_scales['long_tail_stackexchange'] = 1.10
        notes.append('cqadupstack is absent from train; upweight existing StackExchange-style rows as a proxy.')

    for family in ('beir15:nfcorpus', 'beir15:fever'):
        if family in train:
            family_scales.setdefault(family, 1.00)

    missing = [
        family for family, item in heldout.items()
        if item['rows'] > 0 and family not in train
    ]
    if missing:
        notes.append(
            'Heldout families absent from train cannot be fixed by row weighting alone: '
            + ', '.join(missing)
        )

    return {
        'family_scales': dict(sorted(family_scales.items())),
        'bucket_scales': dict(sorted(bucket_scales.items())),
        'notes': notes,
        'missing_heldout_families': missing,
    }


def write_distribution_tsv(
    path: Path,
    splits: dict[str, dict[str, dict[str, Any]]],
) -> None:
    fields = [
        'split',
        'family',
        'rows',
        'row_share',
        'queries',
        'positive_labels',
        'candidates',
        'row_weight',
        'weight_share',
    ]
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for split, stats in splits.items():
            for family, item in sorted(stats.items(), key=lambda kv: (-kv[1]['rows'], kv[0])):
                writer.writerow({
                    'split': split,
                    'family': family,
                    'rows': item['rows'],
                    'row_share': f'{item["row_share"]:.8f}',
                    'queries': item['queries'],
                    'positive_labels': item['positive_labels'],
                    'candidates': item['candidates'],
                    'row_weight': f'{item["row_weight"]:.6f}',
                    'weight_share': f'{item["weight_share"]:.8f}',
                })


def write_joined_tsv(
    path: Path,
    splits: dict[str, dict[str, dict[str, Any]]],
    deltas: dict[str, dict[str, dict[str, Any]]],
) -> None:
    families = sorted(set().union(*(split.keys() for split in splits.values()), *(d.keys() for d in deltas.values())))
    base_fields = [
        'family',
        'train_rows',
        'train_row_share',
        'heldout_rows',
        'heldout_row_share',
        'dev_rows',
        'dev_row_share',
        'missing_from_train',
    ]
    delta_fields: list[str] = []
    for name in deltas:
        for field in ('rank_delta_mean', 'top20_gain', 'top20_loss', 'top100_gain', 'top100_loss',
                      'postings_touched_delta_mean', 'candidate_docs_opened_delta_mean',
                      'positive_overlap_max_delta_mean'):
            delta_fields.append(f'{name}.{field}')
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=base_fields + delta_fields, delimiter='\t')
        writer.writeheader()
        for family in families:
            row: dict[str, Any] = {'family': family}
            for split in ('train', 'heldout', 'dev'):
                item = splits.get(split, {}).get(family, {})
                row[f'{split}_rows'] = item.get('rows', 0)
                row[f'{split}_row_share'] = f'{item.get("row_share", 0.0):.8f}'
            row['missing_from_train'] = bool(row['heldout_rows'] and not row['train_rows'])
            for name, delta in deltas.items():
                item = delta.get(family, {})
                for field in ('rank_delta_mean', 'top20_gain', 'top20_loss', 'top100_gain', 'top100_loss',
                              'postings_touched_delta_mean', 'candidate_docs_opened_delta_mean',
                              'positive_overlap_max_delta_mean'):
                    value = item.get(field, '')
                    row[f'{name}.{field}'] = (
                        f'{value:.8f}' if isinstance(value, float) else value
                    )
            writer.writerow(row)


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    heldout = report['splits']['heldout']
    train = report['splits']['train']
    missing = report['proposal']['missing_heldout_families']
    lines = [
        '# QA Family Reweight Report',
        '',
        '## Key Findings',
        '',
    ]
    if missing:
        lines.append(
            '- Heldout families absent from the current train root: '
            + ', '.join(missing)
            + '. Weighting existing rows cannot create direct coverage for these families.'
        )
    large_train_only = [
        family for family, item in train.items()
        if item['row_share'] >= 0.05 and family not in heldout
    ]
    if large_train_only:
        lines.append(
            '- Large train-only families: '
            + ', '.join(f'{family} ({train[family]["row_share"]:.1%})' for family in large_train_only)
            + '.'
        )
    lines.append('- Recommended first pass is a conservative row_weight root, not objective redesign.')
    lines.extend(['', '## Proposed Scales', ''])
    for key, scales in (
        ('family_scales', report['proposal']['family_scales']),
        ('bucket_scales', report['proposal']['bucket_scales']),
    ):
        if scales:
            lines.append(f'### {key}')
            for name, scale in scales.items():
                lines.append(f'- `{name}` = {scale:g}')
            lines.append('')
    lines.append('## Notes')
    lines.append('')
    for note in report['proposal']['notes']:
        lines.append(f'- {note}')
    lines.append('')
    lines.append('## Top Heldout Families')
    lines.append('')
    for family, item in sorted(heldout.items(), key=lambda kv: (-kv[1]['rows'], kv[0]))[:12]:
        train_rows = train.get(family, {}).get('rows', 0)
        lines.append(
            f'- `{family}` heldout_rows={item["rows"]} heldout_share={item["row_share"]:.1%} '
            f'train_rows={train_rows}'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        'train': add_shares(collect_root(args.train_root, args.rows_file)),
        'dev': add_shares(collect_root(args.dev_root, args.rows_file)),
        'heldout': add_shares(collect_root(args.heldout_root, args.rows_file)),
    }
    deltas = {name: read_delta_family(path) for name, path in args.delta}
    proposal = proposed_scales(splits['train'], splits['heldout'])
    report = {
        'inputs': {
            'train_root': str(args.train_root),
            'dev_root': str(args.dev_root),
            'heldout_root': str(args.heldout_root),
            'deltas': {name: str(path) for name, path in args.delta},
        },
        'splits': splits,
        'deltas': deltas,
        'proposal': proposal,
    }
    (args.output_dir / 'qa_family_reweight_report.json').write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    write_distribution_tsv(args.output_dir / 'family_distribution.tsv', splits)
    write_joined_tsv(args.output_dir / 'family_delta_joined.tsv', splits, deltas)
    write_markdown(args.output_dir / 'qa_family_reweight_report.md', report)


if __name__ == '__main__':
    main()
