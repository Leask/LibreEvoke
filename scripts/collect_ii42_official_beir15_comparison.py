#!/usr/bin/env python3
"""Collect official BEIR15 per-dataset evaluation matrices."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_SOURCES = (
    'bm25',
    'dense',
    'sae',
    'bm25_dense_score_fusion',
    'bm25_sae_score_fusion',
)

DEFAULT_METRICS = (
    'recall@20',
    'recall@100',
    'mrr@20',
    'ndcg@10',
    'map@100',
)


def parse_run(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise argparse.ArgumentTypeError(
            '--run must use name=/path/to/run format',
        )
    name, raw_path = value.split('=', 1)
    if not name:
        raise argparse.ArgumentTypeError('run name cannot be empty')
    path = Path(raw_path)
    return name, path


def read_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def format_float(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def collect_rows(
    runs: list[tuple[str, Path]],
    split: str,
    sources: tuple[str, ...],
    metrics: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_name, run_root in runs:
        split_root = run_root / split
        if not split_root.exists():
            continue
        for dataset_root in sorted(p for p in split_root.iterdir()
                                   if p.is_dir()):
            eval_path = (
                dataset_root / 'eval' / 'm110_full_corpus_index_eval.json'
            )
            if not eval_path.exists():
                continue
            payload = read_json(eval_path)
            data = payload.get('data', {})
            payload_metrics = payload.get('metrics', {})
            for source in sources:
                source_metrics = payload_metrics.get(source)
                if not source_metrics:
                    continue
                row: dict[str, Any] = {
                    'run': run_name,
                    'dataset': dataset_root.name,
                    'source': source,
                    'documents': data.get('documents_with_embeddings'),
                    'queries': data.get('queries_with_embedding_and_relevance'),
                }
                for metric in metrics:
                    row[metric] = source_metrics.get(metric)
                rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]],
              metrics: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['run', 'dataset', 'source', 'documents', 'queries', *metrics]
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def summary_rows(
    rows: list[dict[str, Any]],
    metrics: tuple[str, ...],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row['run'], row['source']), []).append(row)

    out: list[dict[str, Any]] = []
    for (run_name, source), group in sorted(grouped.items()):
        item: dict[str, Any] = {
            'run': run_name,
            'source': source,
            'datasets': len({row['dataset'] for row in group}),
        }
        for metric in metrics:
            values = [
                row[metric]
                for row in group
                if isinstance(row.get(metric), (int, float))
            ]
            item[f'macro_{metric}'] = mean(values) if values else None
        out.append(item)
    return out


def write_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    metrics: tuple[str, ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append('# ii42 Official BEIR15 Comparison')
    lines.append('')
    lines.append('## Macro Summary')
    lines.append('')
    summary_header = ['Run', 'Source', 'Datasets', *metrics]
    lines.append('| ' + ' | '.join(summary_header) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(summary_header)) + ' |')
    for row in summaries:
        cells = [
            row['run'],
            row['source'],
            str(row['datasets']),
            *[
                format_float(row.get(f'macro_{metric}'))
                for metric in metrics
            ],
        ]
        lines.append('| ' + ' | '.join(cells) + ' |')

    lines.append('')
    lines.append('## Per-Dataset Matrix')
    lines.append('')
    row_header = ['Run', 'Dataset', 'Source', 'Docs', 'Queries', *metrics]
    lines.append('| ' + ' | '.join(row_header) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(row_header)) + ' |')
    for row in rows:
        cells = [
            row['run'],
            row['dataset'],
            row['source'],
            str(row.get('documents') or ''),
            str(row.get('queries') or ''),
            *[format_float(row.get(metric)) for metric in metrics],
        ]
        lines.append('| ' + ' | '.join(cells) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--run',
        action='append',
        type=parse_run,
        required=True,
        help='Run root in name=/path/to/run format.',
    )
    parser.add_argument('--split', default='all-test')
    parser.add_argument(
        '--source',
        action='append',
        choices=DEFAULT_SOURCES,
        help='Source to include. Defaults to core BM25/dense/SAE rows.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    sources = tuple(args.source) if args.source else DEFAULT_SOURCES
    rows = collect_rows(args.run, args.split, sources, DEFAULT_METRICS)
    summaries = summary_rows(rows, DEFAULT_METRICS)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / 'official_beir15_per_dataset.csv',
              rows, DEFAULT_METRICS)
    write_csv(args.output_dir / 'official_beir15_macro_summary.csv',
              summaries, tuple(f'macro_{m}' for m in DEFAULT_METRICS))
    write_markdown(args.output_dir / 'official_beir15_comparison.md',
                   rows, summaries, DEFAULT_METRICS)

    print(json.dumps({
        'rows': len(rows),
        'summary_rows': len(summaries),
        'output_dir': str(args.output_dir),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
