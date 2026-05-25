#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any


DEFAULT_QUALITY = (
    Path('docs')
    / 'performance'
    / 'data'
    / 'diagnostics'
    / 'pg18-beir-quality-matrix-current-2026-05-06.json'
)
DEFAULT_SAMPLE_REFERENCE = (
    Path('results')
    / 'sae'
    / 'beir15-mainline-recall-current'
    / 'beir15_mainline_recall_matrix.json'
)
DEFAULT_OUTPUT_DIR = (
    Path('results')
    / 'sae'
    / 'official-beir-mainline-recall-current'
)
DEFAULT_DATASETS = [
    'nfcorpus',
    'scifact',
    'arguana',
    'scidocs',
    'fiqa',
    'trec-covid',
    'webis-touche2020',
    'cqadupstack',
    'quora',
    'nq',
    'dbpedia-entity',
    'hotpotqa',
    'fever',
    'climate-fever',
    'msmarco',
]
METRIC_KEYS = ['recall@100', 'ndcg@10', 'map@100', 'precision@10']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Render the official BEIR corpus-size mainline recall matrix. '
            'The current repo has official BM25s quality, while dense/SAE '
            'official full-corpus artifacts are optional inputs.'
        ),
    )
    parser.add_argument('--quality-json', type=Path, default=DEFAULT_QUALITY)
    parser.add_argument(
        '--sample-reference-json',
        type=Path,
        default=DEFAULT_SAMPLE_REFERENCE,
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--bm25-source', default='psql_bm25s_ids')
    parser.add_argument('--dense-json', type=Path)
    parser.add_argument('--sae-json', type=Path)
    return parser.parse_args()


def load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def metric_block(metrics: dict[str, Any]) -> dict[str, float]:
    return {key: float(metrics[key]) for key in METRIC_KEYS}


def source_from_optional(
    payload: dict[str, Any] | None,
    dataset: str,
    source: str,
) -> dict[str, Any]:
    if payload is None:
        return {
            'status': 'missing_official_artifact',
            'metrics': None,
        }
    result = payload.get('results', {}).get(dataset)
    if not result:
        return {
            'status': 'missing_dataset',
            'metrics': None,
        }
    sources = result.get('sources') or result.get('accuracy') or {}
    source_result = sources.get(source)
    if not source_result:
        return {
            'status': 'missing_source',
            'metrics': None,
        }
    metrics = source_result.get('metrics') or source_result
    return {
        'status': 'available',
        'metrics': metric_block(metrics),
    }


def sample_reference(
    payload: dict[str, Any] | None,
    dataset: str,
    source: str,
) -> dict[str, float] | None:
    if payload is None:
        return None
    result = payload.get('results', {}).get(dataset)
    if result is None:
        return None
    source_result = result.get('sources', {}).get(source)
    if source_result is None:
        return None
    return {
        'recall@100': float(source_result['recall_at_100']),
        'ndcg@10': float(source_result['ndcg_at_10']),
        'map@100': float(source_result['map_at_100']),
    }


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def summarize(results: dict[str, Any]) -> dict[str, Any]:
    stats = {
        'datasets': len(results),
        'documents': sum(row['stats']['documents'] for row in results.values()),
        'queries': sum(row['stats']['queries'] for row in results.values()),
        'qrels_queries': sum(
            row['stats'].get('qrels_queries', 0) for row in results.values()
        ),
    }
    sources: dict[str, dict[str, float | None]] = {}
    for source in ['bm25s', 'bm25s_dense', 'bm25s_sae']:
        sources[source] = {}
        for metric in METRIC_KEYS:
            values = [
                row['sources'][source]['metrics'][metric]
                for row in results.values()
                if row['sources'][source]['metrics'] is not None
            ]
            sources[source][metric] = mean(values)
    return {'stats': stats, 'sources': sources}


def fmt_metric(value: float | None) -> str:
    if value is None:
        return 'pending'
    return f'{value:.4f}'


def fmt_int(value: int) -> str:
    return f'{value:,}'


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# Official BEIR Mainline Recall Matrix',
        '',
        'This matrix uses the full official BEIR corpus sizes from the existing ',
        '`pg18-beir-quality-matrix-current-2026-05-06.json` artifact.',
        '',
        'Current status:',
        '',
        '- `bm25s` is filled from the official full-corpus PostgreSQL 18 ',
        '  quality matrix, source `psql_bm25s_ids`.',
        '- `bm25s+dense` and `bm25s+sae` require full official dense/SAE ',
        '  artifacts. They are intentionally marked `pending` here rather ',
        '  than copied from the smaller BEIR15 shared sample surface.',
        '',
        '## Configuration',
        '',
        f"- `quality_json`: `{payload['config']['quality_json']}`",
        f"- `sample_reference_json`: "
        f"`{payload['config']['sample_reference_json']}`",
        f"- `bm25_source`: `{payload['config']['bm25_source']}`",
        f"- `dense_json`: `{payload['config']['dense_json']}`",
        f"- `sae_json`: `{payload['config']['sae_json']}`",
        '',
        '## Official Corpus Recall Matrix',
        '',
        '| Dataset | Docs | Queries | BM25s R@100 | BM25s NDCG@10 | '
        'BM25s MAP@100 | BM25s+dense R@100 | BM25s+SAE R@100 | '
        'Dense/SAE official status |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for dataset, row in payload['results'].items():
        bm25 = row['sources']['bm25s']['metrics']
        dense = row['sources']['bm25s_dense']
        sae = row['sources']['bm25s_sae']
        status = f"{dense['status']} / {sae['status']}"
        lines.append(
            f"| `{dataset}` | {fmt_int(row['stats']['documents'])} | "
            f"{fmt_int(row['stats']['queries'])} | "
            f"{fmt_metric(bm25['recall@100'])} | "
            f"{fmt_metric(bm25['ndcg@10'])} | "
            f"{fmt_metric(bm25['map@100'])} | "
            f"{fmt_metric(dense['metrics']['recall@100'] if dense['metrics'] else None)} | "
            f"{fmt_metric(sae['metrics']['recall@100'] if sae['metrics'] else None)} | "
            f"`{status}` |"
        )
    summary = payload['summary']
    bm25_summary = summary['sources']['bm25s']
    dense_summary = summary['sources']['bm25s_dense']
    sae_summary = summary['sources']['bm25s_sae']
    lines.append(
        f"| `macro mean` | {fmt_int(summary['stats']['documents'])} | "
        f"{fmt_int(summary['stats']['queries'])} | "
        f"{fmt_metric(bm25_summary['recall@100'])} | "
        f"{fmt_metric(bm25_summary['ndcg@10'])} | "
        f"{fmt_metric(bm25_summary['map@100'])} | "
        f"{fmt_metric(dense_summary['recall@100'])} | "
        f"{fmt_metric(sae_summary['recall@100'])} | `official columns pending` |"
    )
    lines.extend([
        '',
        '## Sample Reference',
        '',
        'The previous BEIR15 shared sample surface is kept only as a ',
        'reference, because it uses much smaller sampled corpora. These ',
        'values must not be reported as official full-corpus numbers.',
        '',
        '| Source | Sample macro R@100 | Sample macro NDCG@10 | '
        'Sample macro MAP@100 |',
        '| --- | ---: | ---: | ---: |',
    ])
    for source in ['bm25s', 'bm25s_dense', 'bm25s_sae']:
        sample = payload['sample_summary'].get(source)
        lines.append(
            f"| `{source}` | {fmt_metric(sample.get('recall@100') if sample else None)} | "
            f"{fmt_metric(sample.get('ndcg@10') if sample else None)} | "
            f"{fmt_metric(sample.get('map@100') if sample else None)} |"
        )
    lines.extend([
        '',
        '## Missing Official Artifacts',
        '',
        'To fill the pending columns, the next run must generate full official ',
        'BEIR artifacts for each dataset:',
        '',
        '1. Full corpus/query dense embeddings for the selected dense model.',
        '2. Current best balanced SAE atoms/postings for the same full corpus.',
        '3. Per-dataset top-100 evaluations for `bm25s+dense` and ',
        '   `bm25s+sae` against the official qrels.',
        '',
        'Until those artifacts exist, the only valid official full-corpus ',
        'recall column in this report is `bm25s`.',
    ])
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    quality = load_json(args.quality_json)
    if quality is None:
        raise FileNotFoundError(args.quality_json)
    dense = load_json(args.dense_json)
    sae = load_json(args.sae_json)
    sample = load_json(args.sample_reference_json)

    results: dict[str, Any] = {}
    for dataset in args.datasets:
        row = quality['results'][dataset]
        bm25_row = row[args.bm25_source]
        results[dataset] = {
            'stats': {
                'documents': int(row['stats']['documents']),
                'queries': int(row['stats']['queries']),
                'qrels_queries': int(row['stats'].get('qrels_queries', 0)),
            },
            'sources': {
                'bm25s': {
                    'status': 'available',
                    'metrics': metric_block(bm25_row['metrics']),
                },
                'bm25s_dense': source_from_optional(
                    dense,
                    dataset,
                    'bm25s_dense',
                ),
                'bm25s_sae': source_from_optional(
                    sae,
                    dataset,
                    'bm25s_sae',
                ),
            },
        }

    sample_summary: dict[str, Any] = {}
    if sample is not None:
        for source in ['bm25s', 'bm25s_dense', 'bm25s_sae']:
            source_summary = sample.get('summary', {}).get('sources', {}).get(
                source,
                {},
            )
            sample_summary[source] = {
                'recall@100': source_summary.get('recall_at_100'),
                'ndcg@10': source_summary.get('ndcg_at_10'),
                'map@100': source_summary.get('map_at_100'),
            }

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'quality_json': str(args.quality_json),
            'sample_reference_json': str(args.sample_reference_json),
            'bm25_source': args.bm25_source,
            'dense_json': str(args.dense_json) if args.dense_json else None,
            'sae_json': str(args.sae_json) if args.sae_json else None,
            'datasets': args.datasets,
        },
        'results': results,
        'summary': summarize(results),
        'sample_summary': sample_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / 'official_beir_mainline_recall_matrix.json'
    md_path = args.output_dir / 'official_beir_mainline_recall_matrix.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(payload, md_path)
    print(f'wrote {md_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
