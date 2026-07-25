#!/usr/bin/env python3
"""Compile native M603 baseline/P1 eval JSON into one surface matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


METRIC_KEYS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'dense_overlap_at_100',
    'candidate_upper_bound',
)
DEFAULT_SOURCES = 'M549U,P1-a010,P1-a0125'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compile native M603 fixed-alpha surface matrix.',
    )
    parser.add_argument('--surface', required=True)
    parser.add_argument('--datasets', required=True)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument('--sources', default=DEFAULT_SOURCES)
    parser.add_argument(
        '--seen-datasets',
        default='',
        help=(
            'Comma-separated datasets that were used for P1/M549U/M601 '
            'training, debugging, alpha selection, or route selection. These '
            'rows are regression evidence, not clean promotion evidence.'
        ),
    )
    parser.add_argument(
        '--clean-heldout-datasets',
        default='',
        help='Comma-separated datasets reserved as clean heldout evidence.',
    )
    parser.add_argument(
        '--default-split',
        choices=('unknown', 'seen_regression', 'clean_heldout'),
        default='unknown',
        help='Split label for datasets not listed in either split argument.',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def query_set_identity(query_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not query_rows:
        return None
    query_ids = sorted(str(row.get('query_id')) for row in query_rows)
    digest = hashlib.sha256()
    for query_id in query_ids:
        digest.update(query_id.encode('utf-8'))
        digest.update(b'\0')
    return {
        'query_count': len(query_ids),
        'query_ids_sha256': digest.hexdigest(),
    }


def extract_query_set(
    payload: dict[str, Any],
    row: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    source = row if row is not None else payload
    if isinstance(source.get('query_rows'), list):
        return query_set_identity(source['query_rows'])
    if isinstance(source.get('query_set'), dict):
        query_set = source['query_set']
        if query_set.get('query_ids_sha256'):
            return {
                'query_count': int(query_set.get('query_count', 0)),
                'query_ids_sha256': str(query_set['query_ids_sha256']),
            }
    summary = source.get('summary') if isinstance(source, dict) else None
    if isinstance(summary, dict) and summary.get('query_ids_sha256'):
        return {
            'query_count': int(summary.get('query_count', 0)),
            'query_ids_sha256': str(summary['query_ids_sha256']),
        }
    return None


def source_label(source: str) -> str:
    aliases = {
        'bm25': 'BM25',
        'dense': 'dense',
    }
    return aliases.get(source, source)


def load_baselines(
    *,
    baseline_root: Path,
    dataset: str,
    split: str,
) -> list[dict[str, Any]]:
    path = baseline_root / dataset / 'baselines.json'
    payload = read_json(path)
    rows = []
    for row in payload['rows']:
        source = source_label(str(row['source']))
        rows.append({
            'dataset': dataset,
            'path': str(path),
            'query_set': extract_query_set(payload, row),
            'split': split,
            'source': source,
            'status': 'ok',
            'summary': row['summary'],
        })
    return rows


def load_native_sources(
    *,
    dataset: str,
    eval_root: Path,
    sources: list[str],
    split: str,
    surface: str,
) -> list[dict[str, Any]]:
    rows = []
    for source in sources:
        path = eval_root / surface / dataset / source / 'eval.json'
        payload = read_json(path)
        rows.append({
            'dataset': dataset,
            'path': str(path),
            'query_set': extract_query_set(payload),
            'split': split,
            'source': source,
            'status': 'ok',
            'summary': payload['summary'],
        })
    return rows


def numeric_mean(values: list[Any]) -> float | None:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, int | float) and value is not None
    ]
    if not numeric:
        return None
    return sum(numeric) / float(len(numeric))


def macro_by_source(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row['source']), []).append(row)

    macro = {}
    for source, source_rows in grouped.items():
        summary: dict[str, Any] = {
            'dataset_count': len(source_rows),
            'query_count': sum(
                int(row['summary'].get('query_count', 0))
                for row in source_rows
            ),
        }
        for key in METRIC_KEYS:
            summary[key] = numeric_mean([
                row['summary'].get(key)
                for row in source_rows
            ])
        macro[source] = summary
    return macro


def split_map(args: argparse.Namespace) -> dict[str, str]:
    seen = set(parse_csv(args.seen_datasets))
    clean = set(parse_csv(args.clean_heldout_datasets))
    overlap = sorted(seen & clean)
    if overlap:
        raise ValueError(f'datasets cannot be both seen and heldout: {overlap}')
    mapping = {dataset: 'seen_regression' for dataset in seen}
    mapping.update({dataset: 'clean_heldout' for dataset in clean})
    return mapping


def dataset_split(
    dataset: str,
    *,
    default_split: str,
    splits: dict[str, str],
) -> str:
    return splits.get(dataset, default_split)


def macro_by_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        'all': macro_by_source(rows),
    }
    for split in ('seen_regression', 'clean_heldout', 'unknown'):
        split_rows = [
            row
            for row in rows
            if row.get('split') == split
        ]
        result[split] = macro_by_source(split_rows) if split_rows else {}
    return result


def query_count_consistency(
    macro: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    query_counts = {
        source: int(row.get('query_count', 0))
        for source, row in macro.items()
    }
    nonzero = [
        count
        for count in query_counts.values()
        if count > 0
    ]
    min_count = min(nonzero) if nonzero else 0
    max_count = max(nonzero) if nonzero else 0
    return {
        'consistent': min_count == max_count,
        'max_query_count': max_count,
        'min_query_count': min_count,
        'query_counts': query_counts,
    }


def query_identity_consistency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    datasets = sorted({str(row['dataset']) for row in rows})
    by_dataset: dict[str, Any] = {}
    missing = []
    mismatched = []
    for dataset in datasets:
        dataset_rows = [
            row
            for row in rows
            if row['dataset'] == dataset
        ]
        source_hashes = {}
        source_counts = {}
        missing_sources = []
        for row in dataset_rows:
            query_set = row.get('query_set')
            source = str(row['source'])
            if not query_set:
                missing_sources.append(source)
                continue
            source_hashes[source] = str(query_set['query_ids_sha256'])
            source_counts[source] = int(query_set.get('query_count', 0))
        unique_hashes = sorted(set(source_hashes.values()))
        dataset_ok = not missing_sources and len(unique_hashes) <= 1
        by_dataset[dataset] = {
            'consistent': dataset_ok,
            'missing_sources': missing_sources,
            'query_counts': source_counts,
            'query_hashes': source_hashes,
        }
        if missing_sources:
            missing.append({
                'dataset': dataset,
                'sources': missing_sources,
            })
        if len(unique_hashes) > 1:
            mismatched.append({
                'dataset': dataset,
                'query_hashes': source_hashes,
            })
    return {
        'by_dataset': by_dataset,
        'checked': not missing,
        'consistent': not missing and not mismatched,
        'missing': missing,
        'mismatched': mismatched,
    }


def recommendation(macro: dict[str, dict[str, Any]]) -> str:
    a010 = macro.get('P1-a010')
    a0125 = macro.get('P1-a0125')
    if a010 is None or a0125 is None:
        return 'keep P1-a010 as frozen default; fixed-alpha rows incomplete.'

    ndcg_better = (
        float(a0125.get('ndcg_at_10') or 0.0)
        > float(a010.get('ndcg_at_10') or 0.0)
    )
    recall_ok = (
        float(a0125.get('recall_at_100') or 0.0)
        >= float(a010.get('recall_at_100') or 0.0)
    )
    mrr_ok = (
        float(a0125.get('mrr_at_20') or 0.0)
        >= float(a010.get('mrr_at_20') or 0.0)
    )
    if ndcg_better and recall_ok and mrr_ok:
        return 'promote P1-a0125 as fixed candidate on this surface.'
    return 'keep P1-a010 as frozen P1 default on this surface.'


def split_recommendation(payload: dict[str, Any]) -> str:
    clean_macro = payload['macro_by_split'].get('clean_heldout') or {}
    if clean_macro:
        return recommendation(clean_macro)
    return (
        'do not make a clean promotion claim: no clean-heldout native rows '
        'are present in this matrix.'
    )


def metric_cell(value: Any) -> str:
    if value is None:
        return '-'
    return f'{float(value):.6f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M603 Native Surface Matrix',
        '',
        f"- Surface: `{payload['surface']}`",
        f"- Datasets: `{', '.join(payload['datasets'])}`",
        f"- Recommendation: {payload['recommendation']}",
    ]
    consistency = payload.get('query_count_consistency', {})
    if consistency and not consistency.get('consistent', True):
        lines.extend([
            (
                '- Warning: source query counts differ; this matrix is not an '
                'apples-to-apples promotion surface.'
            ),
        ])
    identity = payload.get('query_identity_consistency', {})
    if identity and not identity.get('consistent', True):
        lines.extend([
            (
                '- Warning: source query identities differ or are missing; '
                'this matrix is not a same-query promotion surface.'
            ),
        ])
    lines.extend([
        '',
        '## Macro',
        '',
        '| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | '
        'MRR@20 | O@100 | CUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source, row in payload['macro'].items():
        lines.append(
            f'| `{source}` | {row["dataset_count"]} | '
            f'{row["query_count"]} | '
            f'{metric_cell(row.get("ndcg_at_10"))} | '
            f'{metric_cell(row.get("map_at_100"))} | '
            f'{metric_cell(row.get("recall_at_100"))} | '
            f'{metric_cell(row.get("mrr_at_20"))} | '
            f'{metric_cell(row.get("dense_overlap_at_100"))} | '
            f'{metric_cell(row.get("candidate_upper_bound"))} |'
        )

    lines.extend([
        '',
        '## Evaluation Split Macros',
        '',
        'Rows are split so previously used datasets are regression evidence, '
        'not clean promotion evidence.',
        '',
    ])
    for split, split_macro in payload['macro_by_split'].items():
        if split == 'all':
            continue
        lines.extend([
            f'### {split}',
            '',
        ])
        if not split_macro:
            lines.extend(['No rows.', ''])
            continue
        lines.extend([
            '| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | '
            'MRR@20 | O@100 | CUB |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for source, row in split_macro.items():
            lines.append(
                f'| `{source}` | {row["dataset_count"]} | '
                f'{row["query_count"]} | '
                f'{metric_cell(row.get("ndcg_at_10"))} | '
                f'{metric_cell(row.get("map_at_100"))} | '
                f'{metric_cell(row.get("recall_at_100"))} | '
                f'{metric_cell(row.get("mrr_at_20"))} | '
                f'{metric_cell(row.get("dense_overlap_at_100"))} | '
                f'{metric_cell(row.get("candidate_upper_bound"))} |'
            )
        lines.append('')

    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Split | Source | Queries | NDCG@10 | MAP@100 | R@100 | '
        'MRR@20 | O@100 | CUB |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['rows']:
        summary = row['summary']
        lines.append(
            f'| `{row["dataset"]}` | `{row["split"]}` | '
            f'`{row["source"]}` | '
            f'{summary.get("query_count", 0)} | '
            f'{metric_cell(summary.get("ndcg_at_10"))} | '
            f'{metric_cell(summary.get("map_at_100"))} | '
            f'{metric_cell(summary.get("recall_at_100"))} | '
            f'{metric_cell(summary.get("mrr_at_20"))} | '
            f'{metric_cell(summary.get("dense_overlap_at_100"))} | '
            f'{metric_cell(summary.get("candidate_upper_bound"))} |'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def compile_surface(args: argparse.Namespace) -> dict[str, Any]:
    datasets = parse_csv(args.datasets)
    sources = parse_csv(args.sources)
    splits = split_map(args)
    if not datasets:
        raise ValueError('--datasets must not be empty')
    if not sources:
        raise ValueError('--sources must not be empty')

    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        split = dataset_split(
            dataset,
            default_split=args.default_split,
            splits=splits,
        )
        rows.extend(load_baselines(
            baseline_root=args.baseline_root,
            dataset=dataset,
            split=split,
        ))
        rows.extend(load_native_sources(
            dataset=dataset,
            eval_root=args.eval_root,
            sources=sources,
            split=split,
            surface=args.surface,
        ))

    macro = macro_by_source(rows)
    payload = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'datasets': datasets,
        'evaluation_splits': {
            'clean_heldout_datasets': parse_csv(args.clean_heldout_datasets),
            'default_split': args.default_split,
            'seen_datasets': parse_csv(args.seen_datasets),
        },
        'macro': macro,
        'macro_by_split': macro_by_split(rows),
        'manifest': {
            'baseline_source': 'native PostgreSQL BM25 and VectorChord',
            'native_source': (
                'ii42_index_semantic_query_internal plus hybrid fusion'
            ),
            'schema': 'm603_native_surface_matrix_v2',
        },
        'query_count_consistency': query_count_consistency(macro),
        'query_identity_consistency': query_identity_consistency(rows),
        'recommendation': recommendation(macro),
        'rows': rows,
        'surface': args.surface,
    }
    payload['clean_recommendation'] = split_recommendation(payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = compile_surface(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'json': str(args.output_json),
        'clean_recommendation': payload['clean_recommendation'],
        'macro': payload['macro'],
        'recommendation': payload['recommendation'],
        'report': str(args.output_md),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
