#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = (
    Path('results')
    / 'sae'
    / 'official-beir-mainline-recall-current'
)
DEFAULT_QUALITY_JSON = (
    Path('docs')
    / 'performance'
    / 'data'
    / 'diagnostics'
    / 'pg18-beir-quality-matrix-current-2026-05-06.json'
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
METRICS = [
    'recall@20',
    'recall@100',
    'mrr@20',
    'ndcg@10',
    'map@100',
]
SOURCE_MAP = {
    'bm25s': 'bm25',
    'bm25s_dense': 'bm25_dense_score_fusion',
    'bm25s_sae': 'bm25_sae_score_fusion',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Collect official full-corpus BEIR BM25/dense/SAE matrices.',
    )
    parser.add_argument(
        '--root',
        type=Path,
        required=True,
        help='Root containing split/dataset/eval/m110_full_corpus_index_eval.json.',
    )
    parser.add_argument(
        '--split',
        action='append',
        default=[],
        help='Split name to collect. Can be repeated.',
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--quality-json', type=Path, default=DEFAULT_QUALITY_JSON)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def source_metrics(
    payload: dict[str, Any] | None,
    source: str,
) -> dict[str, float] | None:
    if payload is None:
        return None
    metrics = payload.get('metrics', {}).get(SOURCE_MAP[source])
    if metrics is None:
        return None
    return {key: float(metrics[key]) for key in METRICS if key in metrics}


def collect_split(
    *,
    official_quality: dict[str, Any] | None,
    root: Path,
    split: str,
    datasets: list[str],
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for dataset in datasets:
        dataset_root = root / split / dataset
        summary = load_json(dataset_root / 'official_prepare_summary.json')
        eval_payload = load_json(
            dataset_root / 'eval' / 'm110_full_corpus_index_eval.json',
        )
        official_stats = {}
        if official_quality is not None:
            official_stats = (
                official_quality.get('results', {})
                .get(dataset, {})
                .get('stats', {})
            )
        rows[dataset] = {
            'eval_path': str(
                dataset_root / 'eval' / 'm110_full_corpus_index_eval.json',
            ),
            'sources': {
                name: {
                    'metrics': source_metrics(eval_payload, name),
                    'status': 'available'
                    if source_metrics(eval_payload, name) is not None
                    else 'pending',
                }
                for name in SOURCE_MAP
            },
            'stats': {
                'documents': int(
                    (summary or {}).get(
                        'documents',
                        official_stats.get('documents', 0),
                    ),
                ),
                'excluded_query_ids': int(
                    (summary or {}).get('excluded_query_ids', 0),
                ),
                'qrels': int((summary or {}).get('qrels', 0)),
                'qrels_queries': int(
                    (summary or {}).get(
                        'qrels_queries',
                        official_stats.get('qrels_queries', 0),
                    ),
                ),
                'total_queries': int(
                    (summary or {}).get(
                        'total_queries',
                        official_stats.get('queries', 0),
                    ),
                ),
            },
        }
    return {
        'results': rows,
        'split': split,
        'summary': summarize(rows),
    }


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def summarize(rows: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {
        'datasets': len(rows),
        'documents': sum(row['stats']['documents'] for row in rows.values()),
        'qrels_queries': sum(
            row['stats']['qrels_queries'] for row in rows.values()
        ),
        'sources': {},
    }
    for source in SOURCE_MAP:
        output['sources'][source] = {}
        for metric in METRICS:
            values = [
                row['sources'][source]['metrics'][metric]
                for row in rows.values()
                if row['sources'][source]['metrics'] is not None
            ]
            output['sources'][source][metric] = mean(values)
    return output


def fmt_int(value: int) -> str:
    return f'{value:,}'


def fmt_float(value: float | None) -> str:
    if value is None:
        return 'pending'
    return f'{value:.4f}'


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    split = payload['split']
    lines = [
        f'# Official BEIR Mainline Recall Matrix: {split}',
        '',
        'Corpus scope: full official BEIR corpus for each dataset.',
        '',
        'Evaluation scope:',
        '',
        '- `all-test`: official `qrels/test.tsv` queries.',
        '- `strict-heldout`: official test queries after excluding query ids ',
        '  seen in supervised M130 training qrels.',
        '',
        '| Dataset | Docs | Eval queries | Excluded train queries | '
        'BM25s R@100 | BM25s+dense R@100 | BM25s+SAE R@100 | '
        'BM25s NDCG@10 | BM25s+dense NDCG@10 | BM25s+SAE NDCG@10 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for dataset, row in payload['results'].items():
        stats = row['stats']
        bm25 = row['sources']['bm25s']['metrics']
        dense = row['sources']['bm25s_dense']['metrics']
        sae = row['sources']['bm25s_sae']['metrics']
        lines.append(
            f"| `{dataset}` | {fmt_int(stats['documents'])} | "
            f"{fmt_int(stats['qrels_queries'])} | "
            f"{fmt_int(stats['excluded_query_ids'])} | "
            f"{fmt_float(metric(bm25, 'recall@100'))} | "
            f"{fmt_float(metric(dense, 'recall@100'))} | "
            f"{fmt_float(metric(sae, 'recall@100'))} | "
            f"{fmt_float(metric(bm25, 'ndcg@10'))} | "
            f"{fmt_float(metric(dense, 'ndcg@10'))} | "
            f"{fmt_float(metric(sae, 'ndcg@10'))} |"
        )
    summary = payload['summary']
    lines.extend([
        '',
        '## Macro Mean',
        '',
        '| Source | R@20 | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source in ['bm25s', 'bm25s_dense', 'bm25s_sae']:
        values = summary['sources'][source]
        lines.append(
            f"| `{source}` | {fmt_float(values['recall@20'])} | "
            f"{fmt_float(values['recall@100'])} | "
            f"{fmt_float(values['mrr@20'])} | "
            f"{fmt_float(values['ndcg@10'])} | "
            f"{fmt_float(values['map@100'])} |"
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric(values: dict[str, float] | None, key: str) -> float | None:
    if values is None:
        return None
    return values.get(key)


def main() -> int:
    args = parse_args()
    splits = args.split or ['all-test', 'strict-heldout']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = {
        'config': {
            'datasets': args.datasets,
            'root': str(args.root),
            'splits': splits,
        },
        'splits': {},
    }
    official_quality = load_json(args.quality_json)
    for split in splits:
        payload = collect_split(
            official_quality=official_quality,
            root=args.root,
            split=split,
            datasets=args.datasets,
        )
        combined['splits'][split] = payload
        safe_split = split.replace('/', '_')
        render_markdown(
            payload,
            args.output_dir / f'official_beir_{safe_split}_matrix.md',
        )
        (args.output_dir / f'official_beir_{safe_split}_matrix.json').write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    (args.output_dir / 'official_beir_mainline_matrices.json').write_text(
        json.dumps(combined, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
