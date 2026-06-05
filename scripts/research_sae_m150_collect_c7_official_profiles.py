#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m150_c7_fusion_policy import (  # noqa: E402
    METRIC_KEYS,
    Profile,
    average,
    format_float,
    profile_rows,
    read_jsonl,
)


DEFAULT_PROFILES = (
    Profile('rank_boost', 0.05, 100),
    Profile('ndcg_boost', 0.1, 100),
    Profile('recall_boost', 0.2, 20),
    Profile('recall20_boost', 0.35, 10),
    Profile('fixed_balanced_residual_w0.5_bm25top100', 0.5, 100, 'residual'),
    Profile('fixed_recall_excess_w0.3_bm25top100', 0.3, 100, 'excess'),
    Profile('fixed_r20_residual_w0.75_bm25top50', 0.75, 50, 'residual'),
)
DEFAULT_SOURCES = (
    'bm25',
    'dense',
    'bm25_dense_score_fusion',
    'sae',
    'bm25_sae_score_fusion',
    'rank_boost',
    'ndcg_boost',
    'recall_boost',
    'recall20_boost',
    'fixed_balanced_residual_w0.5_bm25top100',
    'fixed_recall_excess_w0.3_bm25top100',
    'fixed_r20_residual_w0.75_bm25top50',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Collect C7 fixed BM25+SAE profiles over official BEIR '
            'full-corpus ranking artifacts.'
        ),
    )
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', default='all-test')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--datasets', nargs='*')
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def discover_datasets(root: Path, split: str) -> list[str]:
    split_root = root / split
    if not split_root.exists():
        return []
    return sorted(
        path.name
        for path in split_root.iterdir()
        if (path / 'eval' / 'm110_full_corpus_rankings.jsonl').exists()
    )


def dataset_metrics(
    rankings: Path,
    *,
    top_k: int,
) -> tuple[dict[str, dict[str, float]], int]:
    rows = list(read_jsonl(rankings))
    per_source = profile_rows(rows, DEFAULT_PROFILES, top_k=top_k)
    metrics = {
        source: average(source_rows)
        for source, source_rows in per_source.items()
        if source in DEFAULT_SOURCES
    }
    return metrics, len(rows)


def macro_average(
    by_dataset: dict[str, dict[str, dict[str, float]]],
    source: str,
) -> dict[str, float]:
    rows = [
        metrics[source]
        for metrics in by_dataset.values()
        if source in metrics
    ]
    return average(rows)


def metric_delta(
    metrics: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        key: metrics.get(key, 0.0) - baseline.get(key, 0.0)
        for key in METRIC_KEYS
    }


def best_source(
    macro: dict[str, dict[str, float]],
    sources: Sequence[str],
    metric: str,
) -> str:
    return max(sources, key=lambda source: macro[source].get(metric, 0.0))


def table_header() -> list[str]:
    return [
        '| Dataset | Source | Recall@20 | Recall@100 | MRR@20 | '
        'NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]


def table_row(
    dataset: str,
    source: str,
    metrics: dict[str, float],
) -> str:
    return (
        f'| `{dataset}` | `{source}` | '
        f"{format_float(metrics.get('recall@20'))} | "
        f"{format_float(metrics.get('recall@100'))} | "
        f"{format_float(metrics.get('mrr@20'))} | "
        f"{format_float(metrics.get('ndcg@10'))} | "
        f"{format_float(metrics.get('map@100'))} |"
    )


def build_report(payload: dict[str, Any]) -> str:
    sources = list(DEFAULT_SOURCES)
    macro = payload['macro']
    lines = [
        '# M150 C7 Official Profile Gate',
        '',
        'This report re-scores existing official BEIR full-corpus ranking '
        'artifacts with C7 fixed BM25+SAE fusion profiles. It does not '
        'retrain a model and it does not sample the corpus.',
        '',
        '## Macro',
        '',
        *table_header(),
    ]
    for source in sources:
        if source in macro:
            lines.append(table_row('macro', source, macro[source]))
    lines.extend([
        '',
        '## Macro Delta vs Dense',
        '',
        *table_header(),
    ])
    dense = macro.get('dense', {})
    for source in sources:
        if source != 'dense' and source in macro:
            lines.append(table_row('macro_delta', source, metric_delta(
                macro[source],
                dense,
            )))
    lines.extend([
        '',
        '## Per Dataset',
        '',
        *table_header(),
    ])
    for dataset, metrics in sorted(payload['by_dataset'].items()):
        for source in sources:
            if source in metrics:
                lines.append(table_row(dataset, source, metrics[source]))
    lines.extend([
        '',
        '## Inputs',
        '',
    ])
    for dataset, meta in sorted(payload['datasets'].items()):
        config = meta.get('config') or {}
        lines.append(
            f"- `{dataset}`: queries={meta['query_count']}, "
            f"checkpoint=`{config.get('checkpoint', '')}`, "
            f"doc_k={config.get('doc_active_k', '')}, "
            f"query_k={config.get('query_active_k', '')}, "
            f"max_df={config.get('max_df_ratio', '')}"
        )
    if payload['missing']:
        lines.extend(['', 'Missing requested datasets:', ''])
        lines.extend(f"- `{dataset}`" for dataset in payload['missing'])
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = args.datasets or discover_datasets(args.root, args.split)
    by_dataset: dict[str, dict[str, dict[str, float]]] = {}
    dataset_meta: dict[str, dict[str, Any]] = {}
    missing = []
    for dataset in datasets:
        dataset_root = args.root / args.split / dataset
        eval_root = dataset_root / 'eval'
        rankings = eval_root / 'm110_full_corpus_rankings.jsonl'
        if not rankings.exists():
            missing.append(dataset)
            continue
        metrics, query_count = dataset_metrics(rankings, top_k=args.top_k)
        by_dataset[dataset] = metrics
        eval_payload = read_json(eval_root / 'm110_full_corpus_index_eval.json')
        dataset_meta[dataset] = {
            'eval_json': str(eval_root / 'm110_full_corpus_index_eval.json'),
            'query_count': query_count,
            'rankings': str(rankings),
            'config': eval_payload.get('config') or {},
        }

    macro = {
        source: macro_average(by_dataset, source)
        for source in DEFAULT_SOURCES
        if any(source in metrics for metrics in by_dataset.values())
    }
    payload = {
        'by_dataset': by_dataset,
        'config': {
            'root': str(args.root),
            'split': args.split,
            'top_k': args.top_k,
        },
        'datasets': dataset_meta,
        'macro': macro,
        'macro_best': {
            metric: best_source(macro, list(macro), metric)
            for metric in METRIC_KEYS
            if macro
        },
        'missing': missing,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm150_c7_official_profiles.json', payload)
    (args.output_dir / 'm150_c7_official_profiles.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'macro': macro,
        'macro_best': payload['macro_best'],
        'missing': missing,
        'output_dir': str(args.output_dir),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
