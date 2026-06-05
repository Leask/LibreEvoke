#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m150_posthoc_fusion_diagnostic import (  # noqa: E402
    METRIC_KEYS,
    ranking_metrics,
    score_fusion,
)


BASE_SOURCES = (
    'bm25',
    'dense',
    'bm25_dense_score_fusion',
    'sae',
    'bm25_sae_score_fusion',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Grid-search fixed BM25 admission/fusion policies over existing '
            'official BEIR full-corpus ranking artifacts.'
        ),
    )
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', default='all-test')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', nargs='*')
    parser.add_argument(
        '--bm25-weights',
        type=float,
        nargs='+',
        default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0],
    )
    parser.add_argument(
        '--bm25-candidate-limits',
        type=int,
        nargs='+',
        default=[0, 5, 10, 20, 50, 100],
    )
    parser.add_argument(
        '--fusion-modes',
        nargs='+',
        choices=['additive', 'residual', 'excess'],
        default=['additive', 'residual', 'excess'],
    )
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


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


def source_label(
    *,
    mode: str,
    bm25_weight: float,
    bm25_candidate_limit: int,
) -> str:
    return f'{mode}_w{bm25_weight:g}_bm25top{bm25_candidate_limit}'


def ranking_ids(
    ranking: Sequence[Sequence[Any]],
    *,
    top_k: int,
) -> list[str]:
    return [str(doc_id) for doc_id, _score in ranking[:top_k]]


def add_metrics(
    sums: dict[str, dict[str, float]],
    counts: dict[str, int],
    source: str,
    metrics: dict[str, float],
) -> None:
    counts[source] += 1
    target = sums[source]
    for key in METRIC_KEYS:
        target[key] = target.get(key, 0.0) + metrics.get(key, 0.0)


def averaged(
    sums: dict[str, dict[str, float]],
    counts: dict[str, int],
) -> dict[str, dict[str, float]]:
    return {
        source: {
            key: value / counts[source]
            for key, value in metrics.items()
        }
        for source, metrics in sums.items()
        if counts[source] > 0
    }


def average_sources(
    rows: Sequence[dict[str, dict[str, float]]],
) -> dict[str, dict[str, float]]:
    sums: dict[str, dict[str, float]] = defaultdict(dict)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for source, metrics in row.items():
            counts[source] += 1
            for key in METRIC_KEYS:
                sums[source][key] = (
                    sums[source].get(key, 0.0) + metrics.get(key, 0.0)
                )
    return averaged(sums, counts)


def evaluate_dataset(
    rankings: Path,
    *,
    profiles: Sequence[tuple[str, str, float, int]],
    top_k: int,
) -> tuple[dict[str, dict[str, float]], int]:
    sums: dict[str, dict[str, float]] = defaultdict(dict)
    counts: dict[str, int] = defaultdict(int)
    query_count = 0
    for row in read_jsonl(rankings):
        query_count += 1
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        if not relevant:
            continue
        for source in BASE_SOURCES:
            metrics = ranking_metrics(
                ranking_ids(row.get(source) or [], top_k=top_k),
                relevant,
            )
            add_metrics(sums, counts, source, metrics)
        for source, mode, bm25_weight, bm25_limit in profiles:
            ranking = score_fusion(
                row.get('sae') or [],
                row.get('bm25') or [],
                bm25_weight=bm25_weight,
                bm25_candidate_limit=bm25_limit,
                mode=mode,
                top_k=top_k,
            )
            metrics = ranking_metrics(
                [doc_id for doc_id, _score in ranking],
                relevant,
            )
            add_metrics(sums, counts, source, metrics)
    return averaged(sums, counts), query_count


def best_by_metric(
    metrics: dict[str, dict[str, float]],
    *,
    sources: Sequence[str],
) -> dict[str, dict[str, Any]]:
    output = {}
    for metric in METRIC_KEYS:
        source = max(
            sources,
            key=lambda name: metrics.get(name, {}).get(metric, -1.0),
        )
        output[metric] = {
            'source': source,
            'value': metrics[source][metric],
        }
    return output


def format_float(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def build_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M160 Fixed Fusion Grid Search',
        '',
        'This report grid-searches fixed BM25 admission/fusion profiles over '
        'existing official full-corpus rankings. It is a policy diagnostic, '
        'not a trained model.',
        '',
        '## Macro Best',
        '',
        '| Metric | Source | Value |',
        '| --- | --- | ---: |',
    ]
    for metric, best in payload['macro_best'].items():
        lines.append(
            f"| `{metric}` | `{best['source']}` | "
            f"{format_float(best['value'])} |"
        )
    lines.extend([
        '',
        '## Macro Key Sources',
        '',
        '| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    macro = payload['macro']
    key_sources = payload['key_sources']
    for source in key_sources:
        row = macro.get(source, {})
        if row:
            lines.append(
                f"| `{source}` | {format_float(row.get('recall@20'))} | "
                f"{format_float(row.get('recall@100'))} | "
                f"{format_float(row.get('mrr@20'))} | "
                f"{format_float(row.get('ndcg@10'))} | "
                f"{format_float(row.get('map@100'))} |"
            )
    lines.extend([
        '',
        '## Per Dataset Best',
        '',
        '| Dataset | Best R@100 | R@100 | Best NDCG@10 | NDCG@10 | '
        'Best MAP@100 | MAP@100 |',
        '| --- | --- | ---: | --- | ---: | --- | ---: |',
    ])
    for dataset, best in sorted(payload['by_dataset_best'].items()):
        lines.append(
            f"| `{dataset}` | `{best['recall@100']['source']}` | "
            f"{format_float(best['recall@100']['value'])} | "
            f"`{best['ndcg@10']['source']}` | "
            f"{format_float(best['ndcg@10']['value'])} | "
            f"`{best['map@100']['source']}` | "
            f"{format_float(best['map@100']['value'])} |"
        )
    if payload['missing']:
        lines.extend(['', 'Missing requested datasets:', ''])
        lines.extend(f"- `{dataset}`" for dataset in payload['missing'])
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = args.datasets or discover_datasets(args.root, args.split)
    profiles = [
        (
            source_label(
                mode=mode,
                bm25_weight=weight,
                bm25_candidate_limit=limit,
            ),
            mode,
            weight,
            limit,
        )
        for mode in args.fusion_modes
        for weight in args.bm25_weights
        for limit in args.bm25_candidate_limits
    ]
    profile_sources = [source for source, _mode, _weight, _limit in profiles]
    all_sources = list(BASE_SOURCES) + profile_sources
    by_dataset: dict[str, dict[str, dict[str, float]]] = {}
    query_counts: dict[str, int] = {}
    missing = []
    for dataset in datasets:
        rankings = (
            args.root / args.split / dataset / 'eval'
            / 'm110_full_corpus_rankings.jsonl'
        )
        if not rankings.exists():
            missing.append(dataset)
            continue
        by_dataset[dataset], query_counts[dataset] = evaluate_dataset(
            rankings,
            profiles=profiles,
            top_k=args.top_k,
        )

    macro = average_sources(list(by_dataset.values()))
    macro_best = best_by_metric(macro, sources=all_sources)
    by_dataset_best = {
        dataset: best_by_metric(metrics, sources=all_sources)
        for dataset, metrics in by_dataset.items()
    }
    key_sources = list(dict.fromkeys([
        'bm25',
        'dense',
        'bm25_dense_score_fusion',
        'sae',
        'bm25_sae_score_fusion',
        macro_best['recall@100']['source'],
        macro_best['mrr@20']['source'],
        macro_best['ndcg@10']['source'],
        macro_best['map@100']['source'],
    ]))
    payload = {
        'by_dataset': by_dataset,
        'by_dataset_best': by_dataset_best,
        'config': {
            'bm25_candidate_limits': args.bm25_candidate_limits,
            'bm25_weights': args.bm25_weights,
            'fusion_modes': args.fusion_modes,
            'root': str(args.root),
            'split': args.split,
            'top_k': args.top_k,
        },
        'key_sources': key_sources,
        'macro': macro,
        'macro_best': macro_best,
        'missing': missing,
        'query_counts': query_counts,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm160_fusion_grid_search.json', payload)
    (args.output_dir / 'm160_fusion_grid_search.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'macro_best': macro_best,
        'missing': missing,
        'output_dir': str(args.output_dir),
        'query_counts': query_counts,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
