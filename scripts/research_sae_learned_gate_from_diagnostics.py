#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import write_json


DEFAULT_INPUT = (
    Path('results')
    / 'sae'
    / 'text-atoms'
    / 'full15-gap-adaptive-gate'
    / 'gap_adaptive_gate.json'
)
DEFAULT_OUTPUT_DIR = (
    Path('results')
    / 'sae'
    / 'text-atoms'
    / 'full15-learned-adaptive-gate'
)

FEATURES = [
    'query_tokens',
    'query_chars',
    'query_atom_norm',
    'query_atom_max',
    'query_atom_mean',
    'bm25_top1',
    'bm25_top5_mean',
    'bm25_top10_mean',
    'bm25_top1_to_top10',
]
METRICS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate simple learned student-weight gates from an existing '
            'SAE gap diagnostics payload without rerunning rankings.'
        ),
    )
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--knn-k', type=int, default=25)
    return parser.parse_args()


def feature_vector(row: dict[str, Any], features: Sequence[str]) -> list[float]:
    values = row['features']
    return [float(values[name]) for name in features]


def standardizer(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
) -> tuple[list[float], list[float]]:
    columns = list(zip(*(feature_vector(row, features) for row in rows)))
    means = [statistics.fmean(column) for column in columns]
    stds = []
    for mean, column in zip(means, columns):
        variance = statistics.fmean((value - mean) ** 2 for value in column)
        stds.append(math.sqrt(variance) or 1.0)
    return means, stds


def scaled_vector(
    row: dict[str, Any],
    *,
    features: Sequence[str],
    means: Sequence[float],
    stds: Sequence[float],
) -> list[float]:
    values = feature_vector(row, features)
    return [
        (value - mean) / std
        for value, mean, std in zip(values, means, stds)
    ]


def best_source(row: dict[str, Any], sources: Sequence[str], metric: str) -> str:
    return max(
        sources,
        key=lambda source: float(row['metrics'][source][metric]),
    )


def distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def train_centroids(
    rows: Sequence[dict[str, Any]],
    *,
    sources: Sequence[str],
    metric: str,
    features: Sequence[str],
    means: Sequence[float],
    stds: Sequence[float],
) -> dict[str, list[float]]:
    grouped: dict[str, list[list[float]]] = defaultdict(list)
    for row in rows:
        label = best_source(row, sources, metric)
        grouped[label].append(
            scaled_vector(row, features=features, means=means, stds=stds)
        )
    centroids: dict[str, list[float]] = {}
    for label, vectors in grouped.items():
        columns = list(zip(*vectors))
        centroids[label] = [statistics.fmean(column) for column in columns]
    return centroids


def predict_centroid(
    row: dict[str, Any],
    *,
    centroids: dict[str, list[float]],
    features: Sequence[str],
    means: Sequence[float],
    stds: Sequence[float],
) -> str:
    vector = scaled_vector(row, features=features, means=means, stds=stds)
    return min(
        centroids,
        key=lambda label: distance(vector, centroids[label]),
    )


def predict_knn(
    row: dict[str, Any],
    *,
    train_vectors: Sequence[tuple[list[float], str]],
    features: Sequence[str],
    means: Sequence[float],
    stds: Sequence[float],
    k: int,
) -> str:
    vector = scaled_vector(row, features=features, means=means, stds=stds)
    nearest = sorted(
        (
            (distance(vector, train_vector), label)
            for train_vector, label in train_vectors
        ),
        key=lambda item: item[0],
    )[:k]
    votes: Counter[str] = Counter()
    for dist, label in nearest:
        votes[label] += 1.0 / max(dist, 1.0e-6)
    return votes.most_common(1)[0][0]


def evaluate_predictions(
    rows: Sequence[dict[str, Any]],
    predictions: Sequence[str],
) -> dict[str, float]:
    output: dict[str, float] = {}
    for metric in METRICS:
        values = [
            float(row['metrics'][source][metric])
            for row, source in zip(rows, predictions)
        ]
        output[metric] = statistics.fmean(values) if values else 0.0
    return output


def dataset_macro(items: Sequence[dict[str, Any]]) -> dict[str, float]:
    return {
        metric: statistics.fmean(
            float(item['metrics'][metric])
            for item in items
        )
        for metric in METRICS
    }


def evaluate_lodo(
    *,
    rows: Sequence[dict[str, Any]],
    datasets: Sequence[str],
    sources: Sequence[str],
    metric: str,
    knn_k: int,
) -> dict[str, Any]:
    fixed_items = []
    centroid_items = []
    knn_items = []
    for dataset in datasets:
        train_rows = [row for row in rows if row['dataset'] != dataset]
        test_rows = [row for row in rows if row['dataset'] == dataset]
        if not train_rows or not test_rows:
            continue

        means, stds = standardizer(train_rows, FEATURES)
        fixed_source = max(
            sources,
            key=lambda source: statistics.fmean(
                float(row['metrics'][source][metric])
                for row in train_rows
            ),
        )
        fixed_predictions = [fixed_source for _row in test_rows]

        centroids = train_centroids(
            train_rows,
            sources=sources,
            metric=metric,
            features=FEATURES,
            means=means,
            stds=stds,
        )
        centroid_predictions = [
            predict_centroid(
                row,
                centroids=centroids,
                features=FEATURES,
                means=means,
                stds=stds,
            )
            for row in test_rows
        ]

        train_vectors = [
            (
                scaled_vector(row, features=FEATURES, means=means, stds=stds),
                best_source(row, sources, metric),
            )
            for row in train_rows
        ]
        knn_predictions = [
            predict_knn(
                row,
                train_vectors=train_vectors,
                features=FEATURES,
                means=means,
                stds=stds,
                k=knn_k,
            )
            for row in test_rows
        ]

        fixed_items.append(
            {
                'dataset': dataset,
                'source_counts': dict(Counter(fixed_predictions)),
                'metrics': evaluate_predictions(test_rows, fixed_predictions),
            }
        )
        centroid_items.append(
            {
                'dataset': dataset,
                'source_counts': dict(Counter(centroid_predictions)),
                'metrics': evaluate_predictions(test_rows, centroid_predictions),
            }
        )
        knn_items.append(
            {
                'dataset': dataset,
                'source_counts': dict(Counter(knn_predictions)),
                'metrics': evaluate_predictions(test_rows, knn_predictions),
            }
        )

    return {
        'metric': metric,
        'fixed': {
            'datasets': fixed_items,
            'macro_mean': dataset_macro(fixed_items),
        },
        'centroid': {
            'datasets': centroid_items,
            'macro_mean': dataset_macro(centroid_items),
        },
        'knn': {
            'datasets': knn_items,
            'macro_mean': dataset_macro(knn_items),
        },
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Learned Adaptive Gate Report',
        '',
        'This report reuses existing per-query diagnostics and does not rerun '
        'ranking. Gates are evaluated with leave-one-dataset-out splits.',
        '',
        '## Leave-One-Dataset-Out',
        '',
    ]
    for metric, result in payload['leave_one_dataset_out'].items():
        lines.extend(
            [
                f'### Optimizing `{metric}`',
                '',
                '| Gate | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
                '| --- | ---: | ---: | ---: | ---: |',
            ]
        )
        for gate in ['fixed', 'centroid', 'knn']:
            row = result[gate]['macro_mean']
            lines.append(
                f'| `{gate}` | {row["recall@100"]:.4f} | '
                f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
                f'{row["map@100"]:.4f} |'
            )
        lines.append('')

    lines.extend(
        [
            '## Interpretation',
            '',
            '- `fixed` is the best single student weight selected on the '
            'training datasets.',
            '- `centroid` predicts the per-query oracle weight from normalized '
            'query/BM25/atom diagnostics.',
            '- `knn` is a local non-parametric gate over the same diagnostics.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(args.input.read_text(encoding='utf-8'))
    rows = payload['query_rows']
    datasets = payload['config']['datasets']
    sources = [
        source
        for source in payload['source_means']
        if source.startswith('student_w')
    ]
    output = {
        'config': {
            'input': str(args.input),
            'datasets': datasets,
            'sources': sources,
            'features': FEATURES,
            'knn_k': args.knn_k,
        },
        'leave_one_dataset_out': {
            metric: evaluate_lodo(
                rows=rows,
                datasets=datasets,
                sources=sources,
                metric=metric,
                knn_k=args.knn_k,
            )
            for metric in METRICS
        },
    }
    write_json(args.output_dir / 'learned_gate.json', output)
    render_markdown(output, args.output_dir / 'summary.md')
    print(f'wrote learned gate report -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
