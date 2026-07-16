#!/usr/bin/env python3
"""Audit frozen query-side DF pruning on exported M190 surfaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import sparse


DEFAULT_DATASETS = (
    'nfcorpus',
    'scifact',
    'arguana',
    'fiqa',
    'scidocs',
    'trec-covid',
    'webis-touche2020',
    'quora',
    'cqadupstack',
)
DEFAULT_THRESHOLDS = (0.20, 0.12, 0.10, 0.05)
SCHEMA = 'ii42_m1961_m190_df_pruning_observability_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--run-root',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1'
        ),
    )
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument(
        '--thresholds',
        default=','.join(str(value) for value in DEFAULT_THRESHOLDS),
    )
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1/'
            'm1961_df_pruning_observability.json'
        ),
    )
    parser.add_argument(
        '--output-report',
        type=Path,
        default=Path(
            'docs/research-reports/m1900-m1999/'
            'ii42-m1961-m190-query-df-pruning-observability-report.md'
        ),
    )
    return parser.parse_args()


def parse_unique_strings(value: str, *, name: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in value.split(',') if part.strip())
    if not values or len(values) != len(set(values)):
        raise ValueError(f'{name} must contain unique non-empty values')
    return values


def parse_thresholds(value: str) -> tuple[float, ...]:
    raw = parse_unique_strings(value, name='--thresholds')
    thresholds = tuple(float(part) for part in raw)
    if any(threshold <= 0.0 or threshold > 1.0 for threshold in thresholds):
        raise ValueError('--thresholds values must be in (0, 1]')
    return thresholds


def percentile(values: np.ndarray, quantile: float) -> float:
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, quantile))


def distribution(values: np.ndarray) -> dict[str, float]:
    return {
        'maximum': float(values.max(initial=0.0)),
        'mean': float(values.mean()) if values.size else 0.0,
        'p05': percentile(values, 5),
        'p50': percentile(values, 50),
        'p95': percentile(values, 95),
    }


def query_statistics(
    queries: sparse.csr_matrix,
    document_frequency: np.ndarray,
    *,
    maximum_df: int | None,
) -> dict[str, Any]:
    row_count = queries.shape[0]
    kept_nnz = np.zeros(row_count, dtype=np.float64)
    touches = np.zeros(row_count, dtype=np.float64)
    l1_retention = np.ones(row_count, dtype=np.float64)
    l2_retention = np.ones(row_count, dtype=np.float64)

    for row_index in range(row_count):
        start = int(queries.indptr[row_index])
        end = int(queries.indptr[row_index + 1])
        indices = queries.indices[start:end]
        values = queries.data[start:end].astype(np.float64, copy=False)
        allowed = (
            np.ones(indices.size, dtype=np.bool_)
            if maximum_df is None
            else document_frequency[indices] <= maximum_df
        )
        kept_indices = indices[allowed]
        kept_values = values[allowed]
        kept_nnz[row_index] = float(kept_indices.size)
        touches[row_index] = float(document_frequency[kept_indices].sum())

        source_l1 = float(np.abs(values).sum())
        source_l2 = float(np.linalg.norm(values))
        if source_l1 > 0.0:
            l1_retention[row_index] = float(
                np.abs(kept_values).sum() / source_l1
            )
        if source_l2 > 0.0:
            l2_retention[row_index] = float(
                np.linalg.norm(kept_values) / source_l2
            )

    return {
        'l1_mass_retention': distribution(l1_retention),
        'l2_mass_retention': distribution(l2_retention),
        'query_nnz': distribution(kept_nnz),
        'touches': distribution(touches),
        'zero_query_count': int(np.count_nonzero(kept_nnz == 0.0)),
    }


def audit_dataset(
    surface_dir: Path,
    *,
    dataset: str,
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    documents = sparse.load_npz(
        surface_dir / f'{dataset}.sae.documents.npz'
    ).tocsr()
    queries = sparse.load_npz(
        surface_dir / f'{dataset}.sae.queries.npz'
    ).tocsr()
    if documents.shape[1] != queries.shape[1]:
        raise ValueError(f'{dataset}: document/query atom spaces differ')
    if documents.shape[0] == 0 or queries.shape[0] == 0:
        raise ValueError(f'{dataset}: empty document or query matrix')
    if not np.isfinite(documents.data).all():
        raise ValueError(f'{dataset}: non-finite document impacts')
    if not np.isfinite(queries.data).all():
        raise ValueError(f'{dataset}: non-finite query impacts')

    document_frequency = np.bincount(
        documents.indices,
        minlength=documents.shape[1],
    ).astype(np.int64, copy=False)
    baseline = query_statistics(
        queries,
        document_frequency,
        maximum_df=None,
    )
    baseline_touches = float(baseline['touches']['mean'])
    rows = []
    for threshold in thresholds:
        maximum_df = int(threshold * documents.shape[0])
        current = query_statistics(
            queries,
            document_frequency,
            maximum_df=maximum_df,
        )
        current_touches = float(current['touches']['mean'])
        current['maximum_df'] = maximum_df
        current['maximum_df_ratio'] = threshold
        current['mean_touch_ratio'] = (
            current_touches / baseline_touches
            if baseline_touches > 0.0
            else 0.0
        )
        current['native_replay_warranted'] = bool(
            current['zero_query_count'] == 0
            and float(current['l2_mass_retention']['mean']) >= 0.80
            and float(current['mean_touch_ratio']) <= 0.95
        )
        rows.append(current)

    return {
        'baseline': baseline,
        'dataset': dataset,
        'document_count': int(documents.shape[0]),
        'feature_count': int(documents.shape[1]),
        'maximum_document_df': int(document_frequency.max(initial=0)),
        'maximum_document_df_ratio': float(
            document_frequency.max(initial=0) / documents.shape[0]
        ),
        'query_count': int(queries.shape[0]),
        'thresholds': rows,
    }


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def macro_rows(
    rows: list[dict[str, Any]],
    thresholds: tuple[float, ...],
) -> list[dict[str, Any]]:
    output = []
    for index, threshold in enumerate(thresholds):
        candidates = [row['thresholds'][index] for row in rows]
        output.append({
            'eligible_dataset_count': sum(
                bool(candidate['native_replay_warranted'])
                for candidate in candidates
            ),
            'l1_mass_retention_mean_macro': mean(
                float(candidate['l1_mass_retention']['mean'])
                for candidate in candidates
            ),
            'l2_mass_retention_mean_macro': mean(
                float(candidate['l2_mass_retention']['mean'])
                for candidate in candidates
            ),
            'maximum_df_ratio': threshold,
            'mean_touch_ratio_macro': mean(
                float(candidate['mean_touch_ratio'])
                for candidate in candidates
            ),
            'zero_query_count': sum(
                int(candidate['zero_query_count'])
                for candidate in candidates
            ),
        })
    return output


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M1961 M190 Query-DF Pruning Observability Audit',
        '',
        '## Decision Boundary',
        '',
        'This is a qrels-free, train-free observability audit. It does not ',
        'claim retrieval improvement. A threshold may enter native replay only ',
        'when it leaves every query non-empty, retains at least 80% mean L2 ',
        'impact mass, and predicts at least 5% lower mean exact posting work.',
        '',
        'The fixed `0.12` threshold comes from the historical M150 C4 ',
        'experiment. It is not selected on M1960 evaluation labels. ',
        'DeepImpact/uniCOIL motivate preserving learned impacts; DF-FLOPS ',
        'motivates controlling corpus document frequency; Two-Step SPLADE ',
        'motivates validating retrieval quality and traversal separately.',
        '',
        '## Macro Observability',
        '',
        '| maxDF ratio | Eligible rows | Mean touch ratio | Mean L1 mass | '
        'Mean L2 mass | Zero queries |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['macro']:
        lines.append(
            f"| {row['maximum_df_ratio']:.2f} | "
            f"{row['eligible_dataset_count']}/{payload['dataset_count']} | "
            f"{row['mean_touch_ratio_macro']:.4f} | "
            f"{row['l1_mass_retention_mean_macro']:.4f} | "
            f"{row['l2_mass_retention_mean_macro']:.4f} | "
            f"{row['zero_query_count']} |"
        )
    lines.extend([
        '',
        '## Fixed 0.12 Per-Dataset Audit',
        '',
        '| Dataset | maxDF | Baseline touches | Touch ratio | L1 mass | '
        'L2 mass | Mean query nnz | Zero queries | Replay? |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in payload['datasets']:
        candidate = next(
            value
            for value in row['thresholds']
            if abs(float(value['maximum_df_ratio']) - 0.12) < 1.0e-12
        )
        lines.append(
            f"| {row['dataset']} | {candidate['maximum_df']} | "
            f"{row['baseline']['touches']['mean']:.1f} | "
            f"{candidate['mean_touch_ratio']:.4f} | "
            f"{candidate['l1_mass_retention']['mean']:.4f} | "
            f"{candidate['l2_mass_retention']['mean']:.4f} | "
            f"{candidate['query_nnz']['mean']:.2f} | "
            f"{candidate['zero_query_count']} | "
            f"{'yes' if candidate['native_replay_warranted'] else 'no'} |"
        )
    lines.extend([
        '',
        '## Stop Rule',
        '',
        'Do not train or tune a DF objective from this audit. If fixed 0.12 ',
        'fails observability, retain the raw checkpoint and stop this branch. ',
        'If it passes, run one native replay after the frozen broad9 baseline ',
        'completes. Reject it if row-safe Recall, MAP, NDCG, or MRR is lost.',
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    datasets = parse_unique_strings(args.datasets, name='--datasets')
    thresholds = parse_thresholds(args.thresholds)
    if not any(abs(value - 0.12) < 1.0e-12 for value in thresholds):
        raise ValueError('--thresholds must include the historical 0.12 row')

    rows = [
        audit_dataset(
            args.run_root / 'surfaces' / dataset,
            dataset=dataset,
            thresholds=thresholds,
        )
        for dataset in datasets
    ]
    payload = {
        'config': {
            'datasets': list(datasets),
            'historical_fixed_threshold': 0.12,
            'qrels_used': False,
            'run_root': str(args.run_root),
            'thresholds': list(thresholds),
        },
        'dataset_count': len(rows),
        'datasets': rows,
        'macro': macro_rows(rows, thresholds),
        'schema': SCHEMA,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(render_report(payload), encoding='utf-8')
    print(json.dumps(payload['macro'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
