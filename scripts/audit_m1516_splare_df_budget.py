#!/usr/bin/env python3
"""Audit qrels-free DF and Top-K budgets on saved M1510 SPLARE postings."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from evaluate_m1510_external_splare import (
    METRIC_NAMES,
    QUALITY_METRICS,
    iter_jsonl,
    percentile,
    query_metrics,
    write_json,
)


@dataclass(frozen=True)
class BudgetConfig:
    name: str
    document_k: int
    query_k: int
    max_df_ratio: float
    idf_power: float


CAPACITY_CONFIGS = (
    BudgetConfig('baseline_d400_q40', 400, 40, 1.0, 0.0),
    BudgetConfig('budget_d128_q32', 128, 32, 1.0, 0.0),
    BudgetConfig('budget_d64_q16', 64, 16, 1.0, 0.0),
    BudgetConfig('budget_d32_q8', 32, 8, 1.0, 0.0),
    BudgetConfig('idf_d128_q32', 128, 32, 1.0, 1.0),
    BudgetConfig('df20_d128_q32', 128, 32, 0.20, 0.0),
    BudgetConfig('df20_idf_d128_q32', 128, 32, 0.20, 1.0),
    BudgetConfig('df10_idf_d64_q16', 64, 16, 0.10, 1.0),
    BudgetConfig('df05_idf_d64_q16', 64, 16, 0.05, 1.0),
    BudgetConfig('df05_idf_d32_q8', 32, 8, 0.05, 1.0),
)

LOCALIZATION_CONFIGS = (
    CAPACITY_CONFIGS[0],
    BudgetConfig('df15_d128_q32', 128, 32, 0.15, 0.0),
    BudgetConfig('df15_idf_d128_q32', 128, 32, 0.15, 1.0),
    BudgetConfig('df10_d128_q32', 128, 32, 0.10, 0.0),
    BudgetConfig('df10_idf_d128_q32', 128, 32, 0.10, 1.0),
)

HELDOUT_DF15_CONFIGS = (
    CAPACITY_CONFIGS[0],
    LOCALIZATION_CONFIGS[1],
)

CONFIGURATION_SETS = {
    'capacity': CAPACITY_CONFIGS,
    'localization': LOCALIZATION_CONFIGS,
    'heldout-df15': HELDOUT_DF15_CONFIGS,
}
CONFIGS = CAPACITY_CONFIGS


@dataclass
class SparseMatrix:
    ids: list[str]
    dimensions: np.ndarray
    weights: np.ndarray
    raw_nonzero: np.ndarray


@dataclass
class BudgetIndex:
    doc_ids: list[str]
    postings: dict[int, tuple[np.ndarray, np.ndarray]]
    allowed: np.ndarray
    document_frequency: np.ndarray
    idf: np.ndarray
    active_counts: np.ndarray
    total_postings: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--retrieval-k', type=int, default=1000)
    parser.add_argument('--required-dataset-passes', type=int, default=2)
    parser.add_argument(
        '--configuration-set',
        choices=tuple(CONFIGURATION_SETS),
        default='capacity',
    )
    return parser.parse_args()


def load_sparse_matrix(path: Path) -> SparseMatrix:
    ids: list[str] = []
    dimensions: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    raw_nonzero: list[int] = []
    width = 0
    for row in iter_jsonl(path):
        row_dimensions = np.asarray(row['dimensions'], dtype=np.int32)
        row_weights = np.asarray(row['weights'], dtype=np.float32)
        if row_dimensions.shape != row_weights.shape:
            raise ValueError(f'invalid sparse row in {path}')
        ids.append(str(row['id']))
        dimensions.append(row_dimensions)
        weights.append(row_weights)
        raw_nonzero.append(int(row.get('raw_nonzero', len(row_dimensions))))
        width = max(width, len(row_dimensions))
    if not ids:
        raise RuntimeError(f'no rows in {path}')
    dimension_matrix = np.full((len(ids), width), -1, dtype=np.int32)
    weight_matrix = np.zeros((len(ids), width), dtype=np.float32)
    for index, (row_dimensions, row_weights) in enumerate(
        zip(dimensions, weights, strict=True)
    ):
        size = len(row_dimensions)
        dimension_matrix[index, :size] = row_dimensions
        weight_matrix[index, :size] = row_weights
    return SparseMatrix(
        ids=ids,
        dimensions=dimension_matrix,
        weights=weight_matrix,
        raw_nonzero=np.asarray(raw_nonzero, dtype=np.int32),
    )


def source_document_frequency(
    documents: SparseMatrix,
    n_dimensions: int,
) -> np.ndarray:
    valid = documents.dimensions >= 0
    return np.bincount(
        documents.dimensions[valid],
        minlength=n_dimensions,
    ).astype(np.int64, copy=False)


def selected_mask(
    matrix: SparseMatrix,
    allowed: np.ndarray,
    top_k: int,
) -> np.ndarray:
    valid = (matrix.dimensions >= 0) & (matrix.weights > 0.0)
    permitted = np.zeros_like(valid)
    permitted[valid] = allowed[matrix.dimensions[valid]]
    positions = np.cumsum(permitted, axis=1)
    return permitted & (positions <= top_k)


def build_index(
    documents: SparseMatrix,
    source_df: np.ndarray,
    config: BudgetConfig,
) -> BudgetIndex:
    n_documents = len(documents.ids)
    allowed = (source_df > 0) & (
        source_df / max(n_documents, 1) <= config.max_df_ratio + 1e-12
    )
    mask = selected_mask(documents, allowed, config.document_k)
    rows, columns = np.nonzero(mask)
    dimensions = documents.dimensions[rows, columns]
    weights = documents.weights[rows, columns]
    order = np.argsort(dimensions, kind='stable')
    sorted_dimensions = dimensions[order]
    sorted_rows = rows[order].astype(np.int32, copy=False)
    sorted_weights = weights[order].astype(np.float32, copy=False)
    unique, starts = np.unique(sorted_dimensions, return_index=True)
    ends = np.r_[starts[1:], len(sorted_dimensions)]
    postings = {
        int(dimension): (
            sorted_rows[start:end],
            sorted_weights[start:end],
        )
        for dimension, start, end in zip(unique, starts, ends, strict=True)
    }
    final_df = np.zeros_like(source_df)
    final_df[unique] = ends - starts
    idf = np.log((n_documents + 1.0) / (final_df + 1.0)) + 1.0
    return BudgetIndex(
        doc_ids=documents.ids,
        postings=postings,
        allowed=allowed,
        document_frequency=final_df,
        idf=idf.astype(np.float32),
        active_counts=mask.sum(axis=1),
        total_postings=int(mask.sum()),
    )


def rank_query(
    index: BudgetIndex,
    dimensions: np.ndarray,
    weights: np.ndarray,
    config: BudgetConfig,
    retrieval_k: int,
) -> tuple[list[str], dict[str, int], set[str], int]:
    valid = (dimensions >= 0) & (weights > 0.0)
    permitted = valid & index.allowed[np.maximum(dimensions, 0)]
    positions = np.cumsum(permitted)
    selected = permitted & (positions <= config.query_k)
    query_dimensions = dimensions[selected]
    query_weights = weights[selected]
    ordinal_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    touched_postings = 0
    active_postings = 0
    for dimension, query_weight in zip(
        query_dimensions,
        query_weights,
        strict=True,
    ):
        posting = index.postings.get(int(dimension))
        if posting is None:
            continue
        active_postings += 1
        ordinals, document_weights = posting
        touched_postings += len(ordinals)
        idf_weight = float(index.idf[int(dimension)]) ** config.idf_power
        ordinal_parts.append(ordinals)
        score_parts.append(
            document_weights * float(query_weight) * idf_weight
        )
    if not ordinal_parts:
        return [], {'touched_postings': 0, 'touched_docs': 0}, set(), 0
    ordinals = np.concatenate(ordinal_parts)
    contributions = np.concatenate(score_parts)
    unique_ordinals, inverse = np.unique(ordinals, return_inverse=True)
    scores = np.bincount(inverse, weights=contributions)
    keep = min(retrieval_k, len(scores))
    if keep < len(scores):
        selected_scores = np.argpartition(-scores, keep - 1)[:keep]
    else:
        selected_scores = np.arange(len(scores))
    order = np.lexsort(
        (unique_ordinals[selected_scores], -scores[selected_scores])
    )
    ranked_ordinals = unique_ordinals[selected_scores[order]]
    ranked_ids = [index.doc_ids[int(value)] for value in ranked_ordinals]
    touched_ids = {index.doc_ids[int(value)] for value in unique_ordinals}
    return (
        ranked_ids,
        {
            'touched_postings': touched_postings,
            'touched_docs': len(unique_ordinals),
        },
        touched_ids,
        active_postings,
    )


def evaluate_config(
    dataset: str,
    documents: SparseMatrix,
    queries: SparseMatrix,
    qrels: dict[str, dict[str, float]],
    source_df: np.ndarray,
    config: BudgetConfig,
    retrieval_k: int,
) -> dict[str, Any]:
    started = time.monotonic()
    index = build_index(documents, source_df, config)
    index_seconds = time.monotonic() - started
    rows: list[dict[str, Any]] = []
    retrieval_seconds: list[float] = []
    for query_id, dimensions, weights in zip(
        queries.ids,
        queries.dimensions,
        queries.weights,
        strict=True,
    ):
        qrel = qrels.get(query_id)
        if not qrel:
            continue
        started = time.monotonic()
        ranking, costs, touched, active = rank_query(
            index,
            dimensions,
            weights,
            config,
            retrieval_k,
        )
        elapsed = time.monotonic() - started
        retrieval_seconds.append(elapsed)
        rows.append(
            {
                'metrics': query_metrics(
                    ranking,
                    touched,
                    qrel,
                    retrieval_k,
                ),
                'query_active': active,
                **costs,
            }
        )
    if not rows:
        raise RuntimeError(f'{dataset}: no evaluable queries')
    summary = {
        name: statistics.fmean(row['metrics'][name] for row in rows)
        for name in METRIC_NAMES
    }
    touched_docs = [row['touched_docs'] for row in rows]
    touched_postings = [row['touched_postings'] for row in rows]
    query_active = [row['query_active'] for row in rows]
    dfs = np.sort(index.document_frequency[index.document_frequency > 0])[::-1]
    head_count = max(1, math.ceil(len(dfs) * 0.01)) if len(dfs) else 0
    summary.update(
        {
            'query_count': len(rows),
            'empty_query_ratio': sum(value == 0 for value in query_active)
            / len(query_active),
            'query_active_mean': statistics.fmean(query_active),
            'touched_docs_mean': statistics.fmean(touched_docs),
            'touched_doc_ratio': statistics.fmean(touched_docs)
            / len(documents.ids),
            'touched_docs_p95': percentile(touched_docs, 95),
            'touched_postings_mean': statistics.fmean(touched_postings),
            'retrieval_ms_mean': 1000.0
            * statistics.fmean(retrieval_seconds),
            'index_build_seconds': index_seconds,
        }
    )
    result = {
        'dataset': dataset,
        'config': config.__dict__,
        'summary': summary,
        'index': {
            'documents': len(documents.ids),
            'total_postings': index.total_postings,
            'mean_postings_per_document': index.total_postings
            / len(documents.ids),
            'max_df_ratio': float(dfs[0]) / len(documents.ids)
            if len(dfs)
            else 0.0,
            'head_1pct_posting_share': float(dfs[:head_count].sum())
            / max(index.total_postings, 1),
            'active_dimensions': len(dfs),
        },
    }
    del index
    gc.collect()
    return result


def baseline_parity(
    artifact_root: Path,
    dataset: str,
    observed: dict[str, Any],
) -> dict[str, Any]:
    expected = json.loads(
        (artifact_root / dataset / 'eval.json').read_text(encoding='utf-8')
    )['summary']
    errors = {
        metric: abs(float(observed[metric]) - float(expected[metric]))
        for metric in METRIC_NAMES
    }
    return {
        'max_abs_error': max(errors.values()),
        'errors': errors,
        'passed': max(errors.values()) <= 1e-9,
    }


def gate(
    rows: list[dict[str, Any]],
    datasets: list[str],
    configs: tuple[BudgetConfig, ...] = CAPACITY_CONFIGS,
    required_dataset_passes: int = 2,
) -> dict[str, Any]:
    by_config: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_config.setdefault(row['config']['name'], {})[row['dataset']] = row
    baseline = by_config['baseline_d400_q40']
    candidates: list[dict[str, Any]] = []
    for config in configs[1:]:
        dataset_rows: list[dict[str, Any]] = []
        for dataset in datasets:
            current = by_config[config.name][dataset]['summary']
            reference = baseline[dataset]['summary']
            ratios = {
                metric: float(current[metric]) / float(reference[metric])
                if float(reference[metric]) > 0.0
                else 1.0
                for metric in QUALITY_METRICS
            }
            checks = {
                'quality_floor_90pct': all(
                    value >= 0.90 for value in ratios.values()
                ),
                'candidate_ub_floor_90pct': (
                    float(current['candidate_upper_bound'])
                    >= 0.90 * float(reference['candidate_upper_bound'])
                ),
                'touch_ratio_at_most_50pct': (
                    float(current['touched_doc_ratio']) <= 0.50
                ),
                'empty_query_at_most_1pct': (
                    float(current['empty_query_ratio']) <= 0.01
                ),
                'no_quality_catastrophe_75pct': all(
                    value >= 0.75 for value in ratios.values()
                ),
            }
            dataset_rows.append(
                {
                    'dataset': dataset,
                    'quality_ratios': ratios,
                    'checks': checks,
                    'passed': all(
                        checks[name]
                        for name in (
                            'quality_floor_90pct',
                            'candidate_ub_floor_90pct',
                            'touch_ratio_at_most_50pct',
                            'empty_query_at_most_1pct',
                        )
                    ),
                }
            )
        passes = sum(row['passed'] for row in dataset_rows)
        no_catastrophe = all(
            row['checks']['no_quality_catastrophe_75pct']
            for row in dataset_rows
        )
        macro_touch = statistics.fmean(
            by_config[config.name][dataset]['summary']['touched_doc_ratio']
            for dataset in datasets
        )
        candidates.append(
            {
                'config': config.name,
                'dataset_passes': passes,
                'no_dataset_catastrophe': no_catastrophe,
                'macro_touch_ratio': macro_touch,
                'qualified': (
                    passes >= required_dataset_passes and no_catastrophe
                ),
                'datasets': dataset_rows,
            }
        )
    qualified = [row for row in candidates if row['qualified']]
    selected = min(
        qualified,
        key=lambda row: (row['macro_touch_ratio'], row['config']),
        default=None,
    )
    if selected is None:
        decision = 'stop_df_budget_source_construction'
    elif selected['dataset_passes'] == len(datasets):
        decision = 'authorize_m1517_strong_canary'
    else:
        decision = 'authorize_m1517_bounded_canary'
    return {
        'decision': decision,
        'selected': selected,
        'configs': candidates,
    }


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M1516 SPLARE DF-Budget Capacity Audit',
        '',
        f"Decision: **{payload['gate']['decision']}**",
        '',
        '| Dataset | Config | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
        'CUB | Touch ratio | Postings/doc | Empty query |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for row in payload['rows']:
        summary = row['summary']
        lines.append(
            '| {dataset} | {name} | {ndcg:.4f} | {map_:.4f} | '
            '{recall:.4f} | {mrr:.4f} | {cub:.4f} | {touch:.4f} | '
            '{postings:.1f} | {empty:.4f} |'.format(
                dataset=row['dataset'],
                name=row['config']['name'],
                ndcg=summary['ndcg_at_10'],
                map_=summary['map_at_100'],
                recall=summary['recall_at_100'],
                mrr=summary['mrr_at_20'],
                cub=summary['candidate_upper_bound'],
                touch=summary['touched_doc_ratio'],
                postings=row['index']['mean_postings_per_document'],
                empty=summary['empty_query_ratio'],
            )
        )
    lines.extend(['', '## Gate details', ''])
    for row in payload['gate']['configs']:
        lines.append(
            '- `{}`: passes {}/{}, macro touch {:.4f}, qualified={}'.format(
                row['config'],
                row['dataset_passes'],
                len(payload['datasets']),
                row['macro_touch_ratio'],
                str(row['qualified']).lower(),
            )
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    if not 1 <= args.required_dataset_passes <= len(args.datasets):
        raise ValueError('required dataset passes must fit dataset count')
    configurations = CONFIGURATION_SETS[args.configuration_set]
    rows: list[dict[str, Any]] = []
    parity: dict[str, Any] = {}
    for dataset in args.datasets:
        artifact_dir = args.artifact_root / dataset
        documents = load_sparse_matrix(
            artifact_dir / 'documents.splare.jsonl'
        )
        queries = load_sparse_matrix(artifact_dir / 'queries.splare.jsonl')
        n_dimensions = max(
            int(documents.dimensions.max(initial=0)),
            int(queries.dimensions.max(initial=0)),
        ) + 1
        source_df = source_document_frequency(documents, n_dimensions)
        qrels = json.loads(
            (args.data_root / dataset / 'quality_qrels.json').read_text(
                encoding='utf-8'
            )
        )
        for config in configurations:
            row = evaluate_config(
                dataset,
                documents,
                queries,
                qrels,
                source_df,
                config,
                args.retrieval_k,
            )
            rows.append(row)
            print(
                '[{dataset}] {config} ndcg={ndcg:.4f} recall={recall:.4f} '
                'touch={touch:.4f}'.format(
                    dataset=dataset,
                    config=config.name,
                    ndcg=row['summary']['ndcg_at_10'],
                    recall=row['summary']['recall_at_100'],
                    touch=row['summary']['touched_doc_ratio'],
                ),
                flush=True,
            )
            if config.name == 'baseline_d400_q40':
                parity[dataset] = baseline_parity(
                    args.artifact_root,
                    dataset,
                    row['summary'],
                )
        del documents, queries, source_df
        gc.collect()
    if not all(row['passed'] for row in parity.values()):
        raise RuntimeError(f'M1510 baseline parity failed: {parity}')
    payload = {
        'schema_version': 1,
        'experiment': 'M1516-SPLARE-DF-budget-capacity',
        'configuration_set': args.configuration_set,
        'required_dataset_passes': args.required_dataset_passes,
        'datasets': args.datasets,
        'configs': [config.__dict__ for config in configurations],
        'baseline_parity': parity,
        'rows': rows,
    }
    payload['gate'] = gate(
        rows,
        args.datasets,
        configurations,
        args.required_dataset_passes,
    )
    if (
        args.configuration_set == 'localization'
        and payload['gate']['selected'] is not None
    ):
        payload['gate']['decision'] = (
            'candidate_requires_new_surface_validation'
        )
    if (
        args.configuration_set == 'heldout-df15'
        and payload['gate']['selected'] is not None
    ):
        payload['gate']['decision'] = (
            'authorize_m1517_bounded_objective_canary'
        )
    write_json(args.output, payload)
    report_path = args.output.with_suffix('.md')
    report_path.write_text(render_report(payload), encoding='utf-8')
    print(json.dumps(payload['gate'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
