#!/usr/bin/env python3
"""Audit whether M653G oracle deltas have a learnable safe subspace.

M653G proved that a per-query ridge fit can safely improve dense overlap
inside frozen P1 document postings and original query support.  M654-M730 then
showed that several trainable query-side compilers do not transfer that oracle
capacity safely.  M731 separates two questions:

1. Can the M653G ridge deltas be compressed into a global low-rank subspace
   without losing the dense-equivalence gate?
2. Can simple query features predict that subspace well enough to pass the
   same gate?

This is an audit, not a deployable model.  It uses no BM25, reranker, learned
gate, or qrels-driven objective.  Qrels are used only for metric reporting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_m653_query_side_capacity_oracle import (  # noqa: E402
    fit_supported_query,
    union_top_indices,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    score_ranking,
    write_json,
)
from train_m653_dense_boundary_compiler import (  # noqa: E402
    DEFAULT_P1_ATOM_ROOT,
    DEFAULT_SHARED_ROOT,
    K_VALUES,
    TaskData,
    dense_overlap,
    load_task,
    make_ranking,
    source_metrics,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/m731_oracle_delta_safe_subspace_v1')
DEFAULT_RUN_NAME = 'm731_oracle_delta_safe_subspace_canary'
DEFAULT_DATASETS = 'fiqa,arguana,scidocs,cqadupstack'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M653G oracle delta safe subspace.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--candidate-k', type=int, default=256)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--oracle-ridge', type=float, default=10.0)
    parser.add_argument('--subspace-ranks', default='4,8,16,32,64,128')
    parser.add_argument('--predictor-ridges', default='0.1,1,10,100')
    parser.add_argument('--feature-set', default='root,p1')
    parser.add_argument('--split-salt', default='m731')
    parser.add_argument('--train-frac', type=float, default=0.70)
    parser.add_argument('--dev-frac', type=float, default=0.15)
    parser.add_argument(
        '--mask-reconstruction-to-support',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument('--max-queries-per-dataset', type=int, default=0)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m731] {message}', flush=True)


def parse_int_list(value: str) -> list[int]:
    output = []
    for item in value.split(','):
        item = item.strip()
        if item:
            output.append(int(item))
    if not output:
        raise ValueError('empty integer list')
    return sorted(set(output))


def parse_float_list(value: str) -> list[float]:
    output = []
    for item in value.split(','):
        item = item.strip()
        if item:
            output.append(float(item))
    if not output:
        raise ValueError('empty float list')
    return output


def parse_datasets(args: argparse.Namespace) -> list[str]:
    if args.datasets.strip():
        return [item.strip() for item in args.datasets.split(',') if item.strip()]
    return sorted(path.name for path in args.shared_root.iterdir() if path.is_dir())


def stable_split(dataset: str, query_id: str, *, args: argparse.Namespace) -> str:
    key = f'{args.split_salt}\t{dataset}\t{query_id}'.encode('utf-8')
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') / 2 ** 64
    train_frac = float(args.train_frac)
    dev_frac = float(args.dev_frac)
    if value < train_frac:
        return 'train'
    if value < train_frac + dev_frac:
        return 'dev'
    return 'test'


def row_metrics(
    *,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    qrels: dict[str, float],
    scores: np.ndarray,
) -> dict[str, float]:
    order = top_indices(scores, top_k=1000)
    metrics = score_ranking(
        ranking=make_ranking(doc_ids=doc_ids, order=order, scores=scores),
        qrels=qrels,
        k_values=K_VALUES,
    )
    metrics['dense_overlap_at_10'] = dense_overlap(order, dense_order, k=10)
    metrics['dense_overlap_at_50'] = dense_overlap(order, dense_order, k=50)
    metrics['dense_overlap_at_100'] = dense_overlap(order, dense_order, k=100)
    metrics['dense_overlap_at_256'] = dense_overlap(order, dense_order, k=256)
    metrics['candidate_upper_bound'] = metrics['recall_at_1000']
    return metrics


def feature_vector(task: TaskData, query_index: int, feature_set: set[str]) -> np.ndarray:
    values = []
    if 'root' in feature_set:
        values.append(task.query_root[query_index])
    if 'p1' in feature_set:
        values.append(task.query_p1[query_index])
    if not values:
        raise ValueError('feature-set must contain root and/or p1')
    return np.concatenate(values).astype(np.float32, copy=False)


def normalize_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std = np.where(std < 1.0e-6, 1.0, std)
    return ((matrix - mean) / std).astype(np.float64), mean, std


def ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    x_train_n, mean, std = normalize_rows(x_train.astype(np.float64))
    x_eval_n = ((x_eval.astype(np.float64) - mean) / std).astype(np.float64)
    y_train = y_train.astype(np.float64)
    y_mean = y_train.mean(axis=0, keepdims=True)
    y_centered = y_train - y_mean
    penalty = max(float(ridge), 0.0)
    gram = x_train_n @ x_train_n.T
    if penalty:
        gram = gram + penalty * np.eye(gram.shape[0], dtype=np.float64)
    alpha = np.linalg.solve(gram, y_centered)
    return (x_eval_n @ x_train_n.T @ alpha + y_mean).astype(np.float32)


def make_query(
    *,
    args: argparse.Namespace,
    delta: np.ndarray,
    p1_query: np.ndarray,
) -> np.ndarray:
    query = p1_query.astype(np.float32, copy=True) + delta.astype(np.float32)
    if args.mask_reconstruction_to_support:
        query = query * (p1_query != 0.0)
    return query.astype(np.float32, copy=False)


def dense_source_metrics(
    *,
    dense_order: np.ndarray,
    dense_scores: np.ndarray,
    doc_ids: Sequence[str],
    qrels: dict[str, float],
) -> dict[str, float]:
    metrics = row_metrics(
        dense_order=dense_order,
        doc_ids=doc_ids,
        qrels=qrels,
        scores=dense_scores,
    )
    for k in (10, 50, 100, 256):
        metrics[f'dense_overlap_at_{k}'] = 1.0
    return metrics


def iter_query_records(
    *,
    args: argparse.Namespace,
    datasets: Sequence[str],
) -> list[dict[str, Any]]:
    records = []
    feature_set = {item.strip() for item in args.feature_set.split(',') if item.strip()}
    for dataset in datasets:
        log(f'loading {dataset}')
        task = load_task(args.shared_root, args.p1_atom_root, dataset)
        dataset_count = 0
        for query_id, qrels in sorted(task.qrels.items()):
            query_index = task.query_index.get(query_id)
            if query_index is None or not qrels:
                continue
            dataset_count += 1
            if (
                args.max_queries_per_dataset > 0
                and dataset_count > args.max_queries_per_dataset
            ):
                break
            query_index = int(query_index)
            dense_scores = task.doc_root @ task.query_root[query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            p1_scores = task.doc_p1 @ task.query_p1[query_index]
            p1_order = top_indices(p1_scores, top_k=args.eval_top_k)
            candidates = union_top_indices(
                dense_order,
                p1_order,
                top_k=args.candidate_k,
            )
            oracle_query, diagnostics = fit_supported_query(
                candidate_docs=candidates,
                dense_scores=dense_scores,
                doc_p1=task.doc_p1,
                query_p1=task.query_p1[query_index],
                ridge=args.oracle_ridge,
            )
            records.append({
                'dataset': dataset,
                'dense_order': dense_order,
                'dense_scores': dense_scores,
                'diagnostics': diagnostics,
                'doc_ids': task.doc_ids,
                'doc_p1': task.doc_p1,
                'feature': feature_vector(task, query_index, feature_set),
                'oracle_delta': oracle_query - task.query_p1[query_index],
                'oracle_query': oracle_query,
                'p1_query': task.query_p1[query_index],
                'p1_scores': p1_scores,
                'qrels': qrels,
                'query_id': query_id,
                'split': stable_split(dataset, query_id, args=args),
            })
    return records


def source_row_for_query(
    record: dict[str, Any],
    source: str,
    query: np.ndarray | None,
) -> dict[str, float]:
    if source == 'dense_root':
        return dense_source_metrics(
            dense_order=record['dense_order'],
            dense_scores=record['dense_scores'],
            doc_ids=record['doc_ids'],
            qrels=record['qrels'],
        )
    if source == 'p1_native':
        scores = record['p1_scores']
    else:
        if query is None:
            raise ValueError(f'{source}: missing query')
        scores = record['doc_p1'] @ query
    return row_metrics(
        dense_order=record['dense_order'],
        doc_ids=record['doc_ids'],
        qrels=record['qrels'],
        scores=scores,
    )


def aggregate_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        grouped[row['source']].append(row['metrics'])
    return {source: source_metrics(items) for source, items in grouped.items()}


def metric_deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def source_gate(
    *,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, Any]:
    deltas = metric_deltas(baseline, candidate)
    checks = {
        'cub_safe': deltas.get('candidate_upper_bound', 0.0) >= 0.0,
        'dense_overlap_100_safe': deltas.get('dense_overlap_at_100', 0.0) >= 0.0,
        'dense_overlap_256_safe': deltas.get('dense_overlap_at_256', 0.0) >= 0.0,
        'recall_safe': deltas.get('recall_at_100', 0.0) >= 0.0,
    }
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': deltas,
        'failed_checks': failed,
        'status': 'passed' if not failed else 'failed',
    }


def fit_delta_pca(
    records: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_delta = np.stack([row['oracle_delta'] for row in records], axis=0)
    mean = train_delta.mean(axis=0).astype(np.float32)
    centered = train_delta.astype(np.float64) - mean.astype(np.float64)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    return mean, singular_values.astype(np.float32), vt.astype(np.float32)


def project_delta(delta: np.ndarray, mean: np.ndarray, basis: np.ndarray) -> np.ndarray:
    centered = delta.astype(np.float32) - mean
    coeff = centered @ basis.T
    return mean + coeff @ basis


def evaluate_payload(
    *,
    args: argparse.Namespace,
    records: Sequence[dict[str, Any]],
    ranks: Sequence[int],
    predictor_ridges: Sequence[float],
) -> dict[str, Any]:
    train_records = [row for row in records if row['split'] == 'train']
    eval_records = [row for row in records if row['split'] != 'train']
    if len(train_records) < 2:
        raise ValueError('not enough train records for PCA')
    mean, singular_values, vt = fit_delta_pca(train_records)

    rows = []
    query_rows = []
    x_train = np.stack([row['feature'] for row in train_records], axis=0)
    max_rank = min(max(ranks), vt.shape[0])
    coeff_train_full = (
        np.stack([row['oracle_delta'] for row in train_records], axis=0)
        - mean[None, :]
    ) @ vt[:max_rank].T

    predicted_coeffs: dict[tuple[int, float], dict[int, np.ndarray]] = {}
    for rank in ranks:
        if rank > vt.shape[0]:
            continue
        y_train = coeff_train_full[:, :rank]
        for ridge in predictor_ridges:
            x_eval = np.stack([row['feature'] for row in eval_records], axis=0)
            pred = ridge_predict(x_train, y_train, x_eval, ridge=ridge)
            predicted_coeffs[(rank, ridge)] = {
                id(row): pred[index]
                for index, row in enumerate(eval_records)
            }

    for record in records:
        base_sources = {
            'dense_root': None,
            'p1_native': None,
            'ridge_oracle': record['oracle_query'],
        }
        for source, query in base_sources.items():
            metrics = source_row_for_query(record, source, query)
            rows.append({
                'dataset': record['dataset'],
                'metrics': metrics,
                'query_id': record['query_id'],
                'source': source,
                'split': record['split'],
            })
            if source != 'dense_root':
                query_rows.append({
                    'dataset': record['dataset'],
                    'query_id': record['query_id'],
                    'source': source,
                    'split': record['split'],
                    **{f'{key}': float(value) for key, value in metrics.items()},
                })
        for rank in ranks:
            if rank > vt.shape[0]:
                continue
            basis = vt[:rank]
            oracle_delta = project_delta(record['oracle_delta'], mean, basis)
            query = make_query(
                args=args,
                delta=oracle_delta,
                p1_query=record['p1_query'],
            )
            source = f'pca_oracle_r{rank}'
            metrics = source_row_for_query(record, source, query)
            rows.append({
                'dataset': record['dataset'],
                'metrics': metrics,
                'query_id': record['query_id'],
                'source': source,
                'split': record['split'],
            })
            query_rows.append({
                'dataset': record['dataset'],
                'query_id': record['query_id'],
                'source': source,
                'split': record['split'],
                **{f'{key}': float(value) for key, value in metrics.items()},
            })
            if record['split'] == 'train':
                continue
            for ridge in predictor_ridges:
                coeff = predicted_coeffs[(rank, ridge)][id(record)]
                delta = mean + coeff @ basis
                query = make_query(
                    args=args,
                    delta=delta,
                    p1_query=record['p1_query'],
                )
                source = f'pred_r{rank}_lambda{ridge:g}'
                metrics = source_row_for_query(record, source, query)
                rows.append({
                    'dataset': record['dataset'],
                    'metrics': metrics,
                    'query_id': record['query_id'],
                    'source': source,
                    'split': record['split'],
                })
                query_rows.append({
                    'dataset': record['dataset'],
                    'query_id': record['query_id'],
                    'source': source,
                    'split': record['split'],
                    **{f'{key}': float(value) for key, value in metrics.items()},
                })

    macro_by_split = {}
    gates_by_split = {}
    for split in ('train', 'dev', 'test', 'heldout'):
        if split == 'heldout':
            split_rows = [row for row in rows if row['split'] != 'train']
        else:
            split_rows = [row for row in rows if row['split'] == split]
        if not split_rows:
            continue
        macro = aggregate_rows(split_rows)
        macro_by_split[split] = macro
        baseline = macro.get('p1_native', {})
        gates_by_split[split] = {
            source: source_gate(
                baseline=baseline,
                candidate=values,
            )
            for source, values in sorted(macro.items())
            if source not in {'dense_root', 'p1_native'}
        }

    return {
        'explained_variance': explained_variance(singular_values),
        'gates_by_split': gates_by_split,
        'macro_by_split': macro_by_split,
        'query_rows': query_rows,
        'split_counts': split_counts(records),
    }


def explained_variance(singular_values: np.ndarray) -> dict[str, float]:
    total = float(np.sum(singular_values.astype(np.float64) ** 2))
    output = {}
    cumulative = 0.0
    for index, value in enumerate(singular_values, start=1):
        cumulative += float(value) ** 2
        if index in {1, 2, 4, 8, 16, 32, 64, 128, 256}:
            output[f'r{index}'] = cumulative / total if total else 0.0
    return output


def split_counts(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in records:
        counts[str(row['split'])] += 1
    return dict(sorted(counts.items()))


def source_sort_key(source: str) -> tuple[str, int, float, str]:
    rank = 10 ** 9
    ridge = 10 ** 9
    for part in source.split('_'):
        if part.startswith('r') and part[1:].isdigit():
            rank = int(part[1:])
        if part.startswith('lambda'):
            try:
                ridge = float(part.removeprefix('lambda'))
            except ValueError:
                ridge = 10 ** 9
    return (source.split('_')[0], rank, ridge, source)


def best_passed_source(
    gates: dict[str, Any],
    prefix: str,
) -> str | None:
    candidates = [
        source for source, gate in gates.items()
        if source.startswith(prefix) and gate.get('status') == 'passed'
    ]
    if not candidates:
        return None
    return sorted(candidates, key=source_sort_key)[0]


def best_passed_source_across_splits(
    gates_by_split: dict[str, dict[str, Any]],
    prefix: str,
    *,
    required_splits: Sequence[str],
) -> str | None:
    source_sets = []
    for split in required_splits:
        gates = gates_by_split.get(split, {})
        source_sets.append({
            source for source, gate in gates.items()
            if source.startswith(prefix) and gate.get('status') == 'passed'
        })
    if not source_sets:
        return None
    candidates = set.intersection(*source_sets)
    if not candidates:
        return None
    return sorted(candidates, key=source_sort_key)[0]


def decide(payload: dict[str, Any]) -> dict[str, Any]:
    heldout_gates = payload['gates_by_split'].get('heldout', {})
    gates_by_split = payload['gates_by_split']
    pca_pass_heldout = best_passed_source(heldout_gates, 'pca_oracle_')
    pred_pass_heldout = best_passed_source(heldout_gates, 'pred_')
    pca_pass = best_passed_source_across_splits(
        gates_by_split,
        'pca_oracle_',
        required_splits=('dev', 'test'),
    )
    pred_pass = best_passed_source_across_splits(
        gates_by_split,
        'pred_',
        required_splits=('dev', 'test'),
    )
    oracle_gate = heldout_gates.get('ridge_oracle', {})
    if pred_pass:
        status = 'predictable_safe_subspace_found'
    elif pca_pass:
        status = 'safe_subspace_exists_but_predictor_failed'
    elif pca_pass_heldout:
        status = 'weak_aggregate_safe_subspace_only'
    elif oracle_gate.get('status') == 'passed':
        status = 'per_query_oracle_only'
    else:
        status = 'oracle_capacity_not_reproduced'
    return {
        'heldout_oracle_gate': oracle_gate,
        'passed_pca_source_all_eval_splits': pca_pass,
        'passed_pca_source_heldout_macro': pca_pass_heldout,
        'passed_predictor_source_all_eval_splits': pred_pass,
        'passed_predictor_source_heldout_macro': pred_pass_heldout,
        'passed_pca_source': pca_pass,
        'passed_predictor_source': pred_pass,
        'status': status,
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_gate_table(lines: list[str], gates: dict[str, Any]) -> None:
    lines.extend([
        '| Source | Gate | dO@100 | dO@256 | dCUB | dR@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for source, gate in sorted(gates.items()):
        deltas = gate.get('deltas', {})
        lines.append(
            f"| `{source}` | `{gate.get('status')}` | "
            f"{fmt(deltas.get('dense_overlap_at_100'))} | "
            f"{fmt(deltas.get('dense_overlap_at_256'))} | "
            f"{fmt(deltas.get('candidate_upper_bound'))} | "
            f"{fmt(deltas.get('recall_at_100'))} |"
        )


def render_report(path: Path, *, payload: dict[str, Any]) -> None:
    decision = payload['decision']
    lines = [
        '# M731 Oracle Delta Safe-Subspace Audit',
        '',
        f"Status: `{decision['status']}`",
        '',
        'M731 audits whether the positive M653G per-query ridge deltas have a',
        'global low-rank safe subspace, and whether that subspace is predictable',
        'from query features.  It does not train a deployable compiler and does',
        'not use BM25, reranker, learned gates, or qrels-driven objectives.',
        '',
        '## Split Counts',
        '',
        '```json',
        json.dumps(payload['split_counts'], indent=2, sort_keys=True),
        '```',
        '',
        '## Explained Delta Variance',
        '',
        '```json',
        json.dumps(payload['explained_variance'], indent=2, sort_keys=True),
        '```',
        '',
        '## Heldout Gate Deltas',
        '',
    ]
    render_gate_table(lines, payload['gates_by_split'].get('heldout', {}))
    lines.extend([
        '',
        '## Dev Gate Deltas',
        '',
    ])
    render_gate_table(lines, payload['gates_by_split'].get('dev', {}))
    lines.extend([
        '',
        '## Test Gate Deltas',
        '',
    ])
    render_gate_table(lines, payload['gates_by_split'].get('test', {}))
    lines.extend([
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(decision, indent=2, sort_keys=True),
        '```',
        '',
        '## Conclusion',
        '',
    ])
    status = decision['status']
    if status == 'predictable_safe_subspace_found':
        lines.extend([
            'A query-feature predictor passed the heldout dense-equivalence gate.',
            'The next step should turn this predictor into a constrained compiler',
            'and replay it through the normal canary/shared15 gate.',
        ])
    elif status == 'safe_subspace_exists_but_predictor_failed':
        lines.extend([
            'A low-rank oracle reconstruction passed, but the simple predictor did',
            'not.  This means the useful movement has a compressible safe subspace,',
            'but current query features or predictor form are insufficient.',
        ])
    elif status == 'weak_aggregate_safe_subspace_only':
        lines.extend([
            'A low-rank oracle reconstruction passed only on the combined heldout',
            'macro, not on both dev and test splits.  This is a weak positive',
            'signal about compressibility, but it is not robust enough to promote',
            'another query-side compiler.  The next step should inspect why test',
            'queries still lose O@100 before any broader training.',
        ])
    elif status == 'per_query_oracle_only':
        lines.extend([
            'The ridge oracle still passes, but low-rank global reconstruction and',
            'simple prediction do not.  This points away from another global',
            'query-side residual and toward a different preserved surface, such as',
            'an isolated doc-side probe or a query-local solver.',
        ])
    else:
        lines.extend([
            'The audit did not reproduce the oracle capacity under this setup.',
            'Inspect inputs before drawing a model conclusion.',
        ])
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    datasets = parse_datasets(args)
    ranks = parse_int_list(args.subspace_ranks)
    predictor_ridges = parse_float_list(args.predictor_ridges)
    records = iter_query_records(args=args, datasets=datasets)
    if not records:
        raise ValueError('no records built')
    payload = evaluate_payload(
        args=args,
        records=records,
        ranks=ranks,
        predictor_ridges=predictor_ridges,
    )
    payload.update({
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decide(payload),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'schema': 'm731_oracle_delta_safe_subspace_v1',
    })
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / f'{args.run_name}.json'
    report_path = output_root / f'{args.run_name}.md'
    query_path = output_root / f'{args.run_name}_query_rows.jsonl'
    query_rows = payload.pop('query_rows')
    write_json(json_path, payload)
    with query_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    render_report(report_path, payload=payload)
    render_report(
        args.report_root / 'docs/research-reports/m0700-m0799/ii42-m731-oracle-delta-safe-subspace-report.md',
        payload=payload,
    )
    return payload


def main() -> int:
    payload = run(parse_args())
    log(f"status={payload['decision']['status']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
