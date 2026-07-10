#!/usr/bin/env python3
"""M1502B final PPLX-to-factor observability ceiling.

M1502's small nonlinear heads selected epoch 0-2 and recovered no retrieval
gain.  M1502B is the allowed second and final attempt: cross-validated ridge
regression provides a stable closed-form probe without deeper training or a
new retrieval loss.  Failure closes M1503-M1506 by the goal's stop rule.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1501_sparse_bilinear_factorability import baseline_summary
from audit_m1501_sparse_bilinear_factorability import parse_csv
from audit_m1501_sparse_bilinear_factorability import prepare_query_surfaces
from audit_m1501_sparse_bilinear_factorability import topk_rows
from train_m1502_factor_transcodability import DEFAULT_ANCHOR_SCHEMA
from train_m1502_factor_transcodability import DEFAULT_FACTORS
from train_m1502_factor_transcodability import DEFAULT_M1501_JSON
from train_m1502_factor_transcodability import factor_scale
from train_m1502_factor_transcodability import load_all_embeddings
from train_m1502_factor_transcodability import load_factors
from train_m1502_factor_transcodability import read_json
from train_m1502_factor_transcodability import retrieval_recovery
from train_m1502_factor_transcodability import stratified_split
from train_m1502_factor_transcodability import support_metrics
from train_m1502_factor_transcodability import write_json
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1502b_ridge_factor_transcodability_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the final M1502B ridge observability ceiling.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--anchor-schema', default=DEFAULT_ANCHOR_SCHEMA)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--factors', type=Path, default=DEFAULT_FACTORS)
    parser.add_argument('--m1501-json', type=Path, default=DEFAULT_M1501_JSON)
    parser.add_argument('--output-root', type=Path,
                        default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--seeds', default='1502,1503,1504')
    parser.add_argument('--alphas', default='0.001,0.01,0.1,1,10,100')
    parser.add_argument('--candidate-k', type=int, default=1000)
    return parser.parse_args()


def balanced_numpy_loss(predicted: np.ndarray, target: np.ndarray) -> float:
    squared = (predicted - target) ** 2
    active = np.abs(target) > 1.0e-8
    losses = []
    if np.any(active):
        losses.append(float(np.mean(squared[active])))
    if np.any(~active):
        losses.append(float(np.mean(squared[~active])))
    return sum(losses)


def fit_ridge_pair(
    *,
    alpha: float,
    document_inputs: np.ndarray,
    document_scale: float,
    document_split: dict[str, np.ndarray],
    document_targets: np.ndarray,
    query_inputs: np.ndarray,
    query_scale: float,
    query_split: dict[str, np.ndarray],
    query_targets: np.ndarray,
) -> tuple[Ridge, Ridge, float]:
    query_model = Ridge(
        alpha=alpha,
        fit_intercept=True,
        solver='lsqr',
        tol=1.0e-6,
    )
    document_model = Ridge(
        alpha=alpha,
        fit_intercept=True,
        solver='lsqr',
        tol=1.0e-6,
    )
    query_model.fit(
        query_inputs[query_split['train']],
        query_targets[query_split['train']] / query_scale,
    )
    document_model.fit(
        document_inputs[document_split['train']],
        document_targets[document_split['train']] / document_scale,
    )
    query_prediction = query_model.predict(
        query_inputs[query_split['validation']],
    )
    document_prediction = document_model.predict(
        document_inputs[document_split['validation']],
    )
    loss = balanced_numpy_loss(
        query_prediction,
        query_targets[query_split['validation']] / query_scale,
    ) + balanced_numpy_loss(
        document_prediction,
        document_targets[document_split['validation']] / document_scale,
    )
    return query_model, document_model, loss


def binary_auc(predicted: np.ndarray, target: np.ndarray) -> float | None:
    labels = np.any(np.abs(target) > 1.0e-15, axis=1).astype(np.int64)
    if len(set(labels.tolist())) < 2:
        return None
    scores = np.linalg.norm(predicted, axis=1)
    return float(roc_auc_score(labels, scores))


def gate_for_seeds(seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    recoveries = [float(row['retrieval']['recovery']) for row in seed_rows]
    improved = all(bool(row['selection']['improved_over_zero'])
                   for row in seed_rows)
    positive_count = sum(
        float(row['retrieval']['predicted']['utility_delta']) > 0.0
        for row in seed_rows
    )
    mean_recovery = sum(recoveries) / len(recoveries) if recoveries else 0.0
    checks = {
        'mean_recovery_at_least_70pct': mean_recovery >= 0.70,
        'positive_at_least_two_seeds': positive_count >= 2,
        'trained_solver_improves_validation': improved,
    }
    passed = all(checks.values())
    return {
        'checks': checks,
        'decision': 'proceed_to_m1503' if passed else 'close_m1502_m1506',
        'mean_recovery': mean_recovery,
        'passed': passed,
        'positive_seed_count': positive_count,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1502B Ridge Factor Transcodability Ceiling',
        '',
        f'- Decision: `{payload["gate"]["decision"]}`',
        f'- Mean recovery: `{payload["gate"]["mean_recovery"]:.4f}`',
        '',
        '| Seed | Alpha | ZeroLoss | RidgeLoss | QAUC | DAUC | QCos | DCos | FreeUtility | PredUtility | Recovery |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['seeds']:
        query_auc = row['query_test']['active_auc']
        doc_auc = row['document_test']['active_auc']
        lines.append(
            f'| {row["seed"]} | {row["selection"]["alpha"]:.4g} | '
            f'{row["selection"]["zero_validation_loss"]:.6f} | '
            f'{row["selection"]["validation_loss"]:.6f} | '
            f'{query_auc if query_auc is not None else "-"} | '
            f'{doc_auc if doc_auc is not None else "-"} | '
            f'{row["query_test"]["cosine"]:.4f} | '
            f'{row["document_test"]["cosine"]:.4f} | '
            f'{row["retrieval"]["free_factor"]["utility_delta"]:+.6f} | '
            f'{row["retrieval"]["predicted"]["utility_delta"]:+.6f} | '
            f'{row["retrieval"]["recovery"]:.4f} |'
        )
    lines.extend([
        '',
        'Alpha is selected only by combined query/document factor validation',
        'loss. The M1501 lambda and TopK are frozen. Failure is the second',
        'M1502 gate failure and closes M1503-M1506 by the agreed stop rule.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    factors = load_factors(args.factors)
    m1501 = read_json(args.m1501_json)
    lambda_value = float(m1501['gate']['selected']['lambda'])
    query_keys = factors['query_keys']
    query_embeddings, _query_map, all_doc_keys, all_doc_embeddings = (
        load_all_embeddings(
            args.query_atoms_root,
            query_keys=query_keys,
        )
    )
    all_doc_index = {key: index for index, key in enumerate(all_doc_keys)}
    target_doc_inputs = np.stack([
        all_doc_embeddings[all_doc_index[key]]
        for key in factors['document_keys']
    ])
    with psycopg.connect(args.dsn) as conn:
        surfaces, query_surfaces = prepare_query_surfaces(
            conn,
            args=args,
            query_keys=query_keys,
        )

    alphas = [float(value) for value in parse_csv(args.alphas)]
    seeds = [int(value) for value in parse_csv(args.seeds)]
    seed_rows = []
    args.output_root.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        query_split = stratified_split(query_keys, seed=seed)
        document_split = stratified_split(
            factors['document_keys'],
            seed=seed + 10000,
        )
        query_scale = factor_scale(
            factors['query_factors'],
            query_split['train'],
        )
        document_scale = factor_scale(
            factors['document_factors'],
            document_split['train'],
        )
        zero_validation_loss = balanced_numpy_loss(
            np.zeros_like(factors['query_factors'][query_split['validation']]),
            factors['query_factors'][query_split['validation']] / query_scale,
        ) + balanced_numpy_loss(
            np.zeros_like(
                factors['document_factors'][document_split['validation']],
            ),
            factors['document_factors'][document_split['validation']]
            / document_scale,
        )
        candidates = []
        for alpha in alphas:
            query_model, document_model, loss = fit_ridge_pair(
                alpha=alpha,
                document_inputs=target_doc_inputs,
                document_scale=document_scale,
                document_split=document_split,
                document_targets=factors['document_factors'],
                query_inputs=query_embeddings,
                query_scale=query_scale,
                query_split=query_split,
                query_targets=factors['query_factors'],
            )
            candidates.append({
                'alpha': alpha,
                'document_model': document_model,
                'query_model': query_model,
                'validation_loss': loss,
            })
        selected = min(candidates, key=lambda row: row['validation_loss'])
        predicted_queries = topk_rows(
            selected['query_model'].predict(query_embeddings) * query_scale,
            4,
        )
        predicted_docs = topk_rows(
            selected['document_model'].predict(all_doc_embeddings)
            * document_scale,
            4,
        )
        predicted_target_docs = np.stack([
            predicted_docs[all_doc_index[key]]
            for key in factors['document_keys']
        ])
        query_prediction_test = predicted_queries[query_split['test']]
        query_target_test = factors['query_factors'][query_split['test']]
        doc_prediction_test = predicted_target_docs[document_split['test']]
        doc_target_test = factors['document_factors'][document_split['test']]
        query_test = support_metrics(
            query_prediction_test,
            query_target_test,
            topk=4,
        ) | {
            'active_auc': binary_auc(
                query_prediction_test,
                query_target_test,
            ),
        }
        document_test = support_metrics(
            doc_prediction_test,
            doc_target_test,
            topk=4,
        ) | {
            'active_auc': binary_auc(
                doc_prediction_test,
                doc_target_test,
            ),
        }
        test_keys = [query_keys[index] for index in query_split['test']]
        baseline = baseline_summary(
            candidate_k=args.candidate_k,
            query_keys=test_keys,
            query_surfaces=query_surfaces,
        )
        retrieval = retrieval_recovery(
            all_document_factors=predicted_docs,
            all_document_keys=all_doc_keys,
            all_query_factors=predicted_queries,
            baseline=baseline,
            candidate_k=args.candidate_k,
            free_document_factors=factors['document_factors'],
            free_document_keys=factors['document_keys'],
            free_query_factors=factors['query_factors'],
            lambda_value=lambda_value,
            query_keys=query_keys,
            query_surfaces=query_surfaces,
            surfaces=surfaces,
            test_indices=query_split['test'],
        )
        checkpoint = args.output_root / f'm1502b_seed{seed}.npz'
        np.savez_compressed(
            checkpoint,
            alpha=np.asarray([selected['alpha']], dtype=np.float64),
            document_coef=selected['document_model'].coef_.astype(np.float32),
            document_intercept=np.asarray(
                selected['document_model'].intercept_,
                dtype=np.float32,
            ),
            query_coef=selected['query_model'].coef_.astype(np.float32),
            query_intercept=np.asarray(
                selected['query_model'].intercept_,
                dtype=np.float32,
            ),
        )
        seed_rows.append({
            'checkpoint': str(checkpoint),
            'document_test': document_test,
            'query_test': query_test,
            'retrieval': retrieval,
            'seed': seed,
            'selection': {
                'alpha': selected['alpha'],
                'improved_over_zero': (
                    selected['validation_loss'] < zero_validation_loss
                ),
                'validation_loss': selected['validation_loss'],
                'zero_validation_loss': zero_validation_loss,
            },
        })
    gate = gate_for_seeds(seed_rows)
    output_json = args.output_root / 'm1502b_ridge_transcodability.json'
    output_md = args.output_root / 'm1502b_ridge_transcodability.md'
    payload = {
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'gate': gate,
        'lambda': lambda_value,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1502b_ridge_factor_transcodability_v1',
        'seeds': seed_rows,
        'surface': {
            'all_document_count': len(all_doc_keys),
            'factor_document_count': len(factors['document_keys']),
            'query_count': len(query_keys),
        },
    }
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    return payload


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'decision': payload['gate']['decision'],
        'mean_recovery': payload['gate']['mean_recovery'],
        'output': payload['outputs']['json'],
    }, sort_keys=True))


if __name__ == '__main__':
    main()
