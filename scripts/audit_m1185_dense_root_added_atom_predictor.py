#!/usr/bin/env python3
"""M1185 dense/root feature smoke for tail-added atom targets.

M1184 showed that base atom identity/cooccurrence is too weak to predict the
M1183 compact tail-added query atom target.  M1185 keeps the same target but
tests richer query-only inputs that are deployable for a first-stage compiler:
root dense query features and P1 query posting features.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1184_added_atom_predictor_smoke import build_pair_records
from audit_m1184_added_atom_predictor_smoke import evaluate_predictions
from audit_m1184_added_atom_predictor_smoke import predict_frequency
from audit_m1184_added_atom_predictor_smoke import train_model
from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from train_m653_dense_boundary_compiler import DEFAULT_P1_ATOM_ROOT
from train_m653_dense_boundary_compiler import DEFAULT_SHARED_ROOT
from train_m653_dense_boundary_compiler import load_atom_matrix
from research_sae_m393_mteb_tail_bm25_eval import load_matrix_rows


DEFAULT_OUTPUT_ROOT = Path('runs/m1185_dense_root_added_atom_predictor_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Dense/root feature smoke for tail-added atom prediction.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--limit-pairs', type=int, default=0)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--predict-k', type=int, default=5)
    parser.add_argument('--target-k', type=int, default=5)
    parser.add_argument('--max-vocab', type=int, default=256)
    parser.add_argument('--harm-lambda', type=float, default=1.0)
    parser.add_argument('--prior-weight', type=float, default=0.05)
    parser.add_argument('--ridge', type=float, default=10.0)

    # Arguments forwarded into M1184 pair construction.
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument(
        '--m1177-root',
        type=Path,
        default=Path('runs/m1177_tail_rank_distill_supervision_v1'),
    )
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    return parser.parse_args()


def query_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['dataset']), str(row['query_id'])


def load_query_features(
    *,
    records: list[dict[str, Any]],
    shared_root: Path,
    p1_atom_root: Path,
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    datasets = sorted({str(row['dataset']) for row in records})
    features: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    needed_by_dataset: dict[str, set[str]] = defaultdict(set)
    for row in records:
        dataset, query_id = query_key(row)
        needed_by_dataset[dataset].add(query_id)
    for dataset in datasets:
        queries = load_matrix_rows(shared_root / dataset / 'queries.jsonl')
        query_p1 = load_atom_matrix(
            p1_atom_root / dataset / 'queries.p1_atoms.jsonl',
            queries.ids,
        )
        query_index = {
            query_id: index
            for index, query_id in enumerate(queries.ids)
        }
        for query_id in needed_by_dataset[dataset]:
            index = query_index.get(query_id)
            if index is None:
                continue
            features[(dataset, query_id)] = {
                'p1': query_p1[index].astype(np.float32, copy=False),
                'root': queries.matrix[index].astype(np.float32, copy=False),
            }
    return features


def aggregate_query_targets(
    records: list[dict[str, Any]],
    *,
    target_k: int,
) -> dict[tuple[str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in records:
        key = query_key(row)
        if key not in grouped:
            grouped[key] = {
                'dataset': key[0],
                'fold': int(row['fold']),
                'pos': Counter(),
                'query_id': key[1],
                'risk': Counter(),
            }
        if row['source'] == 'rank_teacher_positive':
            for atom_id, value in row['positive_atoms'][:target_k]:
                grouped[key]['pos'][int(atom_id)] += float(value)
        elif row['source'] == 'harm_penalty':
            for atom_id, value in row['negative_atoms'][:target_k]:
                grouped[key]['risk'][int(atom_id)] += float(value)
    return grouped


def feature_vector(
    feature_parts: dict[str, np.ndarray],
    *,
    mode: str,
) -> np.ndarray:
    if mode == 'root':
        return feature_parts['root']
    if mode == 'p1':
        return feature_parts['p1']
    if mode == 'root_p1':
        return np.concatenate([feature_parts['root'], feature_parts['p1']])
    raise ValueError(f'unknown feature mode: {mode}')


def standardize(
    x_train: np.ndarray,
    x_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std = np.where(std < 1.0e-6, 1.0, std)
    return (
        ((x_train - mean) / std).astype(np.float64),
        ((x_eval - mean) / std).astype(np.float64),
    )


def transform_feature(
    prepared: dict[str, Any],
    x_eval: np.ndarray,
) -> np.ndarray:
    x_eval = x_eval.astype(np.float64).reshape(1, -1)
    return ((x_eval - prepared['x_mean']) / prepared['x_std'])[0].astype(
        np.float64,
    )


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm = np.where(norm < 1.0e-12, 1.0, norm)
    return (matrix / norm).astype(np.float64)


def train_fold_data(
    query_rows: dict[tuple[str, str], dict[str, Any]],
    query_features: dict[tuple[str, str], dict[str, np.ndarray]],
    *,
    fold: int,
    harm_lambda: float,
    max_vocab: int,
    mode: str,
) -> dict[str, Any]:
    train_keys = [
        key
        for key, row in query_rows.items()
        if int(row['fold']) != fold and key in query_features
    ]
    pos_prior: Counter[int] = Counter()
    risk_prior: Counter[int] = Counter()
    for key in train_keys:
        pos_prior.update(query_rows[key]['pos'])
        risk_prior.update(query_rows[key]['risk'])

    vocab_counter = Counter(pos_prior)
    for atom_id, value in risk_prior.items():
        if atom_id in vocab_counter:
            vocab_counter[atom_id] += 0.1 * float(value)
    vocab = [
        int(atom_id)
        for atom_id, _value in vocab_counter.most_common(max_vocab)
    ]
    atom_index = {atom_id: index for index, atom_id in enumerate(vocab)}

    x_rows = []
    y_pos_rows = []
    y_safe_rows = []
    for key in train_keys:
        row = query_rows[key]
        feature = feature_vector(query_features[key], mode=mode)
        y_pos = np.zeros(len(vocab), dtype=np.float32)
        y_safe = np.zeros(len(vocab), dtype=np.float32)
        for atom_id, value in row['pos'].items():
            if int(atom_id) in atom_index:
                y_pos[atom_index[int(atom_id)]] += float(value)
                y_safe[atom_index[int(atom_id)]] += float(value)
        for atom_id, value in row['risk'].items():
            if int(atom_id) in atom_index:
                y_safe[atom_index[int(atom_id)]] -= harm_lambda * float(value)
        x_rows.append(feature)
        y_pos_rows.append(y_pos)
        y_safe_rows.append(y_safe)

    if not x_rows or not vocab:
        raise ValueError('empty fold training data')

    return {
        'pos_prior': pos_prior,
        'risk_prior': risk_prior,
        'vocab': vocab,
        'x': np.stack(x_rows).astype(np.float32),
        'y_pos': np.stack(y_pos_rows).astype(np.float32),
        'y_safe': np.stack(y_safe_rows).astype(np.float32),
    }


def prepare_fold_data(
    fold_data: dict[str, Any],
    *,
    prior_weight: float,
    ridge: float,
) -> dict[str, Any]:
    x_train = fold_data['x']
    x_mean = x_train.mean(axis=0, keepdims=True)
    x_std = x_train.std(axis=0, keepdims=True)
    x_std = np.where(x_std < 1.0e-6, 1.0, x_std)
    x_train_std = ((x_train - x_mean) / x_std).astype(np.float64)
    x_train_l2 = l2_normalize(x_train_std)
    prior = np.asarray([
        float(fold_data['pos_prior'].get(atom_id, 0.0))
        for atom_id in fold_data['vocab']
    ])
    if prior.max(initial=0.0) > 0.0:
        prior = prior_weight * prior / prior.max()
    prepared: dict[str, Any] = {
        'prior': prior,
        'vocab': fold_data['vocab'],
        'x_mean': x_mean.astype(np.float64),
        'x_std': x_std.astype(np.float64),
        'x_train_std': x_train_std,
    }
    for target, y_train in [
        ('pos', fold_data['y_pos']),
        ('safe', fold_data['y_safe']),
    ]:
        weights = np.maximum(y_train, 0.0)
        denom = weights.sum(axis=0, keepdims=True).T
        denom = np.where(denom < 1.0e-12, 1.0, denom)
        centroids = (weights.T @ x_train_l2) / denom
        centroid_norm = np.linalg.norm(centroids, axis=1)
        prepared[f'centroids_{target}'] = centroids
        prepared[f'centroid_norm_{target}'] = centroid_norm
        y_mean = y_train.mean(axis=0, keepdims=True)
        y_centered = y_train.astype(np.float64) - y_mean
        gram = x_train_std @ x_train_std.T
        gram += max(float(ridge), 0.0) * np.eye(
            gram.shape[0],
            dtype=np.float64,
        )
        prepared[f'ridge_alpha_{target}'] = np.linalg.solve(gram, y_centered)
        prepared[f'ridge_y_mean_{target}'] = y_mean
    return prepared


def centroid_predict(
    *,
    prepared: dict[str, Any],
    x_eval: np.ndarray,
    target: str,
) -> list[int]:
    x_eval_n = transform_feature(prepared, x_eval)
    x_eval_n = l2_normalize(x_eval_n[None, :])[0]
    centroids = prepared[f'centroids_{target}']
    centroid_norm = prepared[f'centroid_norm_{target}']
    scores = centroids @ x_eval_n + prepared['prior']
    scores = np.where(centroid_norm > 0.0, scores, -1.0e9)
    order = np.argsort(-scores)
    return [int(prepared['vocab'][index]) for index in order]


def ridge_predict(
    *,
    prepared: dict[str, Any],
    x_eval: np.ndarray,
    target: str,
) -> list[int]:
    x_eval_n = transform_feature(prepared, x_eval)
    scores = (
        x_eval_n[None, :]
        @ prepared['x_train_std'].T
        @ prepared[f'ridge_alpha_{target}']
        + prepared[f'ridge_y_mean_{target}']
    )[0]
    order = np.argsort(-scores)
    return [int(prepared['vocab'][index]) for index in order]
    gram += max(float(ridge), 0.0) * np.eye(gram.shape[0], dtype=np.float64)
    alpha = np.linalg.solve(gram, y_centered)
    scores = (x_eval_n @ x_train_n.T @ alpha + y_mean)[0]
    order = np.argsort(-scores)
    return [int(fold_data['vocab'][index]) for index in order]


def run(args: argparse.Namespace) -> dict[str, Any]:
    records = build_pair_records(args)
    query_features = load_query_features(
        records=records,
        shared_root=args.shared_root,
        p1_atom_root=args.p1_atom_root,
    )
    query_rows = aggregate_query_targets(records, target_k=args.target_k)

    feature_modes = ('root', 'p1', 'root_p1')
    methods = ['frequency']
    for mode in feature_modes:
        methods.extend([
            f'{mode}_centroid_pos',
            f'{mode}_centroid_safe',
            f'{mode}_ridge_pos',
            f'{mode}_ridge_safe',
        ])
    predictions: dict[str, dict[int, list[int]]] = {
        method: {}
        for method in methods
    }

    for fold in range(args.folds):
        frequency_model = train_model(records, fold=fold, target_k=args.target_k)
        fold_data_by_mode = {
            mode: prepare_fold_data(
                train_fold_data(
                    query_rows,
                    query_features,
                    fold=fold,
                    harm_lambda=args.harm_lambda,
                    max_vocab=args.max_vocab,
                    mode=mode,
                ),
                prior_weight=args.prior_weight,
                ridge=args.ridge,
            )
            for mode in feature_modes
        }
        for row in records:
            if int(row['fold']) != fold:
                continue
            pair_uid = int(row['pair_uid'])
            predictions['frequency'][pair_uid] = predict_frequency(
                frequency_model,
                args.predict_k,
            )
            key = query_key(row)
            if key not in query_features:
                continue
            for mode in feature_modes:
                x_eval = feature_vector(query_features[key], mode=mode)
                fold_data = fold_data_by_mode[mode]
                predictions[f'{mode}_centroid_pos'][pair_uid] = (
                    centroid_predict(
                        prepared=fold_data,
                        x_eval=x_eval,
                        target='pos',
                    )[:args.predict_k]
                )
                predictions[f'{mode}_centroid_safe'][pair_uid] = (
                    centroid_predict(
                        prepared=fold_data,
                        x_eval=x_eval,
                        target='safe',
                    )[:args.predict_k]
                )
                predictions[f'{mode}_ridge_pos'][pair_uid] = (
                    ridge_predict(
                        prepared=fold_data,
                        x_eval=x_eval,
                        target='pos',
                    )[:args.predict_k]
                )
                predictions[f'{mode}_ridge_safe'][pair_uid] = (
                    ridge_predict(
                        prepared=fold_data,
                        x_eval=x_eval,
                        target='safe',
                    )[:args.predict_k]
                )

    return {
        'config': {
            'folds': args.folds,
            'harm_lambda': args.harm_lambda,
            'max_vocab': args.max_vocab,
            'predict_k': args.predict_k,
            'ridge': args.ridge,
            'target_k': args.target_k,
        },
        'method_metrics': {
            method: evaluate_predictions(records, method_predictions)
            for method, method_predictions in predictions.items()
        },
        'query_count': len(query_rows),
        'query_feature_count': len(query_features),
        'record_count': len(records),
        'schema': 'm1185_dense_root_added_atom_predictor_v1',
        'source_counts': dict(Counter(row['source'] for row in records)),
    }


def best_rows(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    rows = []
    for method, metrics in payload['method_metrics'].items():
        positive = metrics.get('rank_teacher_positive')
        harm = metrics.get('harm_penalty')
        if not positive or not harm:
            continue
        score = (
            positive['mean_recovered_share']
            - 0.5 * harm['unsafe_rate']
            - 0.25 * positive['unsafe_rate']
        )
        rows.append((method, {'score': score, 'positive': positive, 'harm': harm}))
    rows.sort(key=lambda item: item[1]['score'], reverse=True)
    return rows


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1185 Dense/Root Added Atom Predictor',
        '',
        'M1185 tests whether M1183 tail-added query atoms are predictable from',
        'dense-root and P1 query features under query-heldout folds.',
        '',
        f'- record_count: `{payload["record_count"]}`',
        f'- query_count: `{payload["query_count"]}`',
        f'- query_feature_count: `{payload["query_feature_count"]}`',
        f'- source_counts: `{payload["source_counts"]}`',
        f'- config: `{payload["config"]}`',
        '',
        '## Best Methods',
        '',
        '| Method | Pos recovered | Pos realized | Pos unsafe | Harm realized | Harm unsafe | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for method, row in best_rows(payload)[:12]:
        positive = row['positive']
        harm = row['harm']
        lines.append(
            f'| `{method}` | '
            f'{positive["mean_recovered_share"]:.3f} | '
            f'{positive["mean_realized_expected"]:.6f} | '
            f'{positive["unsafe_rate"]:.3f} | '
            f'{harm["mean_realized_expected"]:.6f} | '
            f'{harm["unsafe_rate"]:.3f} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Full Method Metrics',
        '',
        '| Method | Source | Hit | Recovered | Realized | Unsafe |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for method, source_rows in payload['method_metrics'].items():
        for source, row in source_rows.items():
            lines.append(
                f'| `{method}` | `{source}` | '
                f'{row["hit_rate"]:.3f} | '
                f'{row["mean_recovered_share"]:.3f} | '
                f'{row["mean_realized_expected"]:.6f} | '
                f'{row["unsafe_rate"]:.3f} |'
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- This is a predictability gate, not a ranking result.',
        '- A method is worth scaling only if it materially beats M1184 positive',
        '  recovery without increasing harm unsafe movement.',
        '- If dense/root features fail here, the M1183 target is compact but not',
        '  learnable as a blind first-stage query compiler.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'dense_root_added_atom_predictor.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps({
        'best_rows': best_rows(payload)[:8],
        'config': payload['config'],
        'query_count': payload['query_count'],
        'record_count': payload['record_count'],
        'source_counts': payload['source_counts'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
