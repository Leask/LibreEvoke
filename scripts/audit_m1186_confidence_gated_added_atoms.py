#!/usr/bin/env python3
"""M1186 confidence gate for M1185 dense/root centroid predictions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1184_added_atom_predictor_smoke import build_pair_records
from audit_m1184_added_atom_predictor_smoke import evaluate_predictions
from audit_m1185_dense_root_added_atom_predictor import aggregate_query_targets
from audit_m1185_dense_root_added_atom_predictor import feature_vector
from audit_m1185_dense_root_added_atom_predictor import load_query_features
from audit_m1185_dense_root_added_atom_predictor import prepare_fold_data
from audit_m1185_dense_root_added_atom_predictor import query_key
from audit_m1185_dense_root_added_atom_predictor import train_fold_data
from audit_m1185_dense_root_added_atom_predictor import transform_feature
from train_m653_dense_boundary_compiler import DEFAULT_P1_ATOM_ROOT
from train_m653_dense_boundary_compiler import DEFAULT_SHARED_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN


DEFAULT_OUTPUT_ROOT = Path('runs/m1186_confidence_gated_added_atoms_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep confidence gates for M1185 centroid predictions.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--limit-pairs', type=int, default=0)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--target-k', type=int, default=10)
    parser.add_argument('--candidate-k', type=int, default=10)
    parser.add_argument('--max-vocab', type=int, default=256)
    parser.add_argument('--harm-lambda', type=float, default=1.0)
    parser.add_argument('--prior-weight', type=float, default=0.05)
    parser.add_argument('--ridge', type=float, default=10.0)
    parser.add_argument('--threshold-quantiles',
                        default='0.00,0.25,0.50,0.70,0.80,0.90,0.95')
    parser.add_argument('--max-atom-grid', default='1,2,3,5,10')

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


def parse_float_list(value: str) -> list[float]:
    return [
        float(item.strip())
        for item in value.split(',')
        if item.strip()
    ]


def parse_int_list(value: str) -> list[int]:
    return [
        int(item.strip())
        for item in value.split(',')
        if item.strip()
    ]


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1.0e-12:
        return vector
    return vector / norm


def centroid_scores(
    *,
    prepared: dict[str, Any],
    x_eval: np.ndarray,
    target: str,
) -> np.ndarray:
    x_eval_n = l2_normalize(transform_feature(prepared, x_eval))
    centroids = prepared[f'centroids_{target}']
    centroid_norm = prepared[f'centroid_norm_{target}']
    scores = centroids @ x_eval_n + prepared['prior']
    return np.where(centroid_norm > 0.0, scores, -1.0e9)


def build_scored_candidates(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, dict[int, list[tuple[int, float]]]]]:
    records = build_pair_records(args)
    query_features = load_query_features(
        records=records,
        shared_root=args.shared_root,
        p1_atom_root=args.p1_atom_root,
    )
    query_rows = aggregate_query_targets(records, target_k=args.target_k)
    modes = ('root', 'p1')
    scored: dict[str, dict[int, list[tuple[int, float]]]] = {
        f'{mode}_centroid_pos': {}
        for mode in modes
    }
    for fold in range(args.folds):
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
            for mode in modes
        }
        for row in records:
            if int(row['fold']) != fold:
                continue
            key = query_key(row)
            if key not in query_features:
                continue
            pair_uid = int(row['pair_uid'])
            for mode in modes:
                prepared = fold_data_by_mode[mode]
                x_eval = feature_vector(query_features[key], mode=mode)
                scores = centroid_scores(
                    prepared=prepared,
                    x_eval=x_eval,
                    target='pos',
                )
                order = np.argsort(-scores)[:args.candidate_k]
                scored[f'{mode}_centroid_pos'][pair_uid] = [
                    (int(prepared['vocab'][index]), float(scores[index]))
                    for index in order
                ]
    return records, scored


def apply_gate(
    candidates: dict[int, list[tuple[int, float]]],
    *,
    max_atoms: int,
    threshold: float,
) -> dict[int, list[int]]:
    output = {}
    for pair_uid, rows in candidates.items():
        output[pair_uid] = [
            atom_id
            for atom_id, score in rows[:max_atoms]
            if score >= threshold
        ]
    return output


def run(args: argparse.Namespace) -> dict[str, Any]:
    records, scored = build_scored_candidates(args)
    quantiles = parse_float_list(args.threshold_quantiles)
    max_atom_grid = parse_int_list(args.max_atom_grid)
    sweeps = []
    for method, candidates in scored.items():
        all_scores = [
            score
            for rows in candidates.values()
            for _atom_id, score in rows
            if score > -1.0e8
        ]
        if not all_scores:
            continue
        for quantile in quantiles:
            threshold = float(np.quantile(all_scores, quantile))
            for max_atoms in max_atom_grid:
                predictions = apply_gate(
                    candidates,
                    max_atoms=max_atoms,
                    threshold=threshold,
                )
                metrics = evaluate_predictions(records, predictions)
                positive = metrics.get('rank_teacher_positive', {})
                harm = metrics.get('harm_penalty', {})
                pass_gate = (
                    positive.get('mean_recovered_share', 0.0) > 0.080
                    and harm.get('unsafe_rate', 1.0) < 0.063
                    and positive.get('unsafe_rate', 1.0) <= 0.058
                )
                score = (
                    positive.get('mean_recovered_share', 0.0)
                    - 0.5 * harm.get('unsafe_rate', 0.0)
                    - 0.25 * positive.get('unsafe_rate', 0.0)
                )
                sweeps.append({
                    'method': method,
                    'max_atoms': max_atoms,
                    'pass_gate': pass_gate,
                    'positive': positive,
                    'harm': harm,
                    'score': score,
                    'threshold': threshold,
                    'threshold_quantile': quantile,
                })
    sweeps.sort(key=lambda row: row['score'], reverse=True)
    return {
        'config': {
            'candidate_k': args.candidate_k,
            'folds': args.folds,
            'max_atom_grid': max_atom_grid,
            'target_k': args.target_k,
            'threshold_quantiles': quantiles,
        },
        'record_count': len(records),
        'schema': 'm1186_confidence_gated_added_atoms_v1',
        'source_counts': dict(Counter(row['source'] for row in records)),
        'sweeps': sweeps,
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    passing = [row for row in payload['sweeps'] if row['pass_gate']]
    lines = [
        '# M1186 Confidence-Gated Added Atoms',
        '',
        'M1186 sweeps confidence thresholds for M1185 root/P1 centroid',
        'predictions.  It tests whether the wider Top10 positive signal can be',
        'made safe enough before any larger training run.',
        '',
        f'- record_count: `{payload["record_count"]}`',
        f'- source_counts: `{payload["source_counts"]}`',
        f'- config: `{payload["config"]}`',
        f'- passing_gate_count: `{len(passing)}`',
        '',
        'Gate requires positive recovered > 0.080, harm unsafe < 0.063, and',
        'positive unsafe <= 0.058.',
        '',
        '## Best Sweeps',
        '',
        '| Method | Q | Max atoms | Pos recovered | Pos unsafe | Harm unsafe | Score | Pass |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['sweeps'][:20]:
        positive = row['positive']
        harm = row['harm']
        lines.append(
            f'| `{row["method"]}` | {row["threshold_quantile"]:.2f} | '
            f'{row["max_atoms"]} | '
            f'{positive.get("mean_recovered_share", 0.0):.3f} | '
            f'{positive.get("unsafe_rate", 0.0):.3f} | '
            f'{harm.get("unsafe_rate", 0.0):.3f} | '
            f'{row["score"]:.6f} | {row["pass_gate"]} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If no sweep passes the gate, the M1185 wider positive signal is not',
        '  safe enough for blind first-stage compiler training.',
        '- If a sweep passes, the next step is native replay with exactly that',
        '  confidence policy before model scaling.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'confidence_gated_added_atoms.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps({
        'best': payload['sweeps'][:8],
        'config': payload['config'],
        'passing_gate_count': sum(
            1 for row in payload['sweeps'] if row['pass_gate']
        ),
        'record_count': payload['record_count'],
        'source_counts': payload['source_counts'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
