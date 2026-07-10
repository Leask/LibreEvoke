#!/usr/bin/env python3
"""Train a deployable smoke ranker for the M1309 all-safe oracle.

M1309 proved query-level oracle capacity over fixed query-delta movement
targets.  M1310 tests whether that oracle is observable from query-time
movement-source features before any larger constrained-objective training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1252_signed_sum_policy_stability import dataset_summary
from audit_m1252_signed_sum_policy_stability import evaluate_policy_rows
from audit_m1252_signed_sum_policy_stability import summarize_rows
from audit_m1252_signed_sum_policy_stability import worst_rows
from audit_m1309_query_delta_oracle_upper_bound import baseline_row
from audit_m1309_query_delta_oracle_upper_bound import choose_oracle
from audit_m1309_query_delta_oracle_upper_bound import source_summary
from replay_m1225_cub_specific_atom_native import mean_cub_delta
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1310_query_delta_oracle_ranker_v1')
DEFAULT_RISK_DATASETS = (
    'cqadupstack,fiqa,webis-touche2020,nfcorpus,dbpedia-entity,'
    'scidocs,trec-covid'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M1310 query-delta oracle ranker smoke.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_RISK_DATASETS)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--modes', default='signed_sum,mean_teacher')
    parser.add_argument('--scales', default='0.5,0.75,1.0')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variant_name(mode: str, scale: float) -> str:
    return f'{mode}_s{scale:g}'


def finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def prediction_features(
    *,
    mode: str,
    scale: float,
    selected: list[tuple[int, float, float]],
) -> dict[str, float]:
    scores = [float(row[1]) for row in selected]
    deltas = [float(row[2]) for row in selected]
    abs_deltas = [abs(value) for value in deltas]
    weighted = [score * delta for score, delta in zip(scores, deltas)]
    sum_score = sum(scores)
    sum_delta = sum(deltas)
    sum_abs_delta = sum(abs_deltas)
    count = len(selected)
    return {
        'abs_delta_max': max(abs_deltas, default=0.0),
        'abs_delta_mean': sum_abs_delta / count if count else 0.0,
        'abs_delta_sum': sum_abs_delta,
        'delta_max': max(deltas, default=0.0),
        'delta_mean': sum_delta / count if count else 0.0,
        'delta_min': min(deltas, default=0.0),
        'delta_sum': sum_delta,
        'is_baseline': 0.0,
        'is_mean_teacher': 1.0 if mode == 'mean_teacher' else 0.0,
        'is_signed_sum': 1.0 if mode == 'signed_sum' else 0.0,
        'negative_delta_count': sum(1 for value in deltas if value < 0.0),
        'positive_delta_count': sum(1 for value in deltas if value > 0.0),
        'scale': scale,
        'score_delta_sum': sum(weighted),
        'score_max': max(scores, default=0.0),
        'score_mean': sum_score / count if count else 0.0,
        'score_sum': sum_score,
        'selected_count': float(count),
        'signed_abs_ratio': (
            sum_delta / sum_abs_delta if sum_abs_delta > 0.0 else 0.0
        ),
    }


def baseline_features() -> dict[str, float]:
    return {
        'abs_delta_max': 0.0,
        'abs_delta_mean': 0.0,
        'abs_delta_sum': 0.0,
        'delta_max': 0.0,
        'delta_mean': 0.0,
        'delta_min': 0.0,
        'delta_sum': 0.0,
        'is_baseline': 1.0,
        'is_mean_teacher': 0.0,
        'is_signed_sum': 0.0,
        'negative_delta_count': 0.0,
        'positive_delta_count': 0.0,
        'scale': 0.0,
        'score_delta_sum': 0.0,
        'score_max': 0.0,
        'score_mean': 0.0,
        'score_sum': 0.0,
        'selected_count': 0.0,
        'signed_abs_ratio': 0.0,
    }


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({name for row in rows for name in row['features']})


def matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([
        [finite(row['features'].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def labels(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array([int(row['chosen']) for row in rows], dtype=np.int64)


def train_model(rows: list[dict[str, Any]], names: list[str]) -> Any:
    y = labels(rows)
    if len(set(y.tolist())) < 2:
        return int(y[0]) if len(y) else 0
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=2000,
            random_state=1310,
        ),
    )
    model.fit(matrix(rows, names), y)
    return model


def predict_scores(model: Any, rows: list[dict[str, Any]], names: list[str]) -> list[float]:
    if isinstance(model, int):
        return [float(model) for _row in rows]
    probabilities = model.predict_proba(matrix(rows, names))
    classes = list(model[-1].classes_)
    if 1 not in classes:
        return [0.0 for _row in rows]
    index = classes.index(1)
    return [float(row[index]) for row in probabilities]


def build_candidate_rows(
    *,
    examples: list[dict[str, Any]],
    modes: list[str],
    prediction_by_variant: dict[str, dict[str, list[tuple[int, float, float]]]],
    scales: tuple[float, ...],
    variant_rows: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    by_query: dict[str, list[dict[str, Any]]] = {}
    for example in examples:
        base = baseline_row(example)
        base['features'] = baseline_features()
        by_query[base['query_id']] = [base]
    for name, rows in variant_rows.items():
        for row in rows:
            by_query[str(row['query_id'])].append(dict(row, variant=name))

    for mode in modes:
        predictions = prediction_by_variant[mode]
        for scale in scales:
            name = variant_name(mode, scale)
            for query_id, rows in by_query.items():
                selected = predictions.get(query_id, [])
                for row in rows:
                    if row['variant'] != name:
                        continue
                    row['features'] = prediction_features(
                        mode=mode,
                        scale=scale,
                        selected=selected,
                    )

    out = []
    for rows in by_query.values():
        chosen = choose_oracle(rows, kind='all_safe')
        chosen_variant = chosen['variant'].split(':', 1)[1]
        for row in rows:
            if 'features' not in row:
                row['features'] = baseline_features()
            row['chosen'] = row['variant'] == chosen_variant
            out.append(row)
    return out


def choose_by_model(
    rows: list[dict[str, Any]],
    scores: list[float],
) -> tuple[list[dict[str, Any]], Counter[str], dict[str, float]]:
    by_query: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    for row, score in zip(rows, scores, strict=True):
        by_query.setdefault(str(row['query_id']), []).append((score, row))
    selected = []
    exact = 0
    oracle_move = 0
    predicted_move = 0
    true_move = 0
    false_move = 0
    missed_move = 0
    choices: Counter[str] = Counter()
    for candidates in by_query.values():
        chosen = max(
            candidates,
            key=lambda item: (
                item[0],
                float(item[1]['features'].get('selected_count', 0.0)),
                item[1]['variant'],
            ),
        )[1]
        oracle = next(row for _score, row in candidates if row['chosen'])
        choices[str(chosen['variant'])] += 1
        selected.append(chosen)
        if chosen['variant'] == oracle['variant']:
            exact += 1
        oracle_is_move = oracle['variant'] != 'baseline'
        predicted_is_move = chosen['variant'] != 'baseline'
        oracle_move += int(oracle_is_move)
        predicted_move += int(predicted_is_move)
        true_move += int(oracle_is_move and predicted_is_move)
        false_move += int((not oracle_is_move) and predicted_is_move)
        missed_move += int(oracle_is_move and not predicted_is_move)
    total = max(len(by_query), 1)
    return selected, choices, {
        'exact_match': exact / total,
        'false_move': false_move,
        'missed_move': missed_move,
        'move_precision': true_move / predicted_move if predicted_move else 0.0,
        'move_recall': true_move / oracle_move if oracle_move else 0.0,
        'oracle_move_count': oracle_move,
        'predicted_move_count': predicted_move,
        'query_count': len(by_query),
    }


def fold_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset_rows: list[dict[str, Any]],
    heldout: str,
    modes: list[str],
    scales: tuple[float, ...],
) -> list[dict[str, Any]]:
    train_sets = [row for row in dataset_rows if row['dataset'] != heldout]
    train_atoms = [
        row for dataset_row in train_sets for row in dataset_row['atom_rows']
    ]
    train_examples = [
        row for dataset_row in train_sets for row in dataset_row['examples']
    ]
    test_examples = [
        row
        for dataset_row in dataset_rows
        if dataset_row['dataset'] == heldout
        for row in dataset_row['examples']
    ]
    contrast = atom_contrast(train_atoms)
    fold_allowed = allowed_atoms(contrast)
    mean_delta = mean_cub_delta(train_examples, fold_allowed, top_n=8)
    prediction_by_variant = {}
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    for mode in modes:
        predictions = predictions_for_mode(
            test_examples,
            fold_allowed,
            mean_delta=mean_delta,
            mode=mode,
        )
        prediction_by_variant[mode] = predictions
        for scale in scales:
            name = variant_name(mode, scale)
            variant_rows[name] = evaluate_policy_rows(
                conn,
                examples=test_examples,
                predictions=predictions,
                scale=scale,
            )
    return build_candidate_rows(
        examples=test_examples,
        modes=modes,
        prediction_by_variant=prediction_by_variant,
        scales=scales,
        variant_rows=variant_rows,
    )


def negative_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(1 for row in rows if float(row['delta'][key]) < 0.0)
        for key in METRIC_KEYS
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    sources = payload['surface']['sources']
    rows = sorted(
        sources.items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    )
    lines = [
        '# M1310 Query-Delta Oracle Ranker Smoke',
        '',
        'M1310 trains a LODO binary ranker to approximate the M1309',
        '`oracle_all_safe` choice from query-time movement-source features.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Native Replay From Predicted Choices',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        if name == 'baseline':
            continue
        lines.append(
            f"| `{name}` | {row['summary']['mean_selected_count']:.3f} | "
            f"{row['negative_metric_count']} | "
            f"{fmt_delta(row['delta_vs_baseline'])} | "
            f"{row['score']:.6f} |"
        )
    lines.extend([
        '',
        '## Fold Diagnostics',
        '',
        '| Heldout | Exact | MovePrecision | MoveRecall | PredMove | OracleMove |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['folds']:
        diag = row['diagnostics']
        lines.append(
            f"| `{row['heldout_dataset']}` | "
            f"{diag['exact_match']:.4f} | "
            f"{diag['move_precision']:.4f} | "
            f"{diag['move_recall']:.4f} | "
            f"{diag['predicted_move_count']} | "
            f"{diag['oracle_move_count']} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    pred = payload['surface']['sources']['predicted_ranker']
    oracle = payload['surface']['sources']['oracle_all_safe']
    fixed = payload['surface']['sources'].get('signed_sum_s1')
    diagnostics = payload['diagnostics']
    if (
        pred['score'] > 0
        and pred['negative_metric_count'] == 0
        and diagnostics['move_recall'] >= 0.25
    ):
        return (
            'M1310 finds a deployable approximation signal.  Proceed to native '
            'replay on full shared15 before larger objective training.'
        )
    if fixed and pred['score'] > fixed['score']:
        return (
            'The ranker beats fixed signed_sum but is not clean enough.  Improve '
            'observability/features before training a larger objective.'
        )
    if oracle['score'] > 0 and pred['score'] <= 0:
        return (
            'Oracle capacity exists but current query-time features cannot '
            'approximate it.  Do not train deeper on this feature set.'
        )
    return (
        'M1310 does not find a deployable approximation of the oracle.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    modes = parse_csv(args.modes)
    scales = parse_floats(args.scales)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        all_candidate_rows = []
        for heldout in datasets:
            rows = fold_rows(
                conn,
                args=args,
                dataset_rows=dataset_rows,
                heldout=heldout,
                modes=modes,
                scales=scales,
            )
            for row in rows:
                row['heldout_dataset'] = heldout
            all_candidate_rows.extend(rows)

    all_names = feature_names(all_candidate_rows)
    predicted_rows = []
    oracle_rows = []
    fixed_rows = {variant_name(mode, scale): [] for mode in modes for scale in scales}
    folds = []
    for heldout in datasets:
        train_rows = [
            row for row in all_candidate_rows
            if row['heldout_dataset'] != heldout
        ]
        test_rows = [
            row for row in all_candidate_rows
            if row['heldout_dataset'] == heldout
        ]
        model = train_model(train_rows, all_names)
        scores = predict_scores(model, test_rows, all_names)
        selected, choices, diagnostics = choose_by_model(test_rows, scores)
        predicted_rows.extend(selected)
        oracle_rows.extend(row for row in test_rows if row['chosen'])
        for name in fixed_rows:
            fixed_rows[name].extend(row for row in test_rows if row['variant'] == name)
        folds.append({
            'choice_counts': dict(choices),
            'diagnostics': diagnostics,
            'heldout_dataset': heldout,
            'test_rows': len(test_rows),
            'train_rows': len(train_rows),
        })

    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
        'oracle_all_safe': source_summary(
            baseline=baseline,
            name='oracle_all_safe',
            rows=oracle_rows,
        ),
        'predicted_ranker': source_summary(
            baseline=baseline,
            name='predicted_ranker',
            rows=predicted_rows,
        ),
    }
    for name, rows in fixed_rows.items():
        sources[name] = source_summary(
            baseline=baseline,
            name=name,
            rows=rows,
        )

    output_json = args.output_json or args.output_root / 'm1310_ranker.json'
    output_md = args.output_md or args.output_root / 'm1310_ranker.md'
    total_diag = {
        key: sum(float(row['diagnostics'][key]) for row in folds)
        for key in ('false_move', 'missed_move', 'oracle_move_count',
                    'predicted_move_count', 'query_count')
    }
    total_diag['move_precision'] = (
        (total_diag['predicted_move_count'] - total_diag['false_move'])
        / total_diag['predicted_move_count']
        if total_diag['predicted_move_count'] else 0.0
    )
    total_diag['move_recall'] = (
        (total_diag['oracle_move_count'] - total_diag['missed_move'])
        / total_diag['oracle_move_count']
        if total_diag['oracle_move_count'] else 0.0
    )
    total_diag['exact_match'] = sum(
        float(row['diagnostics']['exact_match']) * row['diagnostics']['query_count']
        for row in folds
    ) / max(total_diag['query_count'], 1.0)
    payload = {
        'config': {
            'datasets': datasets,
            'limit_queries': args.limit_queries,
            'modes': modes,
            'scales': list(scales),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'diagnostics': total_diag,
        'elapsed_seconds': time.monotonic() - started,
        'feature_names': all_names,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1310_query_delta_oracle_ranker_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
    }
    payload['interpretation'] = interpret(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'diagnostics': payload['diagnostics'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
