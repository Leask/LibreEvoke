#!/usr/bin/env python3
"""Two-stage approximation for the M1309 all-safe oracle.

M1310 collapsed to all-baseline because the single-stage candidate ranker saw
the same baseline feature vector as positive on abstain queries and negative on
move queries.  M1311 separates the problem:

1. query-level move/abstain detector;
2. source selector among movement targets only when the detector fires.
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
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1252_signed_sum_policy_stability import summarize_rows
from audit_m1252_signed_sum_policy_stability import worst_rows
from audit_m1309_query_delta_oracle_upper_bound import source_summary
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1310_query_delta_oracle_ranker import DEFAULT_RISK_DATASETS
from train_m1310_query_delta_oracle_ranker import fold_rows
from train_m1310_query_delta_oracle_ranker import parse_floats
from train_m1310_query_delta_oracle_ranker import variant_name

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1311_two_stage_query_delta_oracle_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M1311 two-stage query-delta oracle smoke.',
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


def finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({name for row in rows for name in row['features']})


def matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([
        [finite(row['features'].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def train_binary(rows: list[dict[str, Any]], names: list[str], label: str) -> Any:
    y = np.array([int(row[label]) for row in rows], dtype=np.int64)
    if len(set(y.tolist())) < 2:
        return int(y[0]) if len(y) else 0
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=2000,
            random_state=1311,
        ),
    )
    model.fit(matrix(rows, names), y)
    return model


def predict_binary(model: Any, rows: list[dict[str, Any]], names: list[str]) -> list[float]:
    if isinstance(model, int):
        return [float(model) for _row in rows]
    probabilities = model.predict_proba(matrix(rows, names))
    classes = list(model[-1].classes_)
    if 1 not in classes:
        return [0.0 for _row in rows]
    index = classes.index(1)
    return [float(row[index]) for row in probabilities]


def group_by_query(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row['query_id']), []).append(row)
    return out


def safe_std(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.std(np.array(values, dtype=np.float64)))


def query_features(rows: list[dict[str, Any]]) -> dict[str, float]:
    movement_rows = [row for row in rows if row['variant'] != 'baseline']
    out = {
        'movement_candidate_count': float(len(movement_rows)),
    }
    feature_keys = sorted({
        key for row in movement_rows for key in row.get('features', {})
    })
    for key in feature_keys:
        values = [finite(row['features'].get(key)) for row in movement_rows]
        values = [value for value in values if math.isfinite(value)]
        out[f'agg_{key}_max'] = max(values, default=0.0)
        out[f'agg_{key}_mean'] = sum(values) / len(values) if values else 0.0
        out[f'agg_{key}_min'] = min(values, default=0.0)
        out[f'agg_{key}_std'] = safe_std(values)
    for row in movement_rows:
        prefix = str(row['variant'])
        for key, value in row.get('features', {}).items():
            out[f'{prefix}__{key}'] = finite(value)
    return out


def chosen_variant(rows: list[dict[str, Any]]) -> str:
    chosen = [row for row in rows if row['chosen']]
    if not chosen:
        return 'baseline'
    return str(chosen[0]['variant'])


def query_training_rows(candidate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for query_id, rows in group_by_query(candidate_rows).items():
        chosen = chosen_variant(rows)
        out.append({
            'chosen_variant': chosen,
            'dataset': rows[0]['dataset'],
            'features': query_features(rows),
            'heldout_dataset': rows[0]['heldout_dataset'],
            'move': chosen != 'baseline',
            'query_id': query_id,
        })
    return out


def source_training_rows(candidate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for query_id, rows in group_by_query(candidate_rows).items():
        chosen = chosen_variant(rows)
        if chosen == 'baseline':
            continue
        q_features = query_features(rows)
        for row in rows:
            if row['variant'] == 'baseline':
                continue
            features = dict(row['features'])
            for key, value in q_features.items():
                features[f'query__{key}'] = value
            out.append({
                'chosen_source': row['variant'] == chosen,
                'dataset': row['dataset'],
                'features': features,
                'heldout_dataset': row['heldout_dataset'],
                'query_id': query_id,
                'row': row,
                'variant': row['variant'],
            })
    return out


def f1_score(precision: float, recall: float) -> float:
    if precision + recall <= 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def choose_f1_threshold(rows: list[dict[str, Any]], scores: list[float]) -> float:
    candidates = sorted(set([0.5, *scores]))
    best = (0.0, 1.1)
    labels = [bool(row['move']) for row in rows]
    for threshold in candidates:
        predicted = [score >= threshold for score in scores]
        tp = sum(int(pred and label) for pred, label in zip(predicted, labels))
        fp = sum(int(pred and not label) for pred, label in zip(predicted, labels))
        fn = sum(int((not pred) and label) for pred, label in zip(predicted, labels))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        score = f1_score(precision, recall)
        if score > best[0]:
            best = (score, threshold)
    return best[1]


def choose_source_rows(
    *,
    candidate_rows: list[dict[str, Any]],
    move_model: Any,
    move_names: list[str],
    source_model: Any,
    source_names: list[str],
    threshold: float,
) -> tuple[list[dict[str, Any]], Counter[str], dict[str, float]]:
    by_query = group_by_query(candidate_rows)
    query_rows = query_training_rows(candidate_rows)
    query_by_id = {row['query_id']: row for row in query_rows}
    move_scores = {
        row['query_id']: score
        for row, score in zip(
            query_rows,
            predict_binary(move_model, query_rows, move_names),
            strict=True,
        )
    }
    selected = []
    choices: Counter[str] = Counter()
    exact = 0
    oracle_move = 0
    predicted_move = 0
    true_move = 0
    false_move = 0
    missed_move = 0
    source_exact = 0
    for query_id, rows in by_query.items():
        chosen = chosen_variant(rows)
        oracle_is_move = chosen != 'baseline'
        should_move = move_scores.get(query_id, 0.0) >= threshold
        if not should_move:
            selected_row = next(row for row in rows if row['variant'] == 'baseline')
        else:
            q_features = query_by_id[query_id]['features']
            movement_rows = []
            for row in rows:
                if row['variant'] == 'baseline':
                    continue
                features = dict(row['features'])
                for key, value in q_features.items():
                    features[f'query__{key}'] = value
                movement_rows.append({
                    'features': features,
                    'row': row,
                    'variant': row['variant'],
                })
            source_scores = predict_binary(source_model, movement_rows, source_names)
            selected_row = max(
                zip(movement_rows, source_scores, strict=True),
                key=lambda item: (
                    item[1],
                    float(item[0]['features'].get('selected_count', 0.0)),
                    item[0]['variant'],
                ),
            )[0]['row']
        choices[str(selected_row['variant'])] += 1
        selected.append(selected_row)
        predicted_is_move = selected_row['variant'] != 'baseline'
        exact += int(selected_row['variant'] == chosen)
        oracle_move += int(oracle_is_move)
        predicted_move += int(predicted_is_move)
        true_move += int(oracle_is_move and predicted_is_move)
        false_move += int((not oracle_is_move) and predicted_is_move)
        missed_move += int(oracle_is_move and not predicted_is_move)
        source_exact += int(
            oracle_is_move
            and predicted_is_move
            and selected_row['variant'] == chosen
        )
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
        'source_exact_when_moved': source_exact / true_move if true_move else 0.0,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    )
    lines = [
        '# M1311 Two-Stage Query-Delta Oracle Smoke',
        '',
        'M1311 separates M1309 oracle approximation into move/abstain',
        'detection and movement-source selection.',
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
        '| Heldout | Policy | Exact | MovePrecision | MoveRecall | SourceExact | PredMove | OracleMove |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for fold in payload['folds']:
        for policy, diag in fold['diagnostics'].items():
            lines.append(
                f"| `{fold['heldout_dataset']}` | `{policy}` | "
                f"{diag['exact_match']:.4f} | "
                f"{diag['move_precision']:.4f} | "
                f"{diag['move_recall']:.4f} | "
                f"{diag['source_exact_when_moved']:.4f} | "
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
    sources = payload['surface']['sources']
    fixed = sources.get('signed_sum_s1')
    best = max(
        [
            row for name, row in sources.items()
            if name.startswith('two_stage_')
        ],
        key=lambda row: row['score'],
        default=None,
    )
    if best is None:
        return 'M1311 produced no two-stage predictions.'
    if (
        best['score'] > 0
        and best['negative_metric_count'] == 0
        and payload['diagnostics'][best['variant']]['move_recall'] > 0.10
    ):
        return (
            f'{best["variant"]} gives a non-zero safe approximation signal.  '
            'Inspect full metrics before scaling.'
        )
    if fixed and best['score'] > fixed['score']:
        return (
            f'{best["variant"]} beats fixed signed_sum but is not clean enough. '
            'Improve the source selector before scaling.'
        )
    return (
        'Two-stage structure does not recover the M1309 oracle with current '
        'features.  The next change must add stronger observable context.'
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

    query_rows = query_training_rows(all_candidate_rows)
    source_rows = source_training_rows(all_candidate_rows)
    move_names = feature_names(query_rows)
    source_names = feature_names(source_rows)
    predicted_by_policy = {
        'two_stage_p05': [],
        'two_stage_train_f1': [],
    }
    choices_by_policy: dict[str, Counter[str]] = {
        name: Counter() for name in predicted_by_policy
    }
    fold_rows_out = []
    for heldout in datasets:
        train_query = [
            row for row in query_rows if row['heldout_dataset'] != heldout
        ]
        test_candidates = [
            row for row in all_candidate_rows if row['heldout_dataset'] == heldout
        ]
        train_source = [
            row for row in source_rows if row['heldout_dataset'] != heldout
        ]
        move_model = train_binary(train_query, move_names, 'move')
        source_model = train_binary(train_source, source_names, 'chosen_source')
        train_scores = predict_binary(move_model, train_query, move_names)
        thresholds = {
            'two_stage_p05': 0.5,
            'two_stage_train_f1': choose_f1_threshold(train_query, train_scores),
        }
        fold_diag = {}
        for policy, threshold in thresholds.items():
            selected, choices, diagnostics = choose_source_rows(
                candidate_rows=test_candidates,
                move_model=move_model,
                move_names=move_names,
                source_model=source_model,
                source_names=source_names,
                threshold=threshold,
            )
            predicted_by_policy[policy].extend(selected)
            choices_by_policy[policy].update(choices)
            fold_diag[policy] = diagnostics | {'threshold': threshold}
        fold_rows_out.append({
            'diagnostics': fold_diag,
            'heldout_dataset': heldout,
            'test_queries': len(group_by_query(test_candidates)),
            'train_queries': len(train_query),
        })

    oracle_rows = [row for row in all_candidate_rows if row['chosen']]
    fixed_rows = {
        variant_name(mode, scale): [
            row for row in all_candidate_rows
            if row['variant'] == variant_name(mode, scale)
        ]
        for mode in modes for scale in scales
    }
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
    }
    for policy, rows in predicted_by_policy.items():
        sources[policy] = source_summary(
            baseline=baseline,
            name=policy,
            rows=rows,
        )
    for name, rows in fixed_rows.items():
        sources[name] = source_summary(
            baseline=baseline,
            name=name,
            rows=rows,
        )

    diagnostics = {}
    for policy in predicted_by_policy:
        totals = {
            key: sum(float(row['diagnostics'][policy][key]) for row in fold_rows_out)
            for key in ('false_move', 'missed_move', 'oracle_move_count',
                        'predicted_move_count', 'query_count')
        }
        totals['move_precision'] = (
            (totals['predicted_move_count'] - totals['false_move'])
            / totals['predicted_move_count']
            if totals['predicted_move_count'] else 0.0
        )
        totals['move_recall'] = (
            (totals['oracle_move_count'] - totals['missed_move'])
            / totals['oracle_move_count']
            if totals['oracle_move_count'] else 0.0
        )
        totals['exact_match'] = sum(
            float(row['diagnostics'][policy]['exact_match'])
            * row['diagnostics'][policy]['query_count']
            for row in fold_rows_out
        ) / max(totals['query_count'], 1.0)
        source_hits = sum(
            float(row['diagnostics'][policy]['source_exact_when_moved'])
            * (
                row['diagnostics'][policy]['oracle_move_count']
                - row['diagnostics'][policy]['missed_move']
            )
            for row in fold_rows_out
        )
        true_moves = (
            totals['oracle_move_count'] - totals['missed_move']
        )
        totals['source_exact_when_moved'] = (
            source_hits / true_moves if true_moves else 0.0
        )
        diagnostics[policy] = totals

    output_json = args.output_json or args.output_root / 'm1311_two_stage.json'
    output_md = args.output_md or args.output_root / 'm1311_two_stage.md'
    payload = {
        'choice_counts': {
            name: dict(counter) for name, counter in choices_by_policy.items()
        },
        'config': {
            'datasets': datasets,
            'limit_queries': args.limit_queries,
            'modes': modes,
            'scales': list(scales),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'diagnostics': diagnostics,
        'elapsed_seconds': time.monotonic() - started,
        'feature_names': {
            'move': move_names,
            'source': source_names,
        },
        'folds': fold_rows_out,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1311_two_stage_query_delta_oracle_v1',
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
