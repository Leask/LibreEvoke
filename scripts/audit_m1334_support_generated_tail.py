#!/usr/bin/env python3
"""M1334 support-generated tail source audit.

M1333 rejected candidate-self tail admission. M1334 moves earlier: generate
tail candidates from query-time native document support, then ask whether those
support-generated atoms can recover M1330 oracle tail targets without bringing
too much harm.

This is a target/harm frontier audit. It does not run native retrieval.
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from audit_m1331_source_choice_observability import DEFAULT_ORACLE_JSON
from audit_m1331_source_choice_observability import load_oracle_labels
from audit_m1332_source_objective_construction import build_sources_for_fold
from audit_m1332_source_objective_construction import learn_atom_priors
from audit_m1332_source_objective_construction import numeric
from audit_m1332_source_objective_construction import prediction_map
from audit_m1332_source_objective_construction import target_harm_sets
from audit_m1333_candidate_tail_admission import class_weights
from audit_m1333_candidate_tail_admission import finalize
from audit_m1333_candidate_tail_admission import policy_score
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1317_two_stage_native import prefix_only_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1334_support_generated_tail_v1')
SUPPORT_KEYS = (
    'top100_impact_sum',
    'top100_rank_inv_sum',
    'boundary95_100_impact_sum',
    'tail100_256_impact_sum',
    'top256_impact_sum',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit support-generated tail atoms beyond rank_prefix.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--oracle-json', type=Path, default=DEFAULT_ORACLE_JSON)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--max-support-tail-candidates', type=int, default=128)
    parser.add_argument('--tail-top-values', default='1,2')
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    return [int(part) for part in value.split(',') if part.strip()]


def support_score(features: dict[str, float], mode: str) -> float:
    if mode == 'support_top100':
        return numeric(features.get('support_top100_impact_sum'))
    if mode == 'support_boundary_tail':
        return (
            numeric(features.get('support_boundary95_100_impact_sum'))
            + numeric(features.get('support_tail100_256_impact_sum'))
        )
    if mode == 'support_tail':
        return numeric(features.get('support_tail100_256_impact_sum'))
    raise ValueError(f'unknown support mode: {mode}')


def support_atom_features(
    *,
    atom_id: int,
    candidate_map: dict[int, tuple[float, float]],
    fill_map: dict[int, tuple[float, float]],
    prior: dict[str, float],
    support: dict[str, float],
) -> dict[str, float]:
    candidate_score, candidate_delta = candidate_map.get(atom_id, (0.0, 0.0))
    fill_score, fill_delta = fill_map.get(atom_id, (0.0, 0.0))
    features = {
        f'support_{key}': numeric(value)
        for key, value in support.items()
    }
    features.update({
        'candidate_delta': candidate_delta,
        'candidate_score': candidate_score,
        'fill_delta': fill_delta,
        'fill_score': fill_score,
        'in_candidate_self': 1.0 if atom_id in candidate_map else 0.0,
        'in_rank_fill': 1.0 if atom_id in fill_map else 0.0,
        'prior_log_ratio_abs': numeric(prior.get('log_ratio_abs')),
        'prior_log_ratio_count': numeric(prior.get('log_ratio_count')),
        'prior_negative_count': numeric(prior.get('negative_count')),
        'prior_positive_count': numeric(prior.get('positive_count')),
        'prior_score': numeric(prior.get('prior_score')),
    })
    return features


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for row in rows
        for name in row['features']
    })


def matrix(rows: list[dict[str, Any]], names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([
        [numeric(row['features'].get(name, 0.0)) for name in names]
        for row in rows
    ], dtype=float)
    y = np.array([1 if row['label'] == 'target' else 0 for row in rows])
    return x, y


def train_model_for_tail(rows: list[dict[str, Any]], names: list[str]) -> Any | None:
    _x, y = matrix(rows, names)
    if len(set(y.tolist())) < 2:
        return None
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        HistGradientBoostingClassifier(
            l2_regularization=0.05,
            max_iter=150,
            max_leaf_nodes=15,
            random_state=1334,
        ),
    )
    x, _y = matrix(rows, names)
    model.fit(x, y, histgradientboostingclassifier__sample_weight=class_weights(y))
    return model


def score_rows(
    rows: list[dict[str, Any]],
    names: list[str],
    model: Any | None,
) -> None:
    if model is None or not rows:
        for row in rows:
            row['model_score'] = 0.0
        return
    x, _y = matrix(rows, names)
    scores = model.predict_proba(x)[:, 1]
    for row, score in zip(rows, scores, strict=True):
        row['model_score'] = float(score)


def choose_model_threshold(
    rows: list[dict[str, Any]],
    *,
    min_precision: float,
    min_selected: int = 5,
) -> float | None:
    scored = sorted(
        [
            (numeric(row.get('model_score')), row['label'] == 'target')
            for row in rows
        ],
        key=lambda item: item[0],
        reverse=True,
    )
    target_hits = 0
    best_threshold = None
    best_hits = -1
    for index, (score, is_target) in enumerate(scored, start=1):
        if is_target:
            target_hits += 1
        if index < min_selected:
            continue
        precision = target_hits / index
        if precision >= min_precision and target_hits > best_hits:
            best_hits = target_hits
            best_threshold = score
    return best_threshold


def build_support_tail_rows(
    *,
    allowed: set[int],
    examples: list[dict[str, Any]],
    labels: dict[str, dict[str, str]],
    max_candidates: int,
    priors: dict[int, dict[str, float]],
    source_predictions: dict[str, dict[str, list[tuple[int, float, float]]]],
    support_maps: dict[str, dict[int, dict[str, float]]],
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        family = labels.get(key, {}).get('family', 'baseline')
        per_family = source_predictions[key]
        target, _harm = target_harm_sets(family=family, per_family=per_family)
        prefix_atoms = {
            int(atom_id)
            for atom_id, _score, _delta in per_family['rank_prefix']
        }
        target_tail = target - prefix_atoms
        candidate_map = prediction_map(per_family['candidate_self'])
        fill_map = prediction_map(per_family['rank_fill'])
        support = support_maps.get(key, {})
        candidates = []
        for atom_id, support_row in support.items():
            atom_id = int(atom_id)
            if atom_id in prefix_atoms or atom_id not in allowed:
                continue
            features = support_atom_features(
                atom_id=atom_id,
                candidate_map=candidate_map,
                fill_map=fill_map,
                prior=priors.get(atom_id, {}),
                support=support_row,
            )
            rank_score = support_score(features, 'support_top100')
            if rank_score <= 0.0:
                continue
            candidates.append((rank_score, atom_id, features))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        for _score, atom_id, features in candidates[:max_candidates]:
            rows.append({
                'atom_id': atom_id,
                'dataset': example['dataset'],
                'features': features,
                'label': 'target' if atom_id in target_tail else 'harm',
                'query_id': key,
            })
    return rows


def empty_metrics() -> dict[str, float]:
    return {
        'harm_hit': 0.0,
        'harm_total': 0.0,
        'pred_count': 0.0,
        'query_count': 0.0,
        'target_hit': 0.0,
        'target_total': 0.0,
    }


def add_query_eval(
    metrics: dict[str, float],
    *,
    selected: list[dict[str, Any]],
    tail_rows: list[dict[str, Any]],
) -> None:
    target_total = sum(1 for row in tail_rows if row['label'] == 'target')
    harm_total = sum(1 for row in tail_rows if row['label'] == 'harm')
    target_hit = sum(1 for row in selected if row['label'] == 'target')
    harm_hit = sum(1 for row in selected if row['label'] == 'harm')
    metrics['query_count'] += 1.0
    metrics['pred_count'] += len(selected)
    metrics['target_total'] += target_total
    metrics['harm_total'] += harm_total
    metrics['target_hit'] += target_hit
    metrics['harm_hit'] += harm_hit


def evaluate_policies(
    rows: list[dict[str, Any]],
    *,
    tail_top_values: list[int],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row['query_id'], []).append(row)
    policies = {}
    modes = (
        'model_score',
        'prior_score',
        'support_boundary_tail',
        'support_tail',
        'support_top100',
    )
    for mode in modes:
        for top_n in tail_top_values:
            metrics = empty_metrics()
            for query_rows in grouped.values():
                if mode == 'model_score':
                    ranked = sorted(
                        query_rows,
                        key=lambda row: (
                            -numeric(row.get('model_score')),
                            row['atom_id'],
                        ),
                    )
                elif mode == 'prior_score':
                    ranked = sorted(
                        query_rows,
                        key=lambda row: (
                            -numeric(row['features'].get('prior_score')),
                            row['atom_id'],
                        ),
                    )
                else:
                    ranked = sorted(
                        query_rows,
                        key=lambda row: (
                            -support_score(row['features'], mode),
                            row['atom_id'],
                        ),
                    )
                add_query_eval(
                    metrics,
                    selected=ranked[:top_n],
                    tail_rows=query_rows,
                )
            policies[f'{mode}_top{top_n}'] = finalize(metrics)
    return policies


def evaluate_threshold_policy(
    rows: list[dict[str, Any]],
    *,
    cap_per_query: int,
    threshold: float | None,
) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row['query_id'], []).append(row)
    metrics = empty_metrics()
    for query_rows in grouped.values():
        ranked = sorted(
            query_rows,
            key=lambda row: (
                -numeric(row.get('model_score')),
                row['atom_id'],
            ),
        )
        if threshold is None:
            selected = []
        else:
            selected = [
                row for row in ranked
                if numeric(row.get('model_score')) >= threshold
            ][:cap_per_query]
        add_query_eval(metrics, selected=selected, tail_rows=query_rows)
    return finalize(metrics)


def source_predictions_for_fold(
    *,
    allowed: set[int],
    examples: list[dict[str, Any]],
    fill_predictions: dict[str, list[tuple[int, float, float]]],
    prefix_predictions: dict[str, list[tuple[int, float, float]]],
) -> dict[str, dict[str, list[tuple[int, float, float]]]]:
    return build_sources_for_fold(
        allowed=allowed,
        examples=examples,
        fill_predictions=fill_predictions,
        prefix_predictions=prefix_predictions,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    labels = load_oracle_labels(args.oracle_json)
    tail_top_values = parse_int_csv(args.tail_top_values)
    all_test_rows = []
    threshold_aggregate: dict[str, dict[str, float]] = {}
    fold_summaries = []
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            collect_cub_examples(conn, args=args, dataset=dataset)
            for dataset in datasets
        ]
        support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
        for heldout in datasets:
            train_dataset_rows = [
                row for row in dataset_rows if row['dataset'] != heldout
            ]
            test_dataset_rows = [
                row for row in dataset_rows if row['dataset'] == heldout
            ]
            train_atoms = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['atom_rows']
            ]
            train_examples = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in test_dataset_rows
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            fold_allowed = allowed_atoms(contrast)
            train_rows = candidate_rows(train_examples, fold_allowed, contrast)
            test_rows = candidate_rows(test_examples, fold_allowed, contrast)
            names = feature_names(train_rows)
            prefix_model = train_model(train_rows, names)
            train_targets, train_harms = target_harm_by_rows(train_rows)
            train_probs = predict_prob(prefix_model, train_rows, names)
            prefix_threshold, train_summary = choose_threshold(
                train_rows,
                train_probs,
                harms=train_harms,
                max_per_query=3,
                targets=train_targets,
            )
            train_prefix = selected_rows_by_threshold(
                train_rows,
                train_probs,
                max_per_query=3,
                threshold=prefix_threshold,
            )
            test_probs = predict_prob(prefix_model, test_rows, names)
            test_prefix = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=prefix_threshold,
            )
            train_prefix_predictions = prefix_only_predictions(
                train_prefix,
                geometry='uniform_l1',
            )
            test_prefix_predictions = prefix_only_predictions(
                test_prefix,
                geometry='uniform_l1',
            )
            train_fill_predictions = build_two_tier_predictions(
                train_prefix,
                train_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            test_fill_predictions = build_two_tier_predictions(
                test_prefix,
                test_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            train_sources = source_predictions_for_fold(
                allowed=fold_allowed,
                examples=train_examples,
                fill_predictions=train_fill_predictions,
                prefix_predictions=train_prefix_predictions,
            )
            test_sources = source_predictions_for_fold(
                allowed=fold_allowed,
                examples=test_examples,
                fill_predictions=test_fill_predictions,
                prefix_predictions=test_prefix_predictions,
            )
            priors = learn_atom_priors(train_examples, labels, train_sources)
            train_tail = build_support_tail_rows(
                allowed=fold_allowed,
                examples=train_examples,
                labels=labels,
                max_candidates=args.max_support_tail_candidates,
                priors=priors,
                source_predictions=train_sources,
                support_maps=support_maps,
            )
            test_tail = build_support_tail_rows(
                allowed=fold_allowed,
                examples=test_examples,
                labels=labels,
                max_candidates=args.max_support_tail_candidates,
                priors=priors,
                source_predictions=test_sources,
                support_maps=support_maps,
            )
            tail_names = feature_names(train_tail)
            tail_model = train_model_for_tail(train_tail, tail_names)
            score_rows(train_tail, tail_names, tail_model)
            score_rows(test_tail, tail_names, tail_model)
            fold_policies = evaluate_policies(
                test_tail,
                tail_top_values=tail_top_values,
            )
            fold_thresholds = {}
            for min_precision in (0.5, 0.75):
                score_threshold = choose_model_threshold(
                    train_tail,
                    min_precision=min_precision,
                )
                fold_thresholds[f'p{int(min_precision * 100)}'] = score_threshold
                for cap in tail_top_values:
                    name = f'model_thr_p{int(min_precision * 100)}_cap{cap}'
                    row = evaluate_threshold_policy(
                        test_tail,
                        cap_per_query=cap,
                        threshold=score_threshold,
                    )
                    fold_policies[name] = row
                    aggregate = threshold_aggregate.setdefault(name, empty_metrics())
                    for key in empty_metrics():
                        aggregate[key] += row[key]
            all_test_rows.extend(test_tail)
            fold_summaries.append({
                'allowed_atom_count': len(fold_allowed),
                'heldout_dataset': heldout,
                'policy_metrics': fold_policies,
                'query_count': len(test_examples),
                'tail_feature_count': len(tail_names),
                'tail_label_counts': dict(Counter(
                    row['label'] for row in test_tail
                )),
                'tail_row_count': len(test_tail),
                'thresholds': fold_thresholds,
                'threshold': prefix_threshold,
                'train_summary': train_summary,
            })
    policies = evaluate_policies(all_test_rows, tail_top_values=tail_top_values)
    policies.update({
        name: finalize(metrics)
        for name, metrics in threshold_aggregate.items()
    })
    auc = tail_auc(all_test_rows)
    output_json = args.output_json or (
        args.output_root / 'm1334_support_generated_tail.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1334_support_generated_tail.md'
    )
    payload = {
        'auc': auc,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': fold_summaries,
        'oracle_json': str(args.oracle_json),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'policies': policies,
        'schema': 'm1334_support_generated_tail_v1',
        'tail_label_counts': dict(Counter(row['label'] for row in all_test_rows)),
    }
    payload['interpretation'] = interpret(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def tail_auc(rows: list[dict[str, Any]]) -> dict[str, float]:
    y = np.array([1 if row['label'] == 'target' else 0 for row in rows])
    scores = np.array([numeric(row.get('model_score')) for row in rows])
    if len(set(y.tolist())) < 2:
        return {'average_precision': 0.0, 'roc_auc': 0.5}
    return {
        'average_precision': float(average_precision_score(y, scores)),
        'roc_auc': float(roc_auc_score(y, scores)),
    }


def interpret(payload: dict[str, Any]) -> str:
    policies = payload['policies']
    best = max(policies, key=lambda name: policy_score(policies[name]))
    best_row = policies[best]
    if (
        best_row['precision'] >= 0.5
        and best_row['target_recall'] >= 0.35
        and best_row['harm_precision'] <= 0.5
    ):
        return (
            f'{best} creates a usable support-generated tail frontier. Run a '
            'hard-row native replay before full shared15.'
        )
    return (
        'Support-generated tail atoms are still too noisy. Do not run native '
        'replay; redesign candidate generation or move to a different source.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['policies'].items(),
        key=lambda item: policy_score(item[1]),
        reverse=True,
    )
    lines = [
        '# M1334 Support-Generated Tail',
        '',
        'M1334 generates tail atoms from native document-support instead of',
        'admitting candidate-self tail atoms.',
        '',
        f'- Oracle labels: `{payload["oracle_json"]}`',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Tail labels: `{payload["tail_label_counts"]}`',
        f'- Model ROC-AUC: `{payload["auc"]["roc_auc"]:.4f}`',
        f'- Model AP: `{payload["auc"]["average_precision"]:.4f}`',
        '',
        '## Support Tail Frontier',
        '',
        '| Policy | TargetRecall | Precision | HarmPrecision | HarmRecall | PredCount | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{row["harm_recall"]:.4f} | {row["mean_pred_count"]:.3f} | '
            f'{policy_score(row):.4f} |'
        )
    lines.extend([
        '',
        '## Per-Dataset Best Policy',
        '',
        '| Dataset | BestPolicy | TargetRecall | Precision | HarmPrecision | PredCount |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for fold in payload['folds']:
        best = max(
            fold['policy_metrics'],
            key=lambda name: policy_score(fold['policy_metrics'][name]),
        )
        row = fold['policy_metrics'][best]
        lines.append(
            f'| `{fold["heldout_dataset"]}` | `{best}` | '
            f'{row["target_recall"]:.4f} | {row["precision"]:.4f} | '
            f'{row["harm_precision"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
