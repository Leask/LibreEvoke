#!/usr/bin/env python3
"""M1223 CUB-guarded harm-aware native replay.

M1222 showed that harm-aware atom selection can improve ranking metrics but
still loses candidate upper bound.  M1223 keeps the same atom selector and adds
a query-level abstain gate trained on held-out native replay outcomes.

This is a support-risk experiment, not a new atom/scale sweep.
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
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1216_contrastive_atom_teacher_replay import allowed_atoms
from audit_m1216_contrastive_atom_teacher_replay import atom_contrast
from audit_m1216_contrastive_atom_teacher_replay import collect_examples
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1220_retrieval_conditioned_atom_observability import candidate_rows
from audit_m1221_harm_aware_atom_selector import predict_binary
from audit_m676_generated_posting_delta_feasibility import metric_delta
from replay_m1222_harm_aware_atom_selector_native import generated_query
from replay_m1222_harm_aware_atom_selector_native import mean_teacher_delta
from replay_m1222_harm_aware_atom_selector_native import select_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1223_cub_guarded_harm_aware_native_v1')
BASE_SELECTOR = 'm1222_harm_aware_top8_s0.5'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1222 selector with a CUB/support abstain gate.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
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
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--scale', type=float, default=0.5)
    return parser.parse_args()


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def query_features(predictions: list[tuple[int, float, float]]) -> dict[str, float]:
    if not predictions:
        return {
            'abs_delta_max': 0.0,
            'abs_delta_mean': 0.0,
            'abs_delta_sum': 0.0,
            'delta_mean': 0.0,
            'delta_sum': 0.0,
            'score_max': 0.0,
            'score_mean': 0.0,
            'score_min': 0.0,
            'score_sum': 0.0,
            'selected_count': 0.0,
        }
    scores = [float(score) for _atom_id, score, _delta in predictions]
    deltas = [float(delta) for _atom_id, _score, delta in predictions]
    abs_deltas = [abs(delta) for delta in deltas]
    return {
        'abs_delta_max': max(abs_deltas),
        'abs_delta_mean': sum(abs_deltas) / len(abs_deltas),
        'abs_delta_sum': sum(abs_deltas),
        'delta_mean': sum(deltas) / len(deltas),
        'delta_sum': sum(deltas),
        'score_max': max(scores),
        'score_mean': sum(scores) / len(scores),
        'score_min': min(scores),
        'score_sum': sum(scores),
        'selected_count': float(len(predictions)),
    }


def feature_names(records: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for record in records
        for name in record['features']
    })


def feature_matrix(
    records: list[dict[str, Any]],
    names: list[str],
) -> np.ndarray:
    return np.array([
        [finite(record['features'].get(name)) for name in names]
        for record in records
    ], dtype=np.float64)


def predict_gate_scores(
    train_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    *,
    label: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    labels = np.array([int(record['labels'][label]) for record in train_records])
    if len(set(labels.tolist())) < 2:
        return np.zeros(len(test_records), dtype=np.float64), {
            'label': label,
            'reason': 'single_class_train',
            'share': float(labels.mean()) if len(labels) else 0.0,
        }
    names = feature_names(train_records)
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1223,
        ),
    )
    model.fit(feature_matrix(train_records, names), labels)
    return model.predict_proba(feature_matrix(test_records, names))[:, 1], {
        'feature_count': len(names),
        'label': label,
        'reason': 'fit',
        'share': float(labels.mean()) if len(labels) else 0.0,
        'train_record_count': len(train_records),
    }


def replay_record(
    conn: psycopg.Connection[Any],
    *,
    example: dict[str, Any],
    predictions: list[tuple[int, float, float]],
    scale: float,
) -> dict[str, Any]:
    if not predictions:
        metrics = example['baseline_metrics']
    else:
        query = generated_query(
            example['context']['query'],
            predictions,
            scale=scale,
        )
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=example['context']['eval_args'],
            doc_ord_map_table=example['doc_ord_map_table'],
            query=query,
        )
        docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        metrics = metrics_for_query(
            docs,
            example['context']['qrels'],
            candidate_k=1000,
        )
    delta = metric_delta(example['baseline_metrics'], metrics)
    return {
        'baseline_metrics': example['baseline_metrics'],
        'dataset': example['dataset'],
        'delta': delta,
        'features': query_features(predictions),
        'labels': {
            'all_safe': all(value >= 0.0 for value in delta.values()),
            'cub_recall_safe': (
                delta['candidate_upper_bound'] >= 0.0
                and delta['recall_at_100'] >= 0.0
            ),
            'cub_safe': delta['candidate_upper_bound'] >= 0.0,
            'rank_safe': (
                delta['map_at_100'] >= 0.0
                and delta['ndcg_at_10'] >= 0.0
                and delta['mrr_at_20'] >= 0.0
            ),
        },
        'metrics': metrics,
        'query_id': f'{example["dataset"]}:{example["query_id"]}',
        'selected_count': len(predictions),
    }


def collect_lodo_records(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = []
    folds = []
    datasets = [row['dataset'] for row in dataset_rows]
    for heldout in datasets:
        train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_rows
            for row in dataset_row['atom_rows']
        ]
        train_examples = [
            row
            for dataset_row in train_rows
            for row in dataset_row['examples']
        ]
        test_examples = [
            row
            for dataset_row in dataset_rows
            if dataset_row['dataset'] == heldout
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(train_atoms)
        allowed = allowed_atoms(
            contrast,
            min_positive_count=2,
            min_ratio=1.5,
        )
        train_candidates = candidate_rows(train_examples, allowed, contrast)
        test_candidates = candidate_rows(test_examples, allowed, contrast)
        deltas = mean_teacher_delta(train_examples, allowed, top_n=8)
        target_scores, target_info = predict_binary(
            train_candidates,
            test_candidates,
            label='target',
        )
        harm_scores, harm_info = predict_binary(
            train_candidates,
            test_candidates,
            label='harm',
        )
        predictions = select_predictions(
            test_candidates,
            target_scores,
            harm_scores,
            deltas,
            top_n=8,
        )
        selected_query_count = 0
        for example in test_examples:
            query_key = f'{example["dataset"]}:{example["query_id"]}'
            record = replay_record(
                conn,
                example=example,
                predictions=predictions.get(query_key, []),
                scale=args.scale,
            )
            records.append(record)
            selected_query_count += int(bool(record['selected_count']))
        folds.append({
            'allowed_atom_count': len(allowed),
            'harm_model': harm_info,
            'heldout_dataset': heldout,
            'mean_delta_count': len(deltas),
            'query_count': len(test_examples),
            'selected_query_count': selected_query_count,
            'target_model': target_info,
            'test_candidate_count': len(test_candidates),
            'train_candidate_count': len(train_candidates),
        })
    return records, folds


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(record['metrics'][key]) for record in records) / len(records)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(record['selected_count']) for record in records)
            / len(records)
        ),
        'query_count': len(records),
    }


def summarize_record_baseline(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: (
            sum(float(record['baseline_metrics'][key]) for record in records)
            / len(records)
        )
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': 0.0,
        'query_count': len(records),
    }


def gated_records(
    records: list[dict[str, Any]],
    *,
    gate_scores: dict[str, float],
    threshold: float,
) -> list[dict[str, Any]]:
    out = []
    for record in records:
        if record['selected_count'] and gate_scores[record['query_id']] >= threshold:
            out.append(record)
        else:
            out.append({
                **record,
                'metrics': record['baseline_metrics'],
                'selected_count': 0,
            })
    return out


def build_sources(
    *,
    baseline: dict[str, Any],
    variant_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, records in variant_records.items():
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summarize_records(records),
        )
    return sources


def build_per_dataset_sources(
    *,
    datasets: list[str],
    records: list[dict[str, Any]],
    variant_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    out = {}
    for dataset in datasets:
        dataset_records = [
            record for record in records
            if record['dataset'] == dataset
        ]
        if not dataset_records:
            continue
        baseline = summarize_record_baseline(dataset_records)
        dataset_variants = {
            name: [
                record for record in rows
                if record['dataset'] == dataset
            ]
            for name, rows in variant_records.items()
        }
        out[dataset] = build_sources(
            baseline=baseline,
            variant_records=dataset_variants,
        )
    return out


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1223 CUB-Guarded Harm-Aware Native Replay',
        '',
        'M1223 keeps the M1222 atom selector and adds a LODO query-level',
        'abstain gate trained on native replay support-risk labels.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Scale: `{payload["scale"]}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    candidates = [
        row for name, row in payload['surface']['sources'].items()
        if name.startswith('m1223_')
    ]
    if not candidates:
        return 'No gated replay variants were evaluated.'
    best = max(candidates, key=lambda row: row['score'])
    if best['negative_metric_count'] == 0 and best['score'] > 0.0:
        return (
            'The support-risk gate preserves all macro metrics while improving '
            'native retrieval.  This route can be expanded.'
        )
    return (
        'The support-risk gate does not yet preserve all macro metrics.  The '
        'M1222 ranking signal remains real but CUB/support control is still '
        'insufficient.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_examples(conn, args=args, dataset=dataset))
        all_examples = [
            row
            for dataset_row in dataset_rows
            for row in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        records, folds = collect_lodo_records(
            conn,
            args=args,
            dataset_rows=dataset_rows,
        )
    variant_records = {
        BASE_SELECTOR: records,
    }
    gate_models = []
    for label in ('cub_safe', 'cub_recall_safe', 'all_safe', 'rank_safe'):
        all_scores = {}
        model_infos = []
        for heldout in datasets:
            train_records = [
                record for record in records
                if record['dataset'] != heldout
            ]
            test_records = [
                record for record in records
                if record['dataset'] == heldout
            ]
            scores, info = predict_gate_scores(
                train_records,
                test_records,
                label=label,
            )
            model_infos.append({'heldout_dataset': heldout, **info})
            for record, score in zip(test_records, scores, strict=True):
                all_scores[record['query_id']] = float(score)
        gate_models.append({
            'label': label,
            'models': model_infos,
        })
        gated = gated_records(records, gate_scores=all_scores, threshold=0.5)
        name = f'm1223_{label}_p05'
        variant_records[name] = gated
    sources = build_sources(
        baseline=baseline,
        variant_records=variant_records,
    )
    per_dataset = build_per_dataset_sources(
        datasets=datasets,
        records=records,
        variant_records=variant_records,
    )
    output_json = args.output_json or (
        args.output_root / 'm1223_cub_guarded_harm_aware_native.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1223_cub_guarded_harm_aware_native.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'gate_models': gate_models,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'scale': args.scale,
        'schema': 'm1223_cub_guarded_harm_aware_native_v1',
        'surface': {
            'baseline': baseline,
            'per_dataset_sources': per_dataset,
            'sources': sources,
        },
    }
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
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
