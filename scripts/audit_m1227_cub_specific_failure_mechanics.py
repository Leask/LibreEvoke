#!/usr/bin/env python3
"""M1227 CUB-specific failure-mechanics audit.

M1225/M1226 showed a real macro signal but persistent row-level fragility.
This script deliberately does not introduce a new policy.  It reconstructs the
same LODO replay records and asks why the known failure rows remain fragile.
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
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from replay_m1226_guarded_cub_specific_native import BASE_SELECTOR
from replay_m1226_guarded_cub_specific_native import GATE_LABELS
from replay_m1226_guarded_cub_specific_native import collect_lodo_records
from replay_m1226_guarded_cub_specific_native import gated_records
from replay_m1226_guarded_cub_specific_native import predict_gate_scores
from replay_m1226_guarded_cub_specific_native import summarize_record_baseline
from replay_m1226_guarded_cub_specific_native import summarize_records
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1227_cub_specific_failure_mechanics_v1')
RANK_KEYS = ('map_at_100', 'mrr_at_20', 'ndcg_at_10')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1225/M1226 CUB-specific failure mechanics.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--records-jsonl', type=Path)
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
    parser.add_argument('--scale', type=float, default=1.0)
    return parser.parse_args()


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def record_features(
    record: dict[str, Any],
    *,
    include_oracle_baseline: bool = False,
) -> dict[str, float]:
    features = {
        name: finite(value)
        for name, value in record.get('features', {}).items()
    }
    if not include_oracle_baseline:
        return features
    for key in METRIC_KEYS:
        features[f'baseline_{key}'] = finite(
            record.get('baseline_metrics', {}).get(key),
        )
    return features


def feature_names(
    records: list[dict[str, Any]],
    *,
    include_oracle_baseline: bool = False,
) -> list[str]:
    return sorted({
        name
        for record in records
        for name in record_features(
            record,
            include_oracle_baseline=include_oracle_baseline,
        )
    })


def delta_flags(delta: dict[str, Any]) -> dict[str, bool]:
    values = {key: finite(delta.get(key, 0.0)) for key in METRIC_KEYS}
    rank_harm = any(values[key] < 0.0 for key in RANK_KEYS)
    return {
        'all_safe': all(value >= 0.0 for value in values.values()),
        'any_harm': any(value < 0.0 for value in values.values()),
        'cub_harm': values['candidate_upper_bound'] < 0.0,
        'cub_safe': values['candidate_upper_bound'] >= 0.0,
        'rank_harm': rank_harm,
        'rank_safe': not rank_harm,
        'recall_harm': values['recall_at_100'] < 0.0,
        'recall_safe': values['recall_at_100'] >= 0.0,
    }


def failure_class(delta: dict[str, Any]) -> str:
    flags = delta_flags(delta)
    parts = []
    if flags['recall_harm']:
        parts.append('recall')
    if flags['rank_harm']:
        parts.append('rank')
    if flags['cub_harm']:
        parts.append('cub')
    return '+'.join(parts) if parts else 'none'


def summarize_variant(records: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_records(records)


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
    for name, rows in variant_records.items():
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summarize_variant(rows),
        )
    return sources


def lodo_gate_scores(
    records: list[dict[str, Any]],
    datasets: list[str],
    *,
    label: str,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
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
    return all_scores, model_infos


def row_summary(
    *,
    datasets: list[str],
    records: list[dict[str, Any]],
    variant_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    rows = {}
    for dataset in datasets:
        dataset_records = [
            record for record in records
            if record['dataset'] == dataset
        ]
        if not dataset_records:
            continue
        baseline = summarize_record_baseline(dataset_records)
        variants = {}
        for name, candidate_records in variant_records.items():
            rows_for_dataset = [
                record for record in candidate_records
                if record['dataset'] == dataset
            ]
            source = source_row(
                baseline=baseline,
                name=name,
                summary=summarize_variant(rows_for_dataset),
            )
            source['failure_class'] = failure_class(
                source['delta_vs_baseline'],
            )
            variants[name] = source
        selected = [row for row in dataset_records if row['selected_count']]
        flags = [delta_flags(row['delta']) for row in selected]
        rows[dataset] = {
            'baseline': baseline,
            'selected_query_count': len(selected),
            'selected_query_share': (
                len(selected) / max(len(dataset_records), 1)
            ),
            'mean_selected_count': (
                sum(float(row['selected_count']) for row in dataset_records)
                / max(len(dataset_records), 1)
            ),
            'query_count': len(dataset_records),
            'query_flag_rates': query_flag_rates(flags),
            'variants': variants,
        }
    return rows


def query_flag_rates(flags: list[dict[str, bool]]) -> dict[str, float]:
    if not flags:
        return {}
    names = sorted({name for row in flags for name in row})
    return {
        name: sum(float(row[name]) for row in flags) / len(flags)
        for name in names
    }


def auc_for_feature(values: list[float], labels: list[int]) -> float | None:
    if len(set(labels)) < 2:
        return None
    arr = np.array(values, dtype=np.float64)
    mask = np.isfinite(arr)
    if int(mask.sum()) < 2:
        return None
    label_arr = np.array(labels, dtype=np.int64)[mask]
    if len(set(label_arr.tolist())) < 2:
        return None
    value_arr = arr[mask]
    try:
        auc = float(roc_auc_score(label_arr, value_arr))
    except ValueError:
        return None
    return max(auc, 1.0 - auc)


def feature_separation(
    records: list[dict[str, Any]],
    *,
    include_oracle_baseline: bool = False,
    labels: tuple[str, ...],
) -> dict[str, Any]:
    selected = [record for record in records if record['selected_count']]
    names = feature_names(
        selected,
        include_oracle_baseline=include_oracle_baseline,
    )
    out = {}
    for label in labels:
        label_values = [
            int(delta_flags(record['delta'])[label])
            for record in selected
        ]
        feature_rows = []
        for name in names:
            values = [
                record_features(
                    record,
                    include_oracle_baseline=include_oracle_baseline,
                ).get(name, math.nan)
                for record in selected
            ]
            auc = auc_for_feature(values, label_values)
            if auc is None:
                continue
            safe_values = [
                value for value, target in zip(values, label_values)
                if target == 1 and math.isfinite(value)
            ]
            harm_values = [
                value for value, target in zip(values, label_values)
                if target == 0 and math.isfinite(value)
            ]
            feature_rows.append({
                'auc_directionless': auc,
                'feature': name,
                'harm_mean': mean(harm_values),
                'safe_mean': mean(safe_values),
            })
        out[label] = {
            'class_share': mean(label_values),
            'record_count': len(selected),
            'top_features': sorted(
                feature_rows,
                key=lambda row: row['auc_directionless'],
                reverse=True,
            )[:12],
        }
    return out


def dataset_feature_separation(
    records: list[dict[str, Any]],
    *,
    datasets: list[str],
) -> dict[str, Any]:
    out = {}
    for dataset in datasets:
        dataset_records = [
            record for record in records
            if record['dataset'] == dataset and record['selected_count']
        ]
        if len(dataset_records) < 3:
            continue
        separation = feature_separation(
            dataset_records,
            include_oracle_baseline=False,
            labels=('all_safe', 'cub_safe', 'rank_safe', 'recall_safe'),
        )
        out[dataset] = {
            label: {
                'class_share': row['class_share'],
                'record_count': row['record_count'],
                'top_features': row['top_features'][:5],
            }
            for label, row in separation.items()
        }
    return out


def mean(values: list[float] | list[int]) -> float:
    if not values:
        return 0.0
    return sum(float(value) for value in values) / len(values)


def compact_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        'baseline_metrics': record['baseline_metrics'],
        'dataset': record['dataset'],
        'delta': record['delta'],
        'features': record['features'],
        'labels': {
            **record.get('labels', {}),
            **delta_flags(record['delta']),
        },
        'metrics': record['metrics'],
        'query_id': record['query_id'],
        'selected_count': record['selected_count'],
    }


def write_records_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(
                compact_record(record),
                sort_keys=True,
            ) + '\n')


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro_rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1227 CUB-Specific Failure Mechanics',
        '',
        'M1227 audits M1225/M1226 failure mechanics without adding a new',
        'policy.  It asks whether the query-level features already separate',
        'safe CUB-specific movement from row-level harm.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Scale: `{payload["scale"]}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro Replay Surface',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in macro_rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Row Failure Classes',
        '',
        '| Dataset | BaseClass | Base dRecall | Base dMAP | Base dNDCG | Base dMRR | Base dCUB | SelectedQ | AnyHarmQ |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    row_items = sorted(
        payload['row_summary'].items(),
        key=lambda item: item[1]['variants'][BASE_SELECTOR]['score'],
    )
    for dataset, row in row_items:
        source = row['variants'][BASE_SELECTOR]
        delta = source['delta_vs_baseline']
        any_harm = row['query_flag_rates'].get('any_harm', 0.0)
        lines.append(
            f'| `{dataset}` | `{source["failure_class"]}` | '
            f'{delta["recall_at_100"]:+.6f} | '
            f'{delta["map_at_100"]:+.6f} | '
            f'{delta["ndcg_at_10"]:+.6f} | '
            f'{delta["mrr_at_20"]:+.6f} | '
            f'{delta["candidate_upper_bound"]:+.6f} | '
            f'{row["selected_query_share"]:.3f} | '
            f'{any_harm:.3f} |'
        )
    lines.extend([
        '',
        '## Query-Time Feature Separability',
        '',
        '| Label | ClassShare | BestFeature | BestAUC | SafeMean | HarmMean |',
        '| --- | ---: | --- | ---: | ---: | ---: |',
    ])
    for label, row in payload['feature_separation'].items():
        best = row['top_features'][0] if row['top_features'] else None
        if best is None:
            lines.append(
                f'| `{label}` | {row["class_share"]:.3f} | n/a | n/a | n/a | n/a |',
            )
            continue
        lines.append(
            f'| `{label}` | {row["class_share"]:.3f} | '
            f'`{best["feature"]}` | {best["auc_directionless"]:.4f} | '
            f'{best["safe_mean"]:.4f} | {best["harm_mean"]:.4f} |'
        )
    lines.extend([
        '',
        '## Oracle Diagnostic Separability',
        '',
        'This table includes baseline eval metrics, so it is diagnostic only.',
        '',
        '| Label | ClassShare | BestFeature | BestAUC | SafeMean | HarmMean |',
        '| --- | ---: | --- | ---: | ---: | ---: |',
    ])
    for label, row in payload['oracle_feature_separation'].items():
        best = row['top_features'][0] if row['top_features'] else None
        if best is None:
            lines.append(
                f'| `{label}` | {row["class_share"]:.3f} | n/a | n/a | n/a | n/a |',
            )
            continue
        lines.append(
            f'| `{label}` | {row["class_share"]:.3f} | '
            f'`{best["feature"]}` | {best["auc_directionless"]:.4f} | '
            f'{best["safe_mean"]:.4f} | {best["harm_mean"]:.4f} |'
        )
    lines.extend(['', '## Interpretation', '', interpretation(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    row_summary_data = payload['row_summary']
    base_negative_rows = [
        dataset for dataset, row in row_summary_data.items()
        if row['variants'][BASE_SELECTOR]['failure_class'] != 'none'
    ]
    best_auc = 0.0
    best_feature = 'none'
    for row in payload['feature_separation'].values():
        if not row['top_features']:
            continue
        feature = row['top_features'][0]
        if feature['auc_directionless'] > best_auc:
            best_auc = feature['auc_directionless']
            best_feature = feature['feature']
    if best_auc >= 0.75:
        return (
            f'The current query-level features have a usable separation signal '
            f'({best_feature}, AUC {best_auc:.3f}), so the next step can test '
            'a narrow trained objective that directly models the failure '
            'classes instead of another threshold sweep.'
        )
    if base_negative_rows:
        return (
            'M1225 remains row-fragile and the existing query-level features '
            'do not cleanly separate safe movement from harm.  The next step '
            'should change candidate/source construction or train an '
            'atom-level objective with explicit row-risk supervision, not tune '
            'another post-hoc gate.'
        )
    return (
        'No row-level failure remains on this surface.  Promote the branch to '
        'broader validation rather than running more local gate variants.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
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
        records, folds = collect_lodo_records(
            conn,
            args=args,
            dataset_rows=dataset_rows,
        )
    variant_records = {BASE_SELECTOR: records}
    gate_models = []
    for label in GATE_LABELS:
        scores, model_infos = lodo_gate_scores(
            records,
            datasets,
            label=label,
        )
        variant_records[f'm1226_{label}_p05'] = gated_records(
            records,
            gate_scores=scores,
        )
        gate_models.append({
            'label': label,
            'models': model_infos,
        })
    output_json = args.output_json or (
        args.output_root / 'm1227_cub_specific_failure_mechanics.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1227_cub_specific_failure_mechanics.md'
    )
    records_jsonl = args.records_jsonl or (
        args.output_root / 'm1227_query_records.jsonl'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'feature_separation': feature_separation(
            records,
            include_oracle_baseline=False,
            labels=('all_safe', 'cub_safe', 'rank_safe', 'recall_safe'),
        ),
        'folds': folds,
        'gate_models': gate_models,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'records_jsonl': str(records_jsonl),
        },
        'oracle_feature_separation': feature_separation(
            records,
            include_oracle_baseline=True,
            labels=('all_safe', 'cub_safe', 'rank_safe', 'recall_safe'),
        ),
        'row_feature_separation': dataset_feature_separation(
            records,
            datasets=datasets,
        ),
        'row_summary': row_summary(
            datasets=datasets,
            records=records,
            variant_records=variant_records,
        ),
        'scale': args.scale,
        'schema': 'm1227_cub_specific_failure_mechanics_v1',
        'surface': {
            'baseline': baseline,
            'sources': build_sources(
                baseline=baseline,
                variant_records=variant_records,
            ),
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_records_jsonl(records_jsonl, records)
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'records_jsonl': payload['outputs']['records_jsonl'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
