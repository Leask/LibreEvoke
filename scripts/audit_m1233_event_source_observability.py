#!/usr/bin/env python3
"""M1233 event/source observability audit.

M1230-M1232 tried to push native context directly onto atom candidates and
failed.  M1233 moves one level up: can query-local action events be separated
before attaching atoms to them?

Each query exposes the existing high/mid/low proposal actions as candidate
events.  Labels still come from the CUB-specific teacher surface, but the
features are query-time action delta summaries plus qrels-free native rank
context.  No atom deltas are generated or replayed in this audit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1228_native_rank_context_observability import build_native_feature_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1233_event_source_observability_v1')
GROUPS = ('action_only', 'event_delta_only', 'native_action', 'combined')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit action-event source observability.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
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
    return parser.parse_args()


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return 0.0
    return sum(values) / len(values)


def action_label(rows: list[dict[str, Any]]) -> str:
    labels = {str(row.get('label')) for row in rows}
    if 'positive_cub_target' in labels:
        return 'target'
    if 'negative_cub_harm' in labels:
        return 'harm'
    return 'other'


def event_delta_features(
    rows: list[dict[str, Any]],
    contrast: dict[int, dict[str, float]],
) -> dict[str, float]:
    if not rows:
        return {
            'event_abs_delta_max': 0.0,
            'event_abs_delta_mean': 0.0,
            'event_abs_delta_sum': 0.0,
            'event_atom_count': 0.0,
            'event_changed_count': 0.0,
            'event_delta_sum': 0.0,
            'event_harm_prior_sum': 0.0,
            'event_pos_prior_sum': 0.0,
            'event_removed_count': 0.0,
            'event_added_count': 0.0,
        }
    abs_delta = [abs(float(row['delta'])) for row in rows]
    signed_delta = [float(row['delta']) for row in rows]
    pos_prior = []
    harm_prior = []
    contrast_abs = []
    contrast_ratio = []
    for row in rows:
        prior = contrast.get(int(row['atom_id']), {})
        pos_prior.append(float(prior.get('positive_abs', 0.0)))
        harm_prior.append(float(prior.get('negative_abs', 0.0)))
        contrast_abs.append(float(prior.get('contrast_abs', 0.0)))
        contrast_ratio.append(math.log1p(float(prior.get(
            'contrast_ratio',
            0.0,
        ))))
    kinds = [str(row.get('kind')) for row in rows]
    total_abs = sum(abs_delta)
    return {
        'event_abs_delta_max': max(abs_delta),
        'event_abs_delta_mean': mean(abs_delta),
        'event_abs_delta_sum': total_abs,
        'event_added_count': float(kinds.count('added')),
        'event_atom_count': float(len(rows)),
        'event_changed_count': float(kinds.count('changed')),
        'event_contrast_abs_mean': mean(contrast_abs),
        'event_contrast_abs_sum': sum(contrast_abs),
        'event_contrast_ratio_log_mean': mean(contrast_ratio),
        'event_delta_sum': sum(signed_delta),
        'event_harm_prior_mean': mean(harm_prior),
        'event_harm_prior_sum': sum(harm_prior),
        'event_pos_prior_mean': mean(pos_prior),
        'event_pos_prior_sum': sum(pos_prior),
        'event_removed_count': float(kinds.count('removed')),
        'event_top1_abs_share': (max(abs_delta) / total_abs) if total_abs else 0.0,
        'event_top3_abs_share': (
            sum(sorted(abs_delta, reverse=True)[:3]) / total_abs
        ) if total_abs else 0.0,
        'event_top8_abs_share': (
            sum(sorted(abs_delta, reverse=True)[:8]) / total_abs
        ) if total_abs else 0.0,
    }


def event_records(
    examples: list[dict[str, Any]],
    *,
    contrast: dict[int, dict[str, float]],
    native_features: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    records = []
    for example in examples:
        query_key = f'{example["dataset"]}:{example["query_id"]}'
        native = native_features.get(query_key, {})
        for action in ACTION_NAMES:
            rows = example['query_delta_rows'].get(action, [])
            label = action_label(rows)
            features = {
                'bias': 1.0,
                **{f'action_{name}': float(action == name)
                   for name in ACTION_NAMES},
                **event_delta_features(rows, contrast),
                **native,
            }
            records.append({
                'action': action,
                'dataset': example['dataset'],
                'features': features,
                'harm': label == 'harm',
                'query_id': example['query_id'],
                'target': label == 'target',
            })
    return records


def keep_group(
    records: list[dict[str, Any]],
    group: str,
) -> list[dict[str, Any]]:
    if group == 'combined':
        return records
    out = []
    for record in records:
        if group == 'action_only':
            features = {
                key: value
                for key, value in record['features'].items()
                if key.startswith('action_')
                or key == 'bias'
            }
        elif group == 'event_delta_only':
            features = {
                key: value
                for key, value in record['features'].items()
                if not key.startswith('native_')
            }
        elif group == 'native_action':
            features = {
                key: value
                for key, value in record['features'].items()
                if key.startswith('native_')
                or key.startswith('action_')
                or key == 'bias'
            }
        else:
            raise ValueError(f'unknown group: {group}')
        out.append({**record, 'features': features})
    return out


def feature_names(records: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for record in records
        for name in record['features']
    })


def feature_matrix(records: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([
        [finite(record['features'].get(name)) for name in names]
        for record in records
    ], dtype=np.float64)


def make_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1233,
        ),
    )


def select_top_by_query(
    records: list[dict[str, Any]],
    scores: list[float],
    *,
    top_n: int,
) -> dict[str, list[str]]:
    by_query: dict[str, list[tuple[float, str]]] = {}
    for record, score in zip(records, scores, strict=True):
        key = f'{record["dataset"]}:{record["query_id"]}'
        by_query.setdefault(key, []).append((float(score), str(record['action'])))
    return {
        key: [
            action for _score, action in sorted(
                values,
                key=lambda item: (-item[0], item[1]),
            )[:top_n]
        ]
        for key, values in by_query.items()
    }


def target_harm_by_records(
    records: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    targets: dict[str, set[str]] = {}
    harms: dict[str, set[str]] = {}
    for record in records:
        key = f'{record["dataset"]}:{record["query_id"]}'
        targets.setdefault(key, set())
        harms.setdefault(key, set())
        if record['target']:
            targets[key].add(str(record['action']))
        if record['harm']:
            harms[key].add(str(record['action']))
    return targets, harms


def update_selection_stats(
    stats: dict[str, dict[str, float]],
    *,
    harms: dict[str, set[str]],
    name: str,
    selected: dict[str, list[str]],
    targets: dict[str, set[str]],
) -> None:
    for query_key, target in targets.items():
        update_stats(
            stats,
            name=name,
            pred=selected.get(query_key, []),
            target=target,
            harm=harms.get(query_key, set()),
        )


def score_rule(record: dict[str, Any], rule: str) -> float:
    features = record['features']
    if rule == 'event_abs':
        return float(features.get('event_abs_delta_sum', 0.0))
    if rule == 'event_contrast':
        return (
            float(features.get('event_contrast_abs_sum', 0.0))
            - float(features.get('event_harm_prior_sum', 0.0))
        )
    if rule == 'native_margin':
        return float(features.get('native_gap_95_96', 0.0))
    raise ValueError(f'unknown rule: {rule}')


def evaluate_rules(
    test_records: list[dict[str, Any]],
    *,
    harms: dict[str, set[str]],
    prefix: str,
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[str]],
) -> None:
    for rule in ('event_abs', 'event_contrast', 'native_margin'):
        scores = [score_rule(record, rule) for record in test_records]
        selected = select_top_by_query(test_records, scores, top_n=1)
        update_selection_stats(
            stats,
            harms=harms,
            name=f'{prefix}_{rule}_top1',
            selected=selected,
            targets=targets,
        )


def evaluate_model(
    train_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    *,
    harms: dict[str, set[str]],
    prefix: str,
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[str]],
) -> dict[str, Any]:
    labels = np.array([int(record['target']) for record in train_records])
    if len(set(labels.tolist())) < 2:
        scores = [0.0 for _record in test_records]
        info = {
            'reason': 'single_class_train',
            'target_share': float(labels.mean()) if len(labels) else 0.0,
        }
    else:
        names = feature_names(train_records)
        model = make_model()
        model.fit(feature_matrix(train_records, names), labels)
        scores = model.predict_proba(feature_matrix(test_records, names))[:, 1]
        info = {
            'feature_count': len(names),
            'reason': 'fit',
            'target_share': float(labels.mean()) if len(labels) else 0.0,
            'train_row_count': len(train_records),
        }
    for top_n in (1, 2):
        selected = select_top_by_query(test_records, scores, top_n=top_n)
        update_selection_stats(
            stats,
            harms=harms,
            name=f'{prefix}_logistic_top{top_n}',
            selected=selected,
            targets=targets,
        )
    return info


def interpret(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    base = summary.get('action_only_model_logistic_top1', {})
    base_gap = (
        float(base.get('precision', 0.0))
        - float(base.get('harm_precision', 0.0))
    )
    best_name = ''
    best_gap_gain = 0.0
    best_recall_gain = 0.0
    for name, row in summary.items():
        if not name.endswith('_model_logistic_top1'):
            continue
        if name == 'action_only_model_logistic_top1':
            continue
        gap = float(row.get('precision', 0.0)) - float(row.get(
            'harm_precision',
            0.0,
        ))
        gap_gain = gap - base_gap
        recall_gain = (
            float(row.get('target_recall', 0.0))
            - float(base.get('target_recall', 0.0))
        )
        if gap_gain > best_gap_gain:
            best_gap_gain = gap_gain
            best_recall_gain = recall_gain
            best_name = name
    if best_gap_gain > 0.05 and best_recall_gain >= -0.05:
        return (
            f'{best_name} improves event-level separation enough to justify '
            'an event-to-atom attachment audit.'
        )
    return (
        'No event feature group improves over the action-only prior enough.  '
        'Do not attach atoms or replay from this event shape.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (
            item[1]['precision'] - item[1]['harm_precision'],
            item[1]['target_recall'],
        ),
        reverse=True,
    )
    lines = [
        '# M1233 Event Source Observability',
        '',
        'M1233 asks whether high/mid/low action events are separable before',
        'attaching atoms or running native replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap:.4f} | {row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        native_features = build_native_feature_map(conn, dataset_rows)
    stats: dict[str, dict[str, float]] = {}
    folds = []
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
        train_events = event_records(
            train_examples,
            contrast=contrast,
            native_features=native_features,
        )
        test_events = event_records(
            test_examples,
            contrast=contrast,
            native_features=native_features,
        )
        targets, harms = target_harm_by_records(test_events)
        fold = {
            'heldout_dataset': heldout,
            'query_count': len(test_examples),
            'test_event_count': len(test_events),
            'train_event_count': len(train_events),
            'groups': {},
        }
        for group in GROUPS:
            train_group = keep_group(train_events, group)
            test_group = keep_group(test_events, group)
            evaluate_rules(
                test_group,
                harms=harms,
                prefix=f'{group}_rule',
                stats=stats,
                targets=targets,
            )
            model_info = evaluate_model(
                train_group,
                test_group,
                harms=harms,
                prefix=f'{group}_model',
                stats=stats,
                targets=targets,
            )
            fold['groups'][group] = model_info
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1233_event_source_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1233_event_source_observability.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1233_event_source_observability_v1',
        'summary': finalize_stats(stats),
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
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
