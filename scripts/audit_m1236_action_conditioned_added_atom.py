#!/usr/bin/env python3
"""M1236 action-conditioned added-atom separability audit.

M1235 showed the CUB-specific target is an added-atom problem and that global
atom safety is weak.  M1236 keeps the same teacher labels but stops collapsing
high/mid/low action rows into one atom candidate.  It scores action:atom rows
and then reports both exact action-row recovery and atom-projected recovery.

This is still an observability audit.  It does not replay generated postings.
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
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_model
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_rules
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import cub_harm_atoms
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from audit_m1228_native_rank_context_observability import build_native_feature_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1236_action_conditioned_added_atom_v1')
FEATURE_GROUPS = ('row_only', 'context_interact')
CONTEXT_KEYS = (
    'native_gap_95_96',
    'native_gap_100_101',
    'native_top10_fused_std',
    'native_top100_tail_mean_gap',
    'native_all_fused_mean',
    'native_tail100_256_p1_present_share',
    'native_tail100_256_bm25_present_share',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit action-conditioned added-atom separability.',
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


def prior_features(
    atom_id: int,
    contrast: dict[int, dict[str, float]],
) -> dict[str, float]:
    prior = contrast.get(atom_id, {})
    positive_abs = float(prior.get('positive_abs', 0.0))
    negative_abs = float(prior.get('negative_abs', 0.0))
    return {
        'contrast_abs': float(prior.get('contrast_abs', 0.0)),
        'contrast_ratio_log': math.log1p(
            positive_abs / (negative_abs + 1.0e-9),
        ),
        'negative_abs': negative_abs,
        'negative_count': float(prior.get('negative_count', 0.0)),
        'positive_abs': positive_abs,
        'positive_count': float(prior.get('positive_count', 0.0)),
    }


def action_row_features(
    *,
    action: str,
    atom_id: int,
    contrast: dict[int, dict[str, float]],
    native: dict[str, float],
    row: dict[str, Any],
) -> dict[str, float]:
    delta = finite(row.get('delta'))
    abs_delta = abs(delta) if math.isfinite(delta) else 0.0
    features = {
        'abs_delta': abs_delta,
        'bias': 1.0,
        'delta': delta if math.isfinite(delta) else 0.0,
        'kind_added': float(row.get('kind') == 'added'),
        'kind_changed': float(row.get('kind') == 'changed'),
        'kind_removed': float(row.get('kind') == 'removed'),
    }
    for name in ACTION_NAMES:
        features[f'action_{name}'] = float(action == name)
    features.update(prior_features(atom_id, contrast))
    for key in CONTEXT_KEYS:
        value = finite(native.get(key))
        if not math.isfinite(value):
            value = 0.0
        features[f'ctx_{key}'] = value
        features[f'ctx_x_abs_delta_{key}'] = value * abs_delta
        features[f'ctx_x_contrast_{key}'] = value * features['contrast_abs']
        features[f'ctx_action_{action}_{key}'] = value
    return features


def action_atom_rows(
    examples: list[dict[str, Any]],
    *,
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    native_features: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        query_key = f'{example["dataset"]}:{example["query_id"]}'
        native = native_features.get(query_key, {})
        target_pairs = {
            f'{row["action"]}:{int(row["atom_id"])}'
            for row in top_cub_target_rows(example, allowed, top_n=8)
        }
        harm_pairs = set()
        for action_rows in example['query_delta_rows'].values():
            for row in action_rows:
                if row.get('label') != 'negative_cub_harm':
                    continue
                atom_id = int(row['atom_id'])
                if atom_id in allowed:
                    harm_pairs.add(f'{row["action"]}:{atom_id}')
        for action in ACTION_NAMES:
            for row in example['query_delta_rows'].get(action, []):
                atom_id = int(row['atom_id'])
                if atom_id not in allowed:
                    continue
                if row.get('kind') != 'added':
                    continue
                pair = f'{action}:{atom_id}'
                rows.append({
                    'action': action,
                    'atom_id': atom_id,
                    'dataset': example['dataset'],
                    'features': action_row_features(
                        action=action,
                        atom_id=atom_id,
                        contrast=contrast,
                        native=native,
                        row=row,
                    ),
                    'harm': pair in harm_pairs,
                    'pair_id': pair,
                    'query_id': example['query_id'],
                    'target': pair in target_pairs,
                })
    return rows


def keep_group(rows: list[dict[str, Any]], group: str) -> list[dict[str, Any]]:
    if group == 'context_interact':
        return rows
    out = []
    for row in rows:
        features = {
            key: value
            for key, value in row['features'].items()
            if not key.startswith('ctx_')
        }
        out.append({**row, 'features': features})
    return out


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for row in rows
        for name in row['features']
    })


def feature_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([
        [finite(row['features'].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def make_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1236,
        ),
    )


def score_rule(row: dict[str, Any], rule: str) -> float:
    f = row['features']
    if rule == 'action_abs':
        return float(f.get('abs_delta', 0.0))
    if rule == 'action_prior':
        return (
            float(f.get('abs_delta', 0.0))
            + math.log1p(max(float(f.get('contrast_abs', 0.0)), 0.0))
            + 0.25 * float(f.get('action_high', 0.0))
            - 0.10 * float(f.get('action_low', 0.0))
        )
    if rule == 'context_abs':
        return (
            float(f.get('abs_delta', 0.0))
            * (1.0 + float(f.get('ctx_native_gap_95_96', 0.0)))
        )
    raise ValueError(f'unknown rule: {rule}')


def select_pairs_by_query(
    rows: list[dict[str, Any]],
    scores: list[float],
    *,
    top_n: int,
) -> dict[str, list[str]]:
    by_query: dict[str, list[tuple[float, str]]] = {}
    for row, score in zip(rows, scores, strict=True):
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        by_query.setdefault(query_key, []).append((float(score), row['pair_id']))
    return {
        query_key: [
            pair for _score, pair in sorted(
                values,
                key=lambda item: (-item[0], item[1]),
            )[:top_n]
        ]
        for query_key, values in by_query.items()
    }


def project_pairs(selected: dict[str, list[str]]) -> dict[str, list[int]]:
    out = {}
    for query_key, pairs in selected.items():
        atoms = []
        seen = set()
        for pair in pairs:
            _action, atom_text = pair.split(':', 1)
            atom_id = int(atom_text)
            if atom_id in seen:
                continue
            seen.add(atom_id)
            atoms.append(atom_id)
        out[query_key] = atoms
    return out


def pair_targets_harms(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    targets: dict[str, set[str]] = {}
    harms: dict[str, set[str]] = {}
    for row in rows:
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        targets.setdefault(query_key, set())
        harms.setdefault(query_key, set())
        if row['target']:
            targets[query_key].add(row['pair_id'])
        if row['harm']:
            harms[query_key].add(row['pair_id'])
    return targets, harms


def update_pair_and_atom_stats(
    stats: dict[str, dict[str, float]],
    *,
    atom_harms: dict[str, set[int]],
    atom_targets: dict[str, set[int]],
    name: str,
    pair_harms: dict[str, set[str]],
    pair_selected: dict[str, list[str]],
    pair_targets: dict[str, set[str]],
) -> None:
    for query_key, target in pair_targets.items():
        update_stats(
            stats,
            name=f'{name}_pair',
            pred=pair_selected.get(query_key, []),
            target=target,
            harm=pair_harms.get(query_key, set()),
        )
    atom_selected = project_pairs(pair_selected)
    for query_key, target in atom_targets.items():
        update_stats(
            stats,
            name=f'{name}_atom',
            pred=atom_selected.get(query_key, []),
            target=target,
            harm=atom_harms.get(query_key, set()),
        )


def evaluate_action_rules(
    rows: list[dict[str, Any]],
    *,
    atom_harms: dict[str, set[int]],
    atom_targets: dict[str, set[int]],
    pair_harms: dict[str, set[str]],
    pair_targets: dict[str, set[str]],
    prefix: str,
    stats: dict[str, dict[str, float]],
) -> None:
    for rule in ('action_abs', 'action_prior', 'context_abs'):
        scores = [score_rule(row, rule) for row in rows]
        for top_n in (8, 12):
            selected = select_pairs_by_query(rows, scores, top_n=top_n)
            update_pair_and_atom_stats(
                stats,
                atom_harms=atom_harms,
                atom_targets=atom_targets,
                name=f'{prefix}_{rule}_top{top_n}',
                pair_harms=pair_harms,
                pair_selected=selected,
                pair_targets=pair_targets,
            )


def evaluate_action_model(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    atom_harms: dict[str, set[int]],
    atom_targets: dict[str, set[int]],
    pair_harms: dict[str, set[str]],
    pair_targets: dict[str, set[str]],
    prefix: str,
    stats: dict[str, dict[str, float]],
) -> dict[str, Any]:
    labels = np.array([int(row['target']) for row in train_rows])
    if len(set(labels.tolist())) < 2:
        scores = [0.0 for _row in test_rows]
        info = {
            'reason': 'single_class_train',
            'target_share': float(labels.mean()) if len(labels) else 0.0,
        }
    else:
        names = feature_names(train_rows)
        model = make_model()
        model.fit(feature_matrix(train_rows, names), labels)
        scores = model.predict_proba(feature_matrix(test_rows, names))[:, 1]
        info = {
            'feature_count': len(names),
            'reason': 'fit',
            'target_share': float(labels.mean()) if len(labels) else 0.0,
            'train_row_count': len(train_rows),
        }
    for top_n in (8, 12):
        selected = select_pairs_by_query(test_rows, scores, top_n=top_n)
        update_pair_and_atom_stats(
            stats,
            atom_harms=atom_harms,
            atom_targets=atom_targets,
            name=f'{prefix}_logistic_top{top_n}',
            pair_harms=pair_harms,
            pair_selected=selected,
            pair_targets=pair_targets,
        )
    return info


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
        '# M1236 Action-Conditioned Added Atom',
        '',
        'M1236 scores action:atom rows before projecting back to atom IDs.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Source Atom Baseline',
        '',
        json.dumps(payload['source_baseline'], indent=2, sort_keys=True),
        '',
        '## Action-Conditioned Variants',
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


def interpret(payload: dict[str, Any]) -> str:
    source = payload.get('source_baseline', {})
    source_recall = float(source.get('target_recall', 0.0))
    source_gap = (
        float(source.get('precision', 0.0))
        - float(source.get('harm_precision', 0.0))
    )
    best_name = ''
    best_gap_gain = 0.0
    best_recall_gain = 0.0
    for name, row in payload['summary'].items():
        if not name.endswith('_atom'):
            continue
        gap = float(row['precision']) - float(row['harm_precision'])
        recall_gain = (
            float(row['target_recall'])
            - source_recall
        )
        gap_gain = gap - source_gap
        if gap_gain > best_gap_gain:
            best_gap_gain = gap_gain
            best_recall_gain = recall_gain
            best_name = name
    if best_gap_gain > 0.01 and best_recall_gain >= -0.01:
        return (
            f'{best_name} improves atom-projected separation enough to justify '
            'a bounded action-conditioned replay smoke.'
        )
    return (
        'Action conditioning does not improve projected atom separation enough. '
        'Do not replay or train this shape.'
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
        native_features = build_native_feature_map(conn, dataset_rows)
    stats: dict[str, dict[str, float]] = {}
    source_stats: dict[str, dict[str, float]] = {}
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
        label_allowed = allowed_atoms(contrast)
        train_action_rows = action_atom_rows(
            train_examples,
            allowed=label_allowed,
            contrast=contrast,
            native_features=native_features,
        )
        test_action_rows = action_atom_rows(
            test_examples,
            allowed=label_allowed,
            contrast=contrast,
            native_features=native_features,
        )
        atom_targets, atom_harms = target_harm_by_examples(
            test_examples,
            label_allowed,
        )
        pair_targets, pair_harms = pair_targets_harms(test_action_rows)
        test_atom_rows = candidate_rows(test_examples, label_allowed, contrast)
        evaluate_rules(
            test_atom_rows,
            prefix='source',
            stats=source_stats,
            targets=atom_targets,
            harms=atom_harms,
        )
        evaluate_model(
            candidate_rows(train_examples, label_allowed, contrast),
            test_atom_rows,
            prefix='source_model',
            stats=source_stats,
            targets=atom_targets,
            harms=atom_harms,
        )
        fold = {
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
            'test_action_row_count': len(test_action_rows),
            'train_action_row_count': len(train_action_rows),
            'groups': {},
        }
        for group in FEATURE_GROUPS:
            train_group = keep_group(train_action_rows, group)
            test_group = keep_group(test_action_rows, group)
            evaluate_action_rules(
                test_group,
                atom_harms=atom_harms,
                atom_targets=atom_targets,
                pair_harms=pair_harms,
                pair_targets=pair_targets,
                prefix=f'{group}_rule',
                stats=stats,
            )
            info = evaluate_action_model(
                train_group,
                test_group,
                atom_harms=atom_harms,
                atom_targets=atom_targets,
                pair_harms=pair_harms,
                pair_targets=pair_targets,
                prefix=f'{group}_model',
                stats=stats,
            )
            fold['groups'][group] = info
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1236_action_conditioned_added_atom.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1236_action_conditioned_added_atom.md'
    )
    source_summary = finalize_stats(source_stats)
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1236_action_conditioned_added_atom_v1',
        'source_baseline': source_summary.get('source_source_abs_top8', {}),
        'source_summary': source_summary,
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
        'source_baseline': payload['source_baseline'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
