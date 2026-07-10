#!/usr/bin/env python3
"""M1239 query gate for safe added atoms.

M1238 showed that CUB target atoms are mostly query-locally safe.  M1239 tests
whether the missing piece is a query-level route: only run the added-atom
source selector when the query likely has safe target atoms.

The gate is evaluated by applying it to the existing source_abs top8 atom
selector.  This is still an audit, not a native replay.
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import candidate_rows
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1220_retrieval_conditioned_atom_observability import select_top_by_query
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import cub_harm_atoms
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from audit_m1228_native_rank_context_observability import build_native_feature_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1239_query_gate_for_safe_added_atoms_v1')
FEATURE_GROUPS = ('native_only', 'native_source')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit query gate for safe added atoms.',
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


def source_query_features(
    example: dict[str, Any],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
) -> dict[str, float]:
    rows = candidate_rows([example], allowed, contrast)
    scores = [score_rule(row, 'source_abs') for row in rows]
    ranked = sorted(
        zip(scores, rows, strict=True),
        key=lambda item: (-item[0], int(item[1]['atom_id'])),
    )
    top8 = ranked[:8]
    top12 = ranked[:12]
    positives = [
        float(row['features'].get('positive_count', 0.0))
        for _score, row in top12
    ]
    negatives = [
        float(row['features'].get('negative_count', 0.0))
        for _score, row in top12
    ]
    return {
        'source_candidate_count': float(len(rows)),
        'source_max_abs': float(ranked[0][0]) if ranked else 0.0,
        'source_top8_abs_sum': sum(score for score, _row in top8),
        'source_top12_abs_sum': sum(score for score, _row in top12),
        'source_top12_neg_mean': (
            sum(negatives) / len(negatives) if negatives else 0.0
        ),
        'source_top12_pos_mean': (
            sum(positives) / len(positives) if positives else 0.0
        ),
    }


def query_label(
    example: dict[str, Any],
    allowed: set[int],
) -> tuple[int, int, set[int], set[int]]:
    targets = {
        int(row['atom_id'])
        for row in top_cub_target_rows(example, allowed, top_n=8)
    }
    harms = cub_harm_atoms(example, allowed)
    safe = targets - harms
    return int(bool(safe)), int(bool(harms)), targets, harms


def query_rows(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    native_features: dict[str, dict[str, float]],
    *,
    group: str,
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        query_key = f'{example["dataset"]}:{example["query_id"]}'
        safe_label, harm_label, targets, harms = query_label(example, allowed)
        features = {
            f'native_{key}': float(value)
            for key, value in native_features.get(query_key, {}).items()
        }
        if group == 'native_source':
            features.update({
                f'source_{key}': value
                for key, value in source_query_features(
                    example,
                    allowed,
                    contrast,
                ).items()
            })
        features['bias'] = 1.0
        rows.append({
            'dataset': example['dataset'],
            'features': features,
            'harm_label': harm_label,
            'harms': harms,
            'query_id': example['query_id'],
            'safe_label': safe_label,
            'targets': targets,
        })
    return rows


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
            random_state=1239,
        ),
    )


def score_query_gate(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> tuple[list[float], dict[str, Any]]:
    labels = np.array([int(row['safe_label']) for row in train_rows])
    if len(set(labels.tolist())) < 2:
        scores = [float(labels.mean()) if len(labels) else 0.0 for _ in test_rows]
        return scores, {'reason': 'single_class_train'}
    names = feature_names(train_rows)
    model = make_model()
    model.fit(feature_matrix(train_rows, names), labels)
    scores = model.predict_proba(feature_matrix(test_rows, names))[:, 1]
    test_labels = [int(row['safe_label']) for row in test_rows]
    try:
        auc = roc_auc_score(test_labels, scores)
    except ValueError:
        auc = math.nan
    return scores.tolist(), {
        'feature_count': len(names),
        'reason': 'fit',
        'test_auc': auc,
        'train_positive_rate': float(labels.mean()),
    }


def select_source_atoms(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
) -> dict[str, list[int]]:
    rows = candidate_rows(examples, allowed, contrast)
    scores = [score_rule(row, 'source_abs') for row in rows]
    return select_top_by_query(rows, scores, top_n=8)


def update_gate_stats(
    *,
    atom_selected: dict[str, list[int]],
    gate_keys: set[str],
    name: str,
    rows: list[dict[str, Any]],
    stats: dict[str, dict[str, float]],
) -> None:
    for row in rows:
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        pred = atom_selected.get(query_key, []) if query_key in gate_keys else []
        update_stats(
            stats,
            name=name,
            pred=pred,
            target=row['targets'],
            harm=row['harms'],
        )


def gate_keys_by_top_rate(
    rows: list[dict[str, Any]],
    scores: list[float],
    *,
    rate: float,
) -> set[str]:
    total = len(rows)
    keep = max(1, int(round(total * rate))) if total else 0
    ranked = sorted(
        zip(scores, rows, strict=True),
        key=lambda item: (
            -float(item[0]),
            f'{item[1]["dataset"]}:{item[1]["query_id"]}',
        ),
    )
    return {
        f'{row["dataset"]}:{row["query_id"]}'
        for _score, row in ranked[:keep]
    }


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
        '# M1239 Query Gate for Safe Added Atoms',
        '',
        'M1239 trains a query-level gate and applies it to source_abs top8',
        'added-atom selection.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Summary',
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
    source = payload['summary'].get('source_ungated_top8', {})
    source_gap = (
        float(source.get('precision', 0.0))
        - float(source.get('harm_precision', 0.0))
    )
    source_recall = float(source.get('target_recall', 0.0))
    best_name = ''
    best_gap_gain = 0.0
    best_recall_gain = 0.0
    for name, row in payload['summary'].items():
        if name == 'source_ungated_top8':
            continue
        gap = float(row['precision']) - float(row['harm_precision'])
        gap_gain = gap - source_gap
        recall_gain = float(row['target_recall']) - source_recall
        if gap_gain > best_gap_gain:
            best_gap_gain = gap_gain
            best_recall_gain = recall_gain
            best_name = name
    if best_gap_gain > 0.02 and best_recall_gain >= -0.05:
        return (
            f'{best_name} gives a useful query-gated source baseline.  This '
            'justifies native replay smoke.'
        )
    return (
        'The query gate does not improve source_abs enough.  Do not replay this '
        'gate without changing query-level supervision or proposal source.'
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
        atom_selected = select_source_atoms(test_examples, label_allowed, contrast)
        atom_targets, atom_harms = target_harm_by_examples(
            test_examples,
            label_allowed,
        )
        for query_key, target in atom_targets.items():
            update_stats(
                stats,
                name='source_ungated_top8',
                pred=atom_selected.get(query_key, []),
                target=target,
                harm=atom_harms.get(query_key, set()),
            )
        fold = {
            'groups': {},
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
        }
        for group in FEATURE_GROUPS:
            train_group = query_rows(
                train_examples,
                label_allowed,
                contrast,
                native_features,
                group=group,
            )
            test_group = query_rows(
                test_examples,
                label_allowed,
                contrast,
                native_features,
                group=group,
            )
            scores, info = score_query_gate(train_group, test_group)
            train_rate = float(info.get('train_positive_rate', 0.0))
            for rate_name, rate in (
                ('train_rate', train_rate),
                ('half_train_rate', train_rate * 0.5),
                ('double_train_rate', min(train_rate * 2.0, 1.0)),
            ):
                gate_keys = gate_keys_by_top_rate(test_group, scores, rate=rate)
                update_gate_stats(
                    atom_selected=atom_selected,
                    gate_keys=gate_keys,
                    name=f'{group}_{rate_name}',
                    rows=test_group,
                    stats=stats,
                )
            fold['groups'][group] = info
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1239_query_gate_for_safe_added_atoms.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1239_query_gate_for_safe_added_atoms.md'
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
        'schema': 'm1239_query_gate_for_safe_added_atoms_v1',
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
