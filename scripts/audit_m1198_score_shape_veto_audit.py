#!/usr/bin/env python3
"""M1198 score-shape veto audit from M1197 movement features.

M1197 found that hard-row harm is mostly rank/order damage rather than pure
candidate loss.  M1198 tests whether qrels-free movement and score-shape
features can learn a better hard-row veto without rerunning native DB queries.
This is a focused audit, not a promotable full shared15 policy.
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

from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows


DEFAULT_INPUT_JSON = Path(
    'runs/m1197_candidate_movement_audit_v1/'
    'm1197_candidate_movement_audit.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1198_score_shape_veto_audit_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit score-shape veto from M1197 qrels-free features.',
    )
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--label-mode', default='rank_metric_harm')
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def finite(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def flatten(prefix: str, value: Any, out: dict[str, float]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f'{prefix}_{key}', item, out)
        return
    out[prefix] = finite(value)


def qrels_free_features(row: dict[str, Any]) -> dict[str, float]:
    movement = row['variants']['aggressive']['movement']
    features: dict[str, float] = {
        'm1191_harm_margin': (
            float(row['harm_probability']) - float(row['threshold'])
        ),
        'm1191_harm_probability': float(row['harm_probability']),
        'm1191_threshold': float(row['threshold']),
        'm1191_veto': 1.0 if row['veto'] else 0.0,
    }
    allowed_scalars = (
        'entrant_count',
        'exit_count',
        'top100_overlap',
        'top95_overlap',
    )
    for key in allowed_scalars:
        features[key] = finite(movement.get(key))
    for source_key in (
        'entrant_baseline_source',
        'entrant_candidate_source',
        'exit_baseline_source',
        'exit_candidate_source',
    ):
        flatten(source_key, movement.get(source_key, {}), features)
    features['entrant_minus_exit_count'] = (
        features.get('entrant_count', math.nan)
        - features.get('exit_count', math.nan)
    )
    features['entrant_candidate_minus_baseline_fused_rank'] = (
        features.get('entrant_candidate_source_fused_rank_mean', math.nan)
        - features.get('entrant_baseline_source_fused_rank_mean', math.nan)
    )
    features['exit_candidate_minus_baseline_fused_rank'] = (
        features.get('exit_candidate_source_fused_rank_mean', math.nan)
        - features.get('exit_baseline_source_fused_rank_mean', math.nan)
    )
    return features


def label_for(row: dict[str, Any], mode: str) -> int:
    delta = row['variants']['aggressive']['delta_vs_baseline']
    if mode == 'rank_metric_harm':
        return int(any(
            float(delta[key]) < 0.0
            for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10')
        ))
    if mode == 'cub_or_rank_harm':
        return int(
            float(delta['candidate_upper_bound']) < 0.0
            or label_for(row, 'rank_metric_harm')
        )
    if mode == 'm1191_actual_harm':
        return int(bool(row['actual_harm']))
    raise ValueError(f'unknown label mode: {mode}')


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name for row in rows
        for name in qrels_free_features(row)
    })


def feature_matrix(
    rows: list[dict[str, Any]],
    names: list[str],
) -> np.ndarray:
    return np.array([
        [qrels_free_features(row).get(name, math.nan) for name in names]
        for row in rows
    ], dtype=np.float64)


def make_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1198,
        ),
    )


def query_rows_for_source(
    rows: list[dict[str, Any]],
    *,
    probabilities: dict[str, float] | None = None,
    source: str,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        key = f'{row["dataset"]}:{row["query_id"]}'
        if source == 'baseline':
            metrics = row['variants']['baseline']['metrics']
            gate_take = 0.0
        elif source == 'aggressive':
            metrics = row['variants']['aggressive']['metrics']
            gate_take = 1.0
        elif source == 'conservative':
            metrics = row['variants']['conservative']['metrics']
            gate_take = 0.0
        elif source == 'm1191_veto':
            metrics = row['variants']['veto']['metrics']
            gate_take = 0.0 if row['veto'] else 1.0
        elif source == 'score_shape_veto':
            if probabilities is None:
                raise ValueError('score_shape_veto requires probabilities')
            veto = float(probabilities[key]) >= threshold
            metrics = (
                row['variants']['conservative']['metrics'] if veto
                else row['variants']['aggressive']['metrics']
            )
            gate_take = 0.0 if veto else 1.0
        elif source == 'union_veto':
            if probabilities is None:
                raise ValueError('union_veto requires probabilities')
            veto = row['veto'] or float(probabilities[key]) >= threshold
            metrics = (
                row['variants']['conservative']['metrics'] if veto
                else row['variants']['aggressive']['metrics']
            )
            gate_take = 0.0 if veto else 1.0
        else:
            raise ValueError(f'unknown source: {source}')
        out.append({
            'event_count': 0,
            'gate_take': gate_take,
            'metrics': metrics,
            'query_id': key,
            'target_hit_at_100': 0.0,
        })
    return out


def summarize_source(
    rows: list[dict[str, Any]],
    *,
    probabilities: dict[str, float] | None = None,
    source: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    query_rows = query_rows_for_source(
        rows,
        probabilities=probabilities,
        source=source,
        threshold=threshold,
    )
    summary = summarize_query_rows(query_rows)
    summary['gate_take_rate'] = mean([
        float(row['gate_take']) for row in query_rows
    ])
    return summary


def score_delta(delta: dict[str, float]) -> float:
    score = (
        5.0 * delta['recall_at_100']
        + 4.0 * delta['map_at_100']
        + 3.0 * delta['ndcg_at_10']
        + 3.0 * delta['mrr_at_20']
        + 2.0 * delta['candidate_upper_bound']
    )
    if delta['candidate_upper_bound'] < 0.0:
        score -= 40.0 * abs(delta['candidate_upper_bound'])
    for key in ('map_at_100', 'ndcg_at_10', 'mrr_at_20'):
        if delta[key] < 0.0:
            score -= 12.0 * abs(delta[key])
    return score


def select_threshold(
    rows: list[dict[str, Any]],
    probabilities: dict[str, float],
    *,
    source: str,
) -> tuple[float, dict[str, Any]]:
    baseline = summarize_source(rows, source='baseline')
    best = {
        'delta_vs_baseline': None,
        'score': -1.0e18,
        'summary': None,
        'threshold': 0.5,
    }
    for threshold in np.linspace(0.05, 0.95, 19):
        summary = summarize_source(
            rows,
            probabilities=probabilities,
            source=source,
            threshold=float(threshold),
        )
        delta = metric_delta(baseline, summary)
        score = score_delta(delta)
        if score > best['score']:
            best = {
                'delta_vs_baseline': delta,
                'score': score,
                'summary': summary,
                'threshold': float(threshold),
            }
    return float(best['threshold']), best


def cross_validated_probabilities(
    rows: list[dict[str, Any]],
    *,
    label_mode: str,
    names: list[str],
) -> dict[str, Any]:
    datasets = sorted({row['dataset'] for row in rows})
    probabilities: dict[str, float] = {}
    folds = []
    for heldout in datasets:
        train = [row for row in rows if row['dataset'] != heldout]
        test = [row for row in rows if row['dataset'] == heldout]
        y_train = np.array([
            label_for(row, label_mode) for row in train
        ], dtype=np.int64)
        if len(set(y_train.tolist())) < 2:
            test_prob = np.zeros(len(test), dtype=np.float64)
            threshold = 1.0
            train_selection = {'reason': 'single_class_train'}
        else:
            model = make_model()
            model.fit(feature_matrix(train, names), y_train)
            train_prob_raw = model.predict_proba(
                feature_matrix(train, names),
            )[:, 1]
            train_prob = {
                f'{row["dataset"]}:{row["query_id"]}': float(prob)
                for row, prob in zip(train, train_prob_raw, strict=True)
            }
            threshold, train_selection = select_threshold(
                train,
                train_prob,
                source='score_shape_veto',
            )
            test_prob = model.predict_proba(feature_matrix(test, names))[:, 1]
        for row, prob in zip(test, test_prob, strict=True):
            probabilities[f'{row["dataset"]}:{row["query_id"]}'] = float(prob)
        folds.append({
            'heldout_dataset': heldout,
            'label_rate_train': float(np.mean(y_train)) if len(y_train) else 0.0,
            'query_count': len(test),
            'selected_threshold': threshold,
            'train_selection': train_selection,
        })
    return {
        'folds': folds,
        'probabilities': probabilities,
    }


def aggregate(
    rows: list[dict[str, Any]],
    *,
    probabilities: dict[str, float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    baseline = summarize_source(rows, source='baseline')
    sources = {}
    for source in (
        'aggressive',
        'conservative',
        'm1191_veto',
        'score_shape_veto',
        'union_veto',
    ):
        kwargs = {}
        if source in ('score_shape_veto', 'union_veto'):
            kwargs = {'probabilities': probabilities, 'threshold': threshold}
        summary = summarize_source(rows, source=source, **kwargs)
        delta = metric_delta(baseline, summary)
        sources[source] = {
            'delta_vs_baseline': delta,
            'score': score_delta(delta),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def per_dataset(
    rows: list[dict[str, Any]],
    *,
    probabilities: dict[str, float],
) -> list[dict[str, Any]]:
    out = []
    for dataset in sorted({row['dataset'] for row in rows}):
        subset = [row for row in rows if row['dataset'] == dataset]
        out.append({
            'dataset': dataset,
            'query_count': len(subset),
            'surface': aggregate(subset, probabilities=probabilities),
        })
    return out


def flatten_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        row for dataset_row in payload['dataset_rows']
        for row in dataset_row['rows']
    ]


def fmt_delta(delta: dict[str, float]) -> str:
    return (
        f'{delta["recall_at_100"]:+.6f} | '
        f'{delta["map_at_100"]:+.6f} | '
        f'{delta["ndcg_at_10"]:+.6f} | '
        f'{delta["mrr_at_20"]:+.6f} | '
        f'{delta["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1198 Score-Shape Veto Audit',
        '',
        'M1198 tests whether M1197 qrels-free movement features can detect',
        'rank/order harm on hard rows.  It is a focused audit and not a',
        'promotable full shared15 policy.',
        '',
        f'- Input: `{payload["input_json"]}`',
        f'- Label mode: `{payload["label_mode"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Focus Macro',
        '',
        '| Source | Take | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in payload['surface']['sources'].items():
        summary = row['summary']
        lines.append(
            f'| `{source}` | {summary.get("gate_take_rate", 0.0):.3f} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | {row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Source | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        for source, row in dataset_row['surface']['sources'].items():
            lines.append(
                f'| `{dataset_row["dataset"]}` | `{source}` | '
                f'{fmt_delta(row["delta_vs_baseline"])} |'
            )
    lines.extend([
        '',
        '## Fold Thresholds',
        '',
        '| Heldout | Queries | Label rate train | Threshold | Train score |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for fold in payload['folds']:
        selection = fold['train_selection']
        lines.append(
            f'| `{fold["heldout_dataset"]}` | {fold["query_count"]} | '
            f'{fold["label_rate_train"]:.3f} | '
            f'{fold["selected_threshold"]:.3f} | '
            f'{selection.get("score", 0.0):.6f} |'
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
    sources = payload['surface']['sources']
    m1191 = sources['m1191_veto']['delta_vs_baseline']
    score_shape = sources['score_shape_veto']['delta_vs_baseline']
    union = sources['union_veto']['delta_vs_baseline']
    if (
        score_shape['map_at_100'] > m1191['map_at_100']
        and score_shape['ndcg_at_10'] > m1191['ndcg_at_10']
        and score_shape['candidate_upper_bound'] >= m1191['candidate_upper_bound']
    ):
        return (
            'Score-shape features improve the hard-row veto frontier.  The '
            'next step should extract these features on full shared15 and '
            'rerun the full damage-veto gate.'
        )
    if (
        union['map_at_100'] > m1191['map_at_100']
        and union['candidate_upper_bound'] >= m1191['candidate_upper_bound']
    ):
        return (
            'Score-shape features are useful only as an auxiliary veto.  Test '
            'a union veto on full shared15 before changing proposal mechanics.'
        )
    return (
        'Score-shape features do not beat the M1191 hard-row frontier.  Treat '
        'the current BM25-top proposal plus veto family as locally capped; the '
        'next useful work is proposal redesign, not another classifier pass.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    input_payload = json.loads(args.input_json.read_text(encoding='utf-8'))
    rows = flatten_rows(input_payload)
    names = feature_names(rows)
    cv = cross_validated_probabilities(
        rows,
        label_mode=args.label_mode,
        names=names,
    )
    surface = aggregate(rows, probabilities=cv['probabilities'])
    output_json = args.output_json or (
        args.output_root / 'm1198_score_shape_veto_audit.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1198_score_shape_veto_audit.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'dataset_rows': per_dataset(rows, probabilities=cv['probabilities']),
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'folds': cv['folds'],
        'input_json': str(args.input_json),
        'label_mode': args.label_mode,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1198_score_shape_veto_audit_v1',
        'surface': surface,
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
        'surface_sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
