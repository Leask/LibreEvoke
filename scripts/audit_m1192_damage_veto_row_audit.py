#!/usr/bin/env python3
"""M1192 row-level audit for the M1191 damage-veto policy."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1190_qrels_free_risk_feature_gate import feature_matrix
from audit_m1190_qrels_free_risk_feature_gate import make_model
from audit_m1191_damage_veto_gate import base_surface
from audit_m1191_damage_veto_gate import harm_label
from audit_m1191_damage_veto_gate import load_examples
from audit_m1191_damage_veto_gate import row_score
from audit_m1191_damage_veto_gate import select_threshold
from audit_m1191_damage_veto_gate import source_rows
from audit_m1191_damage_veto_gate import summarize_source
from audit_m1191_damage_veto_gate import summarize_rows
from audit_m676_generated_posting_delta_feasibility import metric_delta


DEFAULT_INPUT_JSON = Path(
    'runs/m1190_qrels_free_risk_feature_gate_v1/'
    'm1190_qrels_free_risk_feature_gate.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1192_damage_veto_row_audit_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit row-level effects of M1191 damage-veto.',
    )
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--harm-mode', default='utility_or_cub')
    parser.add_argument('--model', default='logistic')
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def cv_predictions(
    examples: list[dict[str, Any]],
    *,
    feature_names: list[str],
    harm_mode: str,
    model_name: str,
) -> dict[str, Any]:
    datasets = sorted({example['dataset'] for example in examples})
    predictions = {}
    folds = []
    for heldout in datasets:
        train = [example for example in examples if example['dataset'] != heldout]
        test = [example for example in examples if example['dataset'] == heldout]
        y_train = np.array([
            harm_label(example, harm_mode)
            for example in train
        ])
        if len(set(y_train.tolist())) < 2:
            threshold = 1.0
            test_prob = np.zeros(len(test), dtype=np.float64)
            train_info = {'reason': 'single_class_train', 'score': 0.0}
        else:
            model = make_model(model_name)
            train_x = feature_matrix(train, feature_names)
            test_x = feature_matrix(test, feature_names)
            model.fit(train_x, y_train)
            train_prob = model.predict_proba(train_x)[:, 1]
            threshold, train_info = select_threshold(train, train_prob)
            test_prob = model.predict_proba(test_x)[:, 1]
        vetoes = 0
        confusion = Counter()
        for example, probability in zip(test, test_prob, strict=True):
            veto = float(probability) >= threshold
            actual_harm = bool(harm_label(example, harm_mode))
            if veto:
                vetoes += 1
            if veto and actual_harm:
                confusion['tp'] += 1
            elif veto and not actual_harm:
                confusion['fp'] += 1
            elif not veto and actual_harm:
                confusion['fn'] += 1
            else:
                confusion['tn'] += 1
            predictions[f'{example["dataset"]}:{example["query_id"]}'] = {
                'actual_harm': actual_harm,
                'harm_probability': float(probability),
                'threshold': threshold,
                'veto': veto,
            }
        folds.append({
            'confusion': dict(confusion),
            'heldout_dataset': heldout,
            'query_count': len(test),
            'selected_threshold': threshold,
            'take_rate': 1.0 - (vetoes / len(test) if test else 0.0),
            'train_harm_rate': float(np.mean(y_train)) if len(y_train) else 0.0,
            'train_selection': train_info,
        })
    return {
        'folds': folds,
        'predictions': predictions,
    }


def veto_rows(
    examples: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        prediction = predictions[key]
        veto = bool(prediction['veto'])
        metrics = (
            example['conservative_metrics'] if veto
            else example['aggressive_metrics']
        )
        rows.append({
            'event_count': 0,
            'gate_take': 0.0 if veto else 1.0,
            'metrics': metrics,
            'query_id': key,
            'target_hit_at_100': 0.0,
            'top95_overlap': (
                float(example['features']['conservative_overlap_at_95']) if veto
                else float(example['top95_overlap'])
            ),
        })
    return rows


def source_summary_for_dataset(
    examples: list[dict[str, Any]],
    *,
    predictions: dict[str, dict[str, Any]] | None,
    source: str,
) -> dict[str, Any]:
    if source == 'veto':
        if predictions is None:
            raise ValueError('veto source requires predictions')
        return summarize_rows(veto_rows(examples, predictions))
    return summarize_source(examples, source=source)


def dataset_audit_rows(
    examples: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    datasets = sorted({example['dataset'] for example in examples})
    rows = []
    for dataset in datasets:
        subset = [example for example in examples if example['dataset'] == dataset]
        baseline = source_summary_for_dataset(
            subset,
            predictions=None,
            source='baseline',
        )
        summaries = {
            'aggressive': source_summary_for_dataset(
                subset,
                predictions=None,
                source='aggressive',
            ),
            'conservative': source_summary_for_dataset(
                subset,
                predictions=None,
                source='conservative',
            ),
            'oracle_pair': source_summary_for_dataset(
                subset,
                predictions=None,
                source='oracle_pair',
            ),
            'veto': source_summary_for_dataset(
                subset,
                predictions=predictions,
                source='veto',
            ),
        }
        confusion = Counter()
        for example in subset:
            key = f'{example["dataset"]}:{example["query_id"]}'
            prediction = predictions[key]
            veto = bool(prediction['veto'])
            actual_harm = bool(prediction['actual_harm'])
            if veto and actual_harm:
                confusion['tp'] += 1
            elif veto and not actual_harm:
                confusion['fp'] += 1
            elif not veto and actual_harm:
                confusion['fn'] += 1
            else:
                confusion['tn'] += 1
        rows.append({
            'baseline': baseline,
            'confusion': dict(confusion),
            'dataset': dataset,
            'deltas': {
                source: metric_delta(baseline, summary)
                for source, summary in summaries.items()
            },
            'query_count': len(subset),
            'summaries': summaries,
        })
    return rows


def aggregate_summary(
    examples: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    baseline = summarize_source(examples, source='baseline')
    summaries = {
        'aggressive': summarize_source(examples, source='aggressive'),
        'conservative': summarize_source(examples, source='conservative'),
        'oracle_pair': summarize_source(examples, source='oracle_pair'),
        'veto': summarize_rows(veto_rows(examples, predictions)),
    }
    return {
        'baseline': baseline,
        'sources': {
            source: {
                'delta_vs_baseline': metric_delta(baseline, summary),
                'score': row_score(metric_delta(baseline, summary)),
                'summary': summary,
            }
            for source, summary in summaries.items()
        },
    }


def metric_delta_cells(delta: dict[str, float]) -> str:
    return (
        f'{delta["recall_at_100"]:+.6f} | '
        f'{delta["map_at_100"]:+.6f} | '
        f'{delta["ndcg_at_10"]:+.6f} | '
        f'{delta["mrr_at_20"]:+.6f} | '
        f'{delta["candidate_upper_bound"]:+.6f}'
    )


def source_metric_line(name: str, value: dict[str, Any]) -> str:
    summary = value['summary']
    delta = value['delta_vs_baseline']
    return (
        f'| `{name}` | {summary.get("gate_take_rate", 0.0):.6f} | '
        f'{metric_delta_cells(delta)} | {value["score"]:.6f} |'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    surface = payload['surface']
    rows = sorted(
        surface['sources'].items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    )
    lines = [
        '# M1192 Damage-Veto Row Audit',
        '',
        'M1192 audits where the M1191 damage-veto policy helps or fails.',
        'It reuses the M1190 cache and retrains the selected veto policy',
        'with leave-one-dataset-out validation.',
        '',
        f'- Input: `{payload["input_json"]}`',
        f'- Harm mode: `{payload["harm_mode"]}`',
        f'- Model: `{payload["model"]}`',
        f'- Query count: `{surface["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Source | Take | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, value in rows:
        lines.append(source_metric_line(name, value))
    lines.extend([
        '',
        '## Per-Dataset Veto Audit',
        '',
        '| Dataset | Source | Take | dRecall | dMAP | dNDCG | dMRR | dCUB | TP | FP | FN | TN |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['dataset_rows']:
        confusion = row['confusion']
        for source in ('aggressive', 'veto', 'conservative', 'oracle_pair'):
            summary = row['summaries'][source]
            delta = row['deltas'][source]
            lines.append(
                f'| `{row["dataset"]}` | `{source}` | '
                f'{summary.get("gate_take_rate", 0.0):.3f} | '
                f'{metric_delta_cells(delta)} | '
                f'{int(confusion.get("tp", 0))} | '
                f'{int(confusion.get("fp", 0))} | '
                f'{int(confusion.get("fn", 0))} | '
                f'{int(confusion.get("tn", 0))} |'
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
    surface = payload['surface']
    veto = surface['sources']['veto']['delta_vs_baseline']
    aggressive = surface['sources']['aggressive']['delta_vs_baseline']
    if (
        veto['candidate_upper_bound'] >= 0.0
        and veto['map_at_100'] > 0.0
        and veto['ndcg_at_10'] > 0.0
        and veto['mrr_at_20'] > 0.0
    ):
        if veto['map_at_100'] >= 0.7 * aggressive['map_at_100']:
            return (
                'The selected damage-veto policy is a valid control baseline: '
                'it keeps CUB non-negative and retains most aggressive ranking '
                'gain.  Next step: expand proposal family one source at a time '
                'and keep this veto contract.'
            )
        return (
            'The veto is safe but too conservative.  Improve proposal/risk '
            'features before scaling.'
        )
    return (
        'The veto does not meet the non-negative CUB and ranking-gain contract. '
        'Do not expand this policy.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    examples, feature_names = load_examples(args.input_json)
    cv = cv_predictions(
        examples,
        feature_names=feature_names,
        harm_mode=args.harm_mode,
        model_name=args.model,
    )
    surface = aggregate_summary(examples, cv['predictions'])
    dataset_rows = dataset_audit_rows(examples, cv['predictions'])
    output_json = args.output_json or (
        args.output_root / 'm1192_damage_veto_row_audit.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1192_damage_veto_row_audit.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'folds': cv['folds'],
        'harm_mode': args.harm_mode,
        'input_json': str(args.input_json),
        'model': args.model,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1192_damage_veto_row_audit_v1',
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'surface': payload['surface'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
