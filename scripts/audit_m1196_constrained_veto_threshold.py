#!/usr/bin/env python3
"""M1196 constrained-threshold damage-veto audit."""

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
from audit_m1191_damage_veto_gate import harm_label
from audit_m1191_damage_veto_gate import load_examples
from audit_m1191_damage_veto_gate import row_score
from audit_m1191_damage_veto_gate import source_rows
from audit_m1191_damage_veto_gate import summarize_source
from audit_m1191_damage_veto_gate import summarize_rows
from audit_m676_generated_posting_delta_feasibility import metric_delta


DEFAULT_INPUT_JSON = Path(
    'runs/m1190_qrels_free_risk_feature_gate_v1/'
    'm1190_qrels_free_risk_feature_gate.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1196_constrained_veto_threshold_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate constrained threshold veto policies.',
    )
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--harm-mode', default='utility_or_cub')
    parser.add_argument('--model', default='logistic')
    parser.add_argument('--min-harm-recall', type=float, default=0.50)
    parser.add_argument('--min-map-retention', type=float, default=0.70)
    parser.add_argument('--min-ndcg-retention', type=float, default=0.70)
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def confusion_for_threshold(
    examples: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    harm_mode: str,
    threshold: float,
) -> dict[str, Any]:
    counts = Counter()
    for example, probability in zip(examples, probabilities, strict=True):
        actual = bool(harm_label(example, harm_mode))
        veto = float(probability) >= threshold
        if veto and actual:
            counts['tp'] += 1
        elif veto and not actual:
            counts['fp'] += 1
        elif not veto and actual:
            counts['fn'] += 1
        else:
            counts['tn'] += 1
    harm_total = counts['tp'] + counts['fn']
    veto_total = counts['tp'] + counts['fp']
    return {
        'counts': dict(counts),
        'harm_recall': counts['tp'] / harm_total if harm_total else 0.0,
        'veto_precision': counts['tp'] / veto_total if veto_total else 0.0,
        'veto_rate': veto_total / len(examples) if examples else 0.0,
    }


def retention(
    *,
    aggressive_delta: dict[str, float],
    candidate_delta: dict[str, float],
    key: str,
) -> float:
    denominator = aggressive_delta[key]
    if denominator <= 0.0:
        return 1.0 if candidate_delta[key] >= denominator else 0.0
    return candidate_delta[key] / denominator


def select_constrained_threshold(
    examples: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    args: argparse.Namespace,
) -> tuple[float, dict[str, Any]]:
    baseline = summarize_source(examples, source='baseline')
    aggressive = summarize_source(examples, source='aggressive')
    aggressive_delta = metric_delta(baseline, aggressive)
    best_threshold = 0.5
    best_info: dict[str, Any] = {}
    best_score = -1.0e9
    fallback_threshold = 0.5
    fallback_info: dict[str, Any] = {}
    fallback_score = -1.0e9
    for threshold in np.linspace(0.05, 0.95, 19):
        rows = source_rows(
            examples,
            harm_probabilities=probabilities,
            source='veto_model',
            threshold=float(threshold),
        )
        summary = summarize_rows(rows)
        delta = metric_delta(baseline, summary)
        confusion = confusion_for_threshold(
            examples,
            probabilities,
            harm_mode=args.harm_mode,
            threshold=float(threshold),
        )
        map_retention = retention(
            aggressive_delta=aggressive_delta,
            candidate_delta=delta,
            key='map_at_100',
        )
        ndcg_retention = retention(
            aggressive_delta=aggressive_delta,
            candidate_delta=delta,
            key='ndcg_at_10',
        )
        score = row_score(delta)
        constrained = (
            confusion['harm_recall'] >= args.min_harm_recall
            and delta['candidate_upper_bound'] >= 0.0
            and map_retention >= args.min_map_retention
            and ndcg_retention >= args.min_ndcg_retention
        )
        info = {
            'confusion': confusion,
            'constrained': constrained,
            'delta': delta,
            'map_retention': map_retention,
            'ndcg_retention': ndcg_retention,
            'score': score,
            'summary': summary,
        }
        penalty = score
        if delta['candidate_upper_bound'] < 0.0:
            penalty -= 25.0 * abs(delta['candidate_upper_bound'])
        penalty += 0.02 * confusion['harm_recall']
        if constrained and score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_info = info
        if penalty > fallback_score:
            fallback_score = penalty
            fallback_threshold = float(threshold)
            fallback_info = info
    if best_info:
        return best_threshold, best_info
    fallback_info['fallback_reason'] = 'no_threshold_satisfied_constraints'
    return fallback_threshold, fallback_info


def cross_validated_policy(
    examples: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    feature_names: list[str],
) -> dict[str, Any]:
    all_rows = []
    folds = []
    for heldout in sorted({example['dataset'] for example in examples}):
        train = [example for example in examples if example['dataset'] != heldout]
        test = [example for example in examples if example['dataset'] == heldout]
        y_train = np.array([
            harm_label(example, args.harm_mode)
            for example in train
        ])
        if len(set(y_train.tolist())) < 2:
            threshold = 1.0
            test_prob = np.zeros(len(test), dtype=np.float64)
            train_info = {'fallback_reason': 'single_class_train'}
        else:
            model = make_model(args.model)
            train_x = feature_matrix(train, feature_names)
            test_x = feature_matrix(test, feature_names)
            model.fit(train_x, y_train)
            train_prob = model.predict_proba(train_x)[:, 1]
            threshold, train_info = select_constrained_threshold(
                train,
                train_prob,
                args=args,
            )
            test_prob = model.predict_proba(test_x)[:, 1]
        rows = source_rows(
            test,
            harm_probabilities=test_prob,
            source='veto_model',
            threshold=threshold,
        )
        all_rows.extend(rows)
        folds.append({
            'heldout_dataset': heldout,
            'query_count': len(test),
            'selected_threshold': threshold,
            'test_confusion': confusion_for_threshold(
                test,
                test_prob,
                harm_mode=args.harm_mode,
                threshold=threshold,
            ),
            'train_selection': train_info,
        })
    return {
        'folds': folds,
        'summary': summarize_rows(all_rows),
    }


def source_summary(examples: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = summarize_source(examples, source='baseline')
    sources = {}
    for source in ('aggressive', 'conservative', 'oracle_pair'):
        summary = summarize_source(examples, source=source)
        delta = metric_delta(baseline, summary)
        sources[source] = {
            'delta_vs_baseline': delta,
            'score': row_score(delta),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def report_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    baseline = payload['surface']['baseline']
    for name, value in payload['surface']['sources'].items():
        rows.append({
            'delta_vs_baseline': value['delta_vs_baseline'],
            'score': value['score'],
            'summary': value['summary'],
            'variant': name,
        })
    summary = payload['policy']['summary']
    delta = metric_delta(baseline, summary)
    rows.append({
        'delta_vs_baseline': delta,
        'score': row_score(delta),
        'summary': summary,
        'variant': 'constrained_veto',
    })
    rows.sort(key=lambda row: row['score'], reverse=True)
    return rows


def metric_cells(delta: dict[str, float]) -> str:
    return (
        f'{delta["recall_at_100"]:+.6f} | '
        f'{delta["map_at_100"]:+.6f} | '
        f'{delta["ndcg_at_10"]:+.6f} | '
        f'{delta["mrr_at_20"]:+.6f} | '
        f'{delta["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1196 Constrained Veto Threshold',
        '',
        'M1196 changes only threshold selection for the M1191 logistic veto.',
        'The threshold is selected on each train fold with explicit constraints',
        'for harm recall, CUB, and MAP/NDCG retention.',
        '',
        f'- Input: `{payload["input_json"]}`',
        f'- min_harm_recall: `{payload["constraints"]["min_harm_recall"]}`',
        f'- min_map_retention: `{payload["constraints"]["min_map_retention"]}`',
        f'- min_ndcg_retention: `{payload["constraints"]["min_ndcg_retention"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Take | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in report_rows(payload):
        summary = row['summary']
        delta = row['delta_vs_baseline']
        lines.append(
            f'| `{row["variant"]}` | '
            f'{summary.get("gate_take_rate", 0.0):.6f} | '
            f'{metric_cells(delta)} | {row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Folds',
        '',
        '| Heldout | Threshold | Harm recall | Veto precision | Veto rate | Constraint fallback |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ])
    for fold in payload['policy']['folds']:
        conf = fold['test_confusion']
        selection = fold['train_selection']
        lines.append(
            f'| `{fold["heldout_dataset"]}` | '
            f'{fold["selected_threshold"]:.3f} | '
            f'{conf["harm_recall"]:.3f} | '
            f'{conf["veto_precision"]:.3f} | '
            f'{conf["veto_rate"]:.3f} | '
            f'`{selection.get("fallback_reason", "")}` |'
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
    baseline = payload['surface']['baseline']
    policy_delta = metric_delta(baseline, payload['policy']['summary'])
    aggressive_delta = payload['surface']['sources']['aggressive'][
        'delta_vs_baseline'
    ]
    if (
        policy_delta['candidate_upper_bound'] >= 0.0
        and policy_delta['map_at_100'] >= 0.7 * aggressive_delta['map_at_100']
        and policy_delta['ndcg_at_10'] >= 0.7 * aggressive_delta['ndcg_at_10']
    ):
        return (
            'The constrained threshold is viable.  Use this threshold contract '
            'as the default for the next proposal-family test.'
        )
    return (
        'The constrained threshold is too costly or unsafe.  The blocker is '
        'not just threshold selection; improve observability or proposal shape.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    examples, feature_names = load_examples(args.input_json)
    surface = source_summary(examples)
    policy = cross_validated_policy(
        examples,
        args=args,
        feature_names=feature_names,
    )
    output_json = args.output_json or (
        args.output_root / 'm1196_constrained_veto_threshold.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1196_constrained_veto_threshold.md'
    )
    payload = {
        'constraints': {
            'min_harm_recall': args.min_harm_recall,
            'min_map_retention': args.min_map_retention,
            'min_ndcg_retention': args.min_ndcg_retention,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'harm_mode': args.harm_mode,
        'input_json': str(args.input_json),
        'model': args.model,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'policy': policy,
        'schema': 'm1196_constrained_veto_threshold_v1',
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
        'ranked': report_rows(payload),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
