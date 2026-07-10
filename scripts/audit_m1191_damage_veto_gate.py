#!/usr/bin/env python3
"""M1191 damage-veto gate from M1190 cached examples.

M1190 showed that accept classifiers over-admit aggressive deltas.  M1191
flips the problem: default to aggressive, and train a high-precision veto for
queries where aggressive is likely to damage conservative/baseline behavior.
It reuses the M1190 per-query cache and does not rerun native DB queries.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1190_qrels_free_risk_feature_gate import feature_matrix
from audit_m1190_qrels_free_risk_feature_gate import make_model
from audit_m1190_qrels_free_risk_feature_gate import metric_utility
from audit_m1190_qrels_free_risk_feature_gate import source_rows_for_report
from audit_m1190_qrels_free_risk_feature_gate import summarize_rows
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows


DEFAULT_INPUT_JSON = Path(
    'runs/m1190_qrels_free_risk_feature_gate_v1/'
    'm1190_qrels_free_risk_feature_gate.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1191_damage_veto_gate_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train damage-veto gates from M1190 cached examples.',
    )
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--harm-modes',
                        default='utility,utility_or_cub,rank_metric,any_metric')
    parser.add_argument('--models', default='logistic')
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def load_examples(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    examples = [
        example
        for dataset_row in payload['dataset_rows']
        for example in dataset_row['examples']
    ]
    return examples, list(payload['feature_names'])


def metric_row(
    *,
    gate_take: float,
    metrics: dict[str, float],
    query_id: str,
    top95_overlap: float,
) -> dict[str, Any]:
    return {
        'event_count': 0,
        'gate_take': gate_take,
        'metrics': metrics,
        'query_id': query_id,
        'target_hit_at_100': 0.0,
        'top95_overlap': top95_overlap,
    }


def source_rows(
    examples: list[dict[str, Any]],
    *,
    harm_probabilities: np.ndarray | None = None,
    source: str,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    rows = []
    for index, example in enumerate(examples):
        if source == 'baseline':
            metrics = example['baseline_metrics']
            gate_take = 0.0
            top95 = 1.0
        elif source == 'aggressive':
            metrics = example['aggressive_metrics']
            gate_take = 1.0
            top95 = float(example['top95_overlap'])
        elif source == 'conservative':
            metrics = example['conservative_metrics']
            gate_take = 1.0
            top95 = float(example['features']['conservative_overlap_at_95'])
        elif source == 'oracle_pair':
            take = (
                example['utility_aggressive']
                >= example['utility_conservative']
            )
            metrics = (
                example['aggressive_metrics'] if take
                else example['conservative_metrics']
            )
            gate_take = 1.0 if take else 0.0
            top95 = (
                float(example['top95_overlap']) if take
                else float(example['features']['conservative_overlap_at_95'])
            )
        elif source == 'veto_model':
            if harm_probabilities is None:
                raise ValueError('veto_model requires harm_probabilities')
            veto = float(harm_probabilities[index]) >= threshold
            metrics = (
                example['conservative_metrics'] if veto
                else example['aggressive_metrics']
            )
            gate_take = 0.0 if veto else 1.0
            top95 = (
                float(example['features']['conservative_overlap_at_95']) if veto
                else float(example['top95_overlap'])
            )
        else:
            raise ValueError(f'unknown source: {source}')
        rows.append(metric_row(
            gate_take=gate_take,
            metrics=metrics,
            query_id=f'{example["dataset"]}:{example["query_id"]}',
            top95_overlap=top95,
        ))
    return rows


def summarize_source(
    examples: list[dict[str, Any]],
    *,
    harm_probabilities: np.ndarray | None = None,
    source: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    rows = source_rows(
        examples,
        harm_probabilities=harm_probabilities,
        source=source,
        threshold=threshold,
    )
    summary = summarize_query_rows(rows)
    summary['gate_take_rate'] = mean([
        float(row.get('gate_take', 0.0))
        for row in rows
    ])
    return summary


def harm_label(example: dict[str, Any], mode: str) -> int:
    aggressive = example['aggressive_metrics']
    conservative = example['conservative_metrics']
    if mode == 'utility':
        return int(example['utility_aggressive'] < example['utility_conservative'])
    if mode == 'utility_or_cub':
        return int(
            example['utility_aggressive'] < example['utility_conservative']
            or aggressive['candidate_upper_bound']
            < conservative['candidate_upper_bound']
        )
    if mode == 'any_metric':
        return int(any(
            aggressive[key] < conservative[key]
            for key in METRIC_KEYS
        ))
    if mode == 'rank_metric':
        return int(any(
            aggressive[key] < conservative[key]
            for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10')
        ))
    raise ValueError(f'unknown harm mode: {mode}')


def select_threshold(
    examples: list[dict[str, Any]],
    harm_probabilities: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    baseline = summarize_source(examples, source='baseline')
    best_threshold = 0.5
    best_score = -1.0e9
    best_info = {}
    for threshold in np.linspace(0.05, 0.95, 19):
        summary = summarize_source(
            examples,
            harm_probabilities=harm_probabilities,
            source='veto_model',
            threshold=float(threshold),
        )
        delta = metric_delta(baseline, summary)
        score = (
            5.0 * delta['recall_at_100']
            + 3.0 * delta['map_at_100']
            + 2.0 * delta['ndcg_at_10']
            + 2.0 * delta['mrr_at_20']
            + delta['candidate_upper_bound']
        )
        if delta['candidate_upper_bound'] < 0.0:
            score -= 25.0 * abs(delta['candidate_upper_bound'])
        if delta['map_at_100'] < 0.0:
            score -= 10.0 * abs(delta['map_at_100'])
        if delta['ndcg_at_10'] < 0.0:
            score -= 10.0 * abs(delta['ndcg_at_10'])
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_info = {
                'delta': delta,
                'score': score,
                'summary': summary,
            }
    return best_threshold, best_info


def cross_validated_veto(
    examples: list[dict[str, Any]],
    *,
    feature_names: list[str],
    harm_mode: str,
    model_name: str,
) -> dict[str, Any]:
    datasets = sorted({example['dataset'] for example in examples})
    all_rows = []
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
        rows = source_rows(
            test,
            harm_probabilities=test_prob,
            source='veto_model',
            threshold=threshold,
        )
        all_rows.extend(rows)
        folds.append({
            'harm_mode': harm_mode,
            'heldout_dataset': heldout,
            'model': model_name,
            'query_count': len(test),
            'selected_threshold': threshold,
            'take_rate': mean([float(row['gate_take']) for row in rows]),
            'train_harm_rate': float(np.mean(y_train)) if len(y_train) else 0.0,
            'train_selection': train_info,
        })
    return {
        'folds': folds,
        'harm_mode': harm_mode,
        'model': model_name,
        'summary': summarize_rows(all_rows),
    }


def base_surface(examples: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = summarize_source(examples, source='baseline')
    sources = {}
    for source in ('aggressive', 'conservative', 'oracle_pair'):
        summary = summarize_source(examples, source=source)
        sources[source] = {
            'delta_vs_baseline': metric_delta(baseline, summary),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def row_score(delta: dict[str, float]) -> float:
    return (
        5.0 * delta['recall_at_100']
        + 3.0 * delta['map_at_100']
        + 2.0 * delta['ndcg_at_10']
        + 2.0 * delta['mrr_at_20']
        + delta['candidate_upper_bound']
    )


def report_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    baseline = payload['surface']['baseline']
    rows = []
    for name, value in payload['surface']['sources'].items():
        rows.append({
            'delta_vs_baseline': value['delta_vs_baseline'],
            'score': row_score(value['delta_vs_baseline']),
            'summary': value['summary'],
            'variant': name,
        })
    for name, value in payload['veto_models'].items():
        summary = value['summary']
        delta = metric_delta(baseline, summary)
        rows.append({
            'delta_vs_baseline': delta,
            'score': row_score(delta),
            'summary': summary,
            'variant': name,
        })
    rows.sort(key=lambda row: row['score'], reverse=True)
    return rows


def metric_line(name: str, summary: dict[str, Any]) -> str:
    return (
        f'| `{name}` | {int(summary["query_count"])} | '
        f'{summary["recall_at_100"]:.6f} | '
        f'{summary["map_at_100"]:.6f} | '
        f'{summary["ndcg_at_10"]:.6f} | '
        f'{summary["mrr_at_20"]:.6f} | '
        f'{summary["candidate_upper_bound"]:.6f} | '
        f'{summary.get("gate_take_rate", 0.0):.6f} |'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = report_rows(payload)
    lines = [
        '# M1191 Damage Veto Gate',
        '',
        'M1191 reuses the M1190 per-query cache.  It defaults to aggressive',
        'query-side posting deltas and learns a qrels-free veto to fall back to',
        'conservative only on predicted harmful queries.',
        '',
        f'- Input: `{payload["input_json"]}`',
        f'- Queries: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        '',
        '## Surface Summary',
        '',
        '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Take |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        metric_line('baseline', payload['surface']['baseline']),
    ]
    for row in rows:
        lines.append(metric_line(row['variant'], row['summary']))
    lines.extend([
        '',
        '## Deltas',
        '',
        '| Variant | dRecall | dMAP | dNDCG | dMRR | dCUB | Take | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in rows:
        delta = row['delta_vs_baseline']
        summary = row['summary']
        lines.append(
            f'| `{row["variant"]}` | '
            f'{delta["recall_at_100"]:.6f} | '
            f'{delta["map_at_100"]:.6f} | '
            f'{delta["ndcg_at_10"]:.6f} | '
            f'{delta["mrr_at_20"]:.6f} | '
            f'{delta["candidate_upper_bound"]:.6f} | '
            f'{summary.get("gate_take_rate", 0.0):.6f} | '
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
    rows = report_rows(payload)
    if not rows:
        return 'No veto models were evaluated.'
    best = rows[0]
    delta = best['delta_vs_baseline']
    if (
        best['variant'].startswith('veto_')
        and delta['candidate_upper_bound'] >= 0.0
        and delta['map_at_100'] > 0.0
        and delta['ndcg_at_10'] > 0.0
        and delta['mrr_at_20'] > 0.0
    ):
        return (
            'A damage-veto policy improves on fixed aggressive under the '
            'non-negative CUB constraint.  Expand with more proposal families.'
        )
    return (
        'Damage-veto does not yet beat the fixed aggressive/conservative '
        'frontier.  The oracle gap remains, so the next blocker is either '
        'feature observability or proposal design, not native replay plumbing.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    examples, feature_names = load_examples(args.input_json)
    surface = base_surface(examples)
    veto_models = {}
    for harm_mode in parse_csv(args.harm_modes):
        for model_name in parse_csv(args.models):
            key = f'veto_{harm_mode}_{model_name}'
            veto_models[key] = cross_validated_veto(
                examples,
                feature_names=feature_names,
                harm_mode=harm_mode,
                model_name=model_name,
            )
    output_json = args.output_json or (
        args.output_root / 'm1191_damage_veto_gate.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1191_damage_veto_gate.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(feature_names),
        'input_json': str(args.input_json),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1191_damage_veto_gate_v1',
        'surface': surface,
        'veto_models': veto_models,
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
        'ranked': report_rows(payload)[:8],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
