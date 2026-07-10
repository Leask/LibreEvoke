#!/usr/bin/env python3
"""M1210 ordered-risk scale policy audit.

M1208 found that top3 scale 0.075 is a useful safety-biased intermediate
action.  M1209 showed that a binary veto can make it safe, but gives back too
much rank gain.  M1210 tests a narrower ordered policy:

1. Use top3_s0.10 for low-risk queries.
2. Fall back to top3_s0.075 for medium-risk queries.
3. Fall back to top1_s0.10 for high-risk queries.

This is still a qrels-free leave-one-dataset-out audit at inference time.  The
qrels are used only to train/select the risk thresholds on training folds.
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

from audit_m1187_context_candidate_delta_replay import ContextVariant
from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1190_qrels_free_risk_feature_gate import build_features
from audit_m1190_qrels_free_risk_feature_gate import docs_and_rows_for_variant
from audit_m1191_damage_veto_gate import parse_csv
from audit_m1207_row_local_observability_veto import movement_features
from audit_m676_generated_posting_delta_feasibility import DeltaVariant
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1210_ordered_risk_scale_policy_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)
ACTION_NAMES = ('high', 'mid', 'low')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Ordered-risk scale policy over top3/top1 actions.',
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
    parser.add_argument('--harm-modes',
                        default='utility_or_cub,rank_metric,any_metric')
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


def variants() -> dict[str, ContextVariant]:
    return {
        'high': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=0.10,
                name='append8_s0.100_shared1',
                shared_boost=1.0,
            ),
            name='bm25_top_docs3_append8_s0.100',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        ),
        'mid': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=0.075,
                name='append8_s0.075_shared1',
                shared_boost=1.0,
            ),
            name='bm25_top_docs3_append8_s0.075',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        ),
        'low': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=0.10,
                name='append8_s0.100_shared1',
                shared_boost=1.0,
            ),
            name='bm25_top_docs1_append8_s0.100',
            proposal_doc_count=1,
            proposal_source='bm25_top',
        ),
    }


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def mean(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    return sum(clean) / len(clean) if clean else math.nan


def metric_utility(metrics: dict[str, float]) -> float:
    return (
        5.0 * float(metrics['recall_at_100'])
        + 3.0 * float(metrics['map_at_100'])
        + 2.0 * float(metrics['ndcg_at_10'])
        + 2.0 * float(metrics['mrr_at_20'])
        + float(metrics['candidate_upper_bound'])
    )


def score_delta(values: dict[str, float]) -> float:
    score = (
        5.0 * values['recall_at_100']
        + 3.0 * values['map_at_100']
        + 2.0 * values['ndcg_at_10']
        + 2.0 * values['mrr_at_20']
        + values['candidate_upper_bound']
    )
    if values['candidate_upper_bound'] < 0.0:
        score -= 25.0 * abs(values['candidate_upper_bound'])
    for key in ('map_at_100', 'ndcg_at_10', 'mrr_at_20'):
        if values[key] < 0.0:
            score -= 10.0 * abs(values[key])
    return score


def overlap_at(left: list[str], right: list[str], k: int) -> float:
    left_set = set(left[:k])
    right_set = set(right[:k])
    return len(left_set & right_set) / k if k else 0.0


def prefixed(prefix: str, features: dict[str, float]) -> dict[str, float]:
    renamed = {}
    for key, value in features.items():
        if key.startswith('aggr_'):
            renamed[f'{prefix}_{key[5:]}'] = value
        elif key.startswith('cons_'):
            renamed[f'{prefix}_low_{key[5:]}'] = value
        else:
            renamed[f'{prefix}_{key}'] = value
    return renamed


def feature_names(examples: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for example in examples
        for name in example['features']
    })


def feature_matrix(
    examples: list[dict[str, Any]],
    names: list[str],
) -> np.ndarray:
    return np.array([
        [finite(example['features'].get(name)) for name in names]
        for example in examples
    ], dtype=np.float64)


def make_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1210,
        ),
    )


def collect_dataset_examples(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    action_variants: dict[str, ContextVariant],
) -> dict[str, Any]:
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=list(action_variants.values()),
    )
    examples = []
    counters = Counter(prepared['counters'])
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    for query_id, context in prepared['contexts'].items():
        baseline_docs = context['baseline_docs']
        qrels = context['qrels']
        baseline_rows = query_native_hybrid_feature_rows(
            conn,
            args=context['eval_args'],
            doc_ord_map_table=doc_ord_map_table,
            query=context['query'],
        )
        action_docs: dict[str, list[str]] = {}
        action_rows: dict[str, list[dict[str, Any]]] = {}
        action_queries = {}
        action_metrics = {}
        for action, variant in action_variants.items():
            docs, rows, query = docs_and_rows_for_variant(
                conn,
                args=args,
                context=context,
                doc_atoms=doc_atoms,
                doc_ord_map_table=doc_ord_map_table,
                variant=variant,
            )
            if not docs:
                docs = baseline_docs
                rows = baseline_rows
                counters[f'{action}_missing_atoms'] += 1
            action_docs[action] = docs
            action_rows[action] = rows
            action_queries[action] = query
            action_metrics[action] = metrics_for_query(
                docs,
                qrels,
                candidate_k=args.candidate_k,
            )
        baseline_metrics = metrics_for_query(
            baseline_docs,
            qrels,
            candidate_k=args.candidate_k,
        )
        base_features = build_features(
            aggressive_docs=action_docs['high'],
            aggressive_rows=action_rows['high'],
            aggressive_query=action_queries['high'],
            baseline_docs=baseline_docs,
            baseline_rows=baseline_rows,
            conservative_docs=action_docs['low'],
            context=context,
            doc_atoms=doc_atoms,
            variants={
                'aggressive': action_variants['high'],
                'conservative': action_variants['low'],
            },
        )
        high_move = movement_features(
            aggressive_docs=action_docs['high'],
            aggressive_rows=action_rows['high'],
            baseline_docs=baseline_docs,
            baseline_rows=baseline_rows,
            conservative_docs=action_docs['low'],
            conservative_rows=action_rows['low'],
        )
        mid_move = movement_features(
            aggressive_docs=action_docs['mid'],
            aggressive_rows=action_rows['mid'],
            baseline_docs=baseline_docs,
            baseline_rows=baseline_rows,
            conservative_docs=action_docs['low'],
            conservative_rows=action_rows['low'],
        )
        features = dict(base_features)
        features.update(high_move)
        features.update(prefixed('mid', mid_move))
        for k in (10, 50, 95, 100):
            features[f'high_base_overlap_at_{k}'] = overlap_at(
                action_docs['high'],
                baseline_docs,
                k,
            )
            features[f'mid_base_overlap_at_{k}'] = overlap_at(
                action_docs['mid'],
                baseline_docs,
                k,
            )
            features[f'low_base_overlap_at_{k}'] = overlap_at(
                action_docs['low'],
                baseline_docs,
                k,
            )
            features[f'high_mid_overlap_at_{k}'] = overlap_at(
                action_docs['high'],
                action_docs['mid'],
                k,
            )
        utilities = {
            action: metric_utility(metrics)
            for action, metrics in action_metrics.items()
        }
        utilities['baseline'] = metric_utility(baseline_metrics)
        examples.append({
            'baseline_metrics': baseline_metrics,
            'dataset': dataset,
            'features': features,
            'metrics': action_metrics,
            'query_id': query_id,
            'top95_overlap': features['high_base_overlap_at_95'],
            'utilities': utilities,
        })
    return {
        'counters': dict(counters),
        'dataset': dataset,
        'examples': examples,
    }


def harm_label(
    example: dict[str, Any],
    *,
    action: str,
    alternatives: tuple[str, ...],
    mode: str,
) -> int:
    current = example['metrics'][action]
    if mode == 'utility':
        return int(
            example['utilities'][action]
            < max(example['utilities'][alt] for alt in alternatives)
        )
    if mode == 'utility_or_cub':
        return int(
            example['utilities'][action]
            < max(example['utilities'][alt] for alt in alternatives)
            or current['candidate_upper_bound']
            < max(
                example['metrics'][alt]['candidate_upper_bound']
                for alt in alternatives
            )
        )
    if mode == 'rank_metric':
        return int(any(
            current[key] < max(example['metrics'][alt][key] for alt in alternatives)
            for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10')
        ))
    if mode == 'any_metric':
        return int(any(
            current[key] < max(example['metrics'][alt][key] for alt in alternatives)
            for key in METRIC_KEYS
        ))
    raise ValueError(f'unknown harm mode: {mode}')


def choose_action(
    *,
    high_risk: float,
    mid_risk: float,
    high_threshold: float,
    mid_threshold: float,
) -> str:
    if high_risk < high_threshold:
        return 'high'
    if mid_risk < mid_threshold:
        return 'mid'
    return 'low'


def metric_row(
    *,
    action: str,
    example: dict[str, Any],
) -> dict[str, Any]:
    if action == 'baseline':
        metrics = example['baseline_metrics']
        gate_take = 0.0
        top95 = 1.0
    else:
        metrics = example['metrics'][action]
        gate_take = {'high': 1.0, 'mid': 0.75, 'low': 0.25}[action]
        top95 = float(example['features'][f'{action}_base_overlap_at_95'])
    return {
        'action': action,
        'gate_take': gate_take,
        'metrics': metrics,
        'query_id': f'{example["dataset"]}:{example["query_id"]}',
        'top95_overlap': top95,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: (
            sum(float(row['metrics'][key]) for row in rows) / len(rows)
            if rows else 0.0
        )
        for key in METRIC_KEYS
    }
    counts = Counter(row['action'] for row in rows)
    summary['action_rates'] = {
        action: counts[action] / len(rows) if rows else 0.0
        for action in ('baseline', *ACTION_NAMES)
    }
    summary['gate_take_rate'] = (
        sum(float(row['gate_take']) for row in rows) / len(rows)
        if rows else 0.0
    )
    summary['query_count'] = len(rows)
    summary['top95_overlap'] = (
        sum(float(row['top95_overlap']) for row in rows) / len(rows)
        if rows else 0.0
    )
    return summary


def summarize_action(examples: list[dict[str, Any]], action: str) -> dict[str, Any]:
    return summarize_rows([metric_row(action=action, example=e) for e in examples])


def best_action(example: dict[str, Any], actions: tuple[str, ...]) -> str:
    return max(actions, key=lambda action: example['utilities'][action])


def summarize_oracle(
    examples: list[dict[str, Any]],
    actions: tuple[str, ...],
) -> dict[str, Any]:
    return summarize_rows([
        metric_row(action=best_action(example, actions), example=example)
        for example in examples
    ])


def summarize_policy(
    examples: list[dict[str, Any]],
    high_prob: np.ndarray,
    mid_prob: np.ndarray,
    high_threshold: float,
    mid_threshold: float,
) -> dict[str, Any]:
    rows = []
    for index, example in enumerate(examples):
        action = choose_action(
            high_risk=float(high_prob[index]),
            mid_risk=float(mid_prob[index]),
            high_threshold=high_threshold,
            mid_threshold=mid_threshold,
        )
        rows.append(metric_row(action=action, example=example))
    return summarize_rows(rows)


def select_thresholds(
    examples: list[dict[str, Any]],
    high_prob: np.ndarray,
    mid_prob: np.ndarray,
) -> tuple[float, float, dict[str, Any]]:
    baseline = summarize_action(examples, 'baseline')
    best_score = -1.0e9
    best_high = 0.5
    best_mid = 0.5
    best_summary = {}
    for high_threshold in np.linspace(0.05, 0.95, 19):
        for mid_threshold in np.linspace(0.05, 0.95, 19):
            summary = summarize_policy(
                examples,
                high_prob,
                mid_prob,
                float(high_threshold),
                float(mid_threshold),
            )
            values = metric_delta(baseline, summary)
            score = score_delta(values)
            if score > best_score:
                best_score = score
                best_high = float(high_threshold)
                best_mid = float(mid_threshold)
                best_summary = {
                    'delta': values,
                    'score': score,
                    'summary': summary,
                }
    return best_high, best_mid, best_summary


def fit_probability(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    names: list[str],
    labels: list[int],
) -> tuple[np.ndarray, dict[str, Any]]:
    y_train = np.array(labels, dtype=np.int64)
    if len(set(y_train.tolist())) < 2:
        fallback = float(np.mean(y_train)) if len(y_train) else 0.0
        return np.full(len(test), fallback, dtype=np.float64), {
            'class_mean': fallback,
            'reason': 'single_class_train',
        }
    model = make_model()
    model.fit(feature_matrix(train, names), y_train)
    return model.predict_proba(feature_matrix(test, names))[:, 1], {
        'class_mean': float(np.mean(y_train)),
        'reason': 'fit',
    }


def train_probabilities(
    train: list[dict[str, Any]],
    names: list[str],
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    high_labels = [
        harm_label(e, action='high', alternatives=('mid', 'low'), mode=mode)
        for e in train
    ]
    mid_labels = [
        harm_label(e, action='mid', alternatives=('low',), mode=mode)
        for e in train
    ]
    train_x = feature_matrix(train, names)
    result = []
    for labels in (high_labels, mid_labels):
        y_train = np.array(labels, dtype=np.int64)
        if len(set(y_train.tolist())) < 2:
            result.append(np.full(len(train), float(np.mean(y_train))))
            continue
        model = make_model()
        model.fit(train_x, y_train)
        result.append(model.predict_proba(train_x)[:, 1])
    return result[0], result[1]


def cross_validated_ordered_policy(
    examples: list[dict[str, Any]],
    *,
    mode: str,
    names: list[str],
) -> dict[str, Any]:
    datasets = sorted({example['dataset'] for example in examples})
    all_rows = []
    folds = []
    for heldout in datasets:
        train = [e for e in examples if e['dataset'] != heldout]
        test = [e for e in examples if e['dataset'] == heldout]
        train_high_prob, train_mid_prob = train_probabilities(
            train,
            names,
            mode=mode,
        )
        high_threshold, mid_threshold, train_info = select_thresholds(
            train,
            train_high_prob,
            train_mid_prob,
        )
        high_labels = [
            harm_label(e, action='high', alternatives=('mid', 'low'), mode=mode)
            for e in train
        ]
        mid_labels = [
            harm_label(e, action='mid', alternatives=('low',), mode=mode)
            for e in train
        ]
        test_high_prob, high_info = fit_probability(
            train,
            test,
            names,
            high_labels,
        )
        test_mid_prob, mid_info = fit_probability(
            train,
            test,
            names,
            mid_labels,
        )
        fold_rows = []
        for index, example in enumerate(test):
            action = choose_action(
                high_risk=float(test_high_prob[index]),
                mid_risk=float(test_mid_prob[index]),
                high_threshold=high_threshold,
                mid_threshold=mid_threshold,
            )
            fold_rows.append(metric_row(action=action, example=example))
        all_rows.extend(fold_rows)
        folds.append({
            'action_counts': dict(Counter(row['action'] for row in fold_rows)),
            'heldout_dataset': heldout,
            'high_model': high_info,
            'high_threshold': high_threshold,
            'mid_model': mid_info,
            'mid_threshold': mid_threshold,
            'query_count': len(test),
            'train_selection': train_info,
        })
    return {
        'folds': folds,
        'summary': summarize_rows(all_rows),
    }


def source_row(
    *,
    baseline: dict[str, Any],
    name: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    values = metric_delta(baseline, summary)
    return {
        'delta_vs_baseline': values,
        'negative_metric_count': sum(1 for value in values.values() if value < 0.0),
        'score': score_delta(values),
        'summary': summary,
        'variant': name,
    }


def fmt_delta(values: dict[str, float]) -> str:
    return (
        f'{values["recall_at_100"]:+.6f} | '
        f'{values["map_at_100"]:+.6f} | '
        f'{values["ndcg_at_10"]:+.6f} | '
        f'{values["mrr_at_20"]:+.6f} | '
        f'{values["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1210 Ordered-Risk Scale Policy',
        '',
        'M1210 tests a three-level ordered action family: high=top3_s0.10,',
        'mid=top3_s0.075, low=top1_s0.10.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Take | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f'| `{row["variant"]}` | '
            f'{row["summary"].get("gate_take_rate", 0.0):.3f} | '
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
    sources = payload['surface']['sources']
    policies = [
        row for name, row in sources.items()
        if name.startswith('ordered_')
    ]
    if not policies:
        return 'No ordered policies were evaluated.'
    best_policy = max(policies, key=lambda row: row['score'])
    high = sources['high_top3_s0.10']
    if (
        best_policy['negative_metric_count'] == 0
        and best_policy['score'] > high['score']
    ):
        return (
            'Ordered risk improves the fixed high-gain frontier.  Promote to '
            'a broader replay candidate before any further tuning.'
        )
    if best_policy['negative_metric_count'] == 0:
        return (
            'Ordered risk can make the frontier safe, but it does not beat the '
            'high-gain fixed route.  This is not enough to continue local '
            'policy tuning unless broader replay needs a safety candidate.'
        )
    return (
        'Ordered risk did not produce a safe learned policy.  Stop this local '
        'policy family and switch to a new proposal generator.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    dataset_names = parse_csv(args.datasets)
    action_variants = variants()
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in dataset_names:
            dataset_rows.append(collect_dataset_examples(
                conn,
                args=args,
                dataset=dataset,
                action_variants=action_variants,
            ))
    examples = [
        example
        for dataset_row in dataset_rows
        for example in dataset_row['examples']
    ]
    names = feature_names(examples)
    baseline = summarize_action(examples, 'baseline')
    fixed = {
        'baseline': summarize_action(examples, 'baseline'),
        'high_top3_s0.10': summarize_action(examples, 'high'),
        'mid_top3_s0.075': summarize_action(examples, 'mid'),
        'low_top1_s0.10': summarize_action(examples, 'low'),
        'oracle_best3_actions': summarize_oracle(examples, ACTION_NAMES),
        'oracle_best4_with_baseline': summarize_oracle(
            examples,
            ('baseline', *ACTION_NAMES),
        ),
    }
    sources = {
        name: source_row(baseline=baseline, name=name, summary=summary)
        for name, summary in fixed.items()
    }
    for mode in parse_csv(args.harm_modes):
        cv = cross_validated_ordered_policy(
            examples,
            mode=mode,
            names=names,
        )
        name = f'ordered_{mode}_logistic'
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=cv['summary'],
        )
        sources[name]['folds'] = cv['folds']
    output_json = args.output_json or (
        args.output_root / 'm1210_ordered_risk_scale_policy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1210_ordered_risk_scale_policy.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': dataset_names,
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1210_ordered_risk_scale_policy_v1',
        'surface': {
            'baseline': baseline,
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
