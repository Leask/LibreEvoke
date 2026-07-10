#!/usr/bin/env python3
"""Audit qrels-free tail selection with the dense top99 frozen by design."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingRegressor

from audit_m1550_unified_score_representability import (
    QUALITY_KEYS,
    QueryCase,
    build_cases,
    evaluate_rankings,
    fetch_dataset_info,
    gain_retention,
    quality_delta,
)


SCHEMA = 'm1551_protected_tail_selector_v1'
POLICIES = (
    'dense',
    'm1549_teacher',
    'protected_raw_lexical',
    'protected_local_tail',
    'protected_context_tail',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='ii42_beir15')
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-summary', type=Path, default=Path(
        'runs/m1549f-native-official15-v1/summary.json'
    ))
    parser.add_argument('--dense-k', type=int, default=256)
    parser.add_argument('--lexical-reserve', type=int, default=16)
    parser.add_argument('--preserve-top-k', type=int, default=99)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=50)
    parser.add_argument('--max-train-rows', type=int, default=150_000)
    parser.add_argument('--model-iterations', type=int, default=80)
    parser.add_argument('--seed', type=int, default=1551)
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def tail_mask(case: QueryCase, preserve_top_k: int) -> np.ndarray:
    head = set(case.dense[:preserve_top_k])
    return np.asarray(
        [doc_id not in head for doc_id in case.candidates],
        dtype=np.bool_,
    )


def stack_tail_rows(
    cases: Sequence[QueryCase],
    *,
    context: bool,
    preserve_top_k: int,
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_rows = []
    targets = []
    weights = []
    for case in cases:
        mask = tail_mask(case, preserve_top_k)
        features = (
            case.context_features if context else case.local_features
        )
        feature_rows.append(features[mask])
        targets.append(case.target[mask])
        weights.append(case.sample_weight[mask])
    feature_matrix = np.concatenate(feature_rows)
    target = np.concatenate(targets)
    sample_weight = np.concatenate(weights)
    if max_rows > 0 and len(target) > max_rows:
        rng = np.random.default_rng(seed)
        positives = np.flatnonzero(target >= 1.99)
        negatives = np.flatnonzero(target < 1.99)
        remaining = max(0, max_rows - len(positives))
        sampled = rng.choice(
            negatives,
            size=min(remaining, len(negatives)),
            replace=False,
        )
        selected = np.concatenate([positives, sampled])
        rng.shuffle(selected)
        feature_matrix = feature_matrix[selected]
        target = target[selected]
        sample_weight = sample_weight[selected]
    return feature_matrix, target, sample_weight


def fit_tail_model(
    cases: Sequence[QueryCase],
    *,
    context: bool,
    args: argparse.Namespace,
    seed_offset: int,
) -> HistGradientBoostingRegressor:
    features, target, weight = stack_tail_rows(
        cases,
        context=context,
        preserve_top_k=args.preserve_top_k,
        max_rows=args.max_train_rows,
        seed=args.seed + seed_offset,
    )
    model = HistGradientBoostingRegressor(
        learning_rate=0.08,
        l2_regularization=0.2,
        max_iter=args.model_iterations,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        random_state=args.seed + seed_offset,
    )
    model.fit(features, target, sample_weight=weight)
    return model


def protected_order(
    case: QueryCase,
    tail_scores: np.ndarray,
    *,
    preserve_top_k: int,
) -> list[str]:
    head = list(case.dense[:preserve_top_k])
    head_set = set(head)
    tail_indices = [
        index
        for index, doc_id in enumerate(case.candidates)
        if doc_id not in head_set
    ]
    tail_indices.sort(key=lambda index: (
        -float(tail_scores[index]),
        -float(case.dense_scores[index]),
        case.candidates[index],
    ))
    return head + [case.candidates[index] for index in tail_indices]


def raw_lexical_rankings(
    cases: Sequence[QueryCase],
    *,
    preserve_top_k: int,
) -> list[list[str]]:
    rankings = []
    for case in cases:
        head = list(case.dense[:preserve_top_k])
        head_set = set(head)
        dense_rank = {
            doc_id: rank for rank, doc_id in enumerate(case.dense, start=1)
        }
        bm25_rank = {
            doc_id: rank for rank, doc_id in enumerate(case.bm25, start=1)
        }
        tail = [doc_id for doc_id in case.candidates if doc_id not in head_set]
        tail.sort(key=lambda doc_id: (
            bm25_rank.get(doc_id, 1_000_000_000),
            dense_rank.get(doc_id, 1_000_000_000),
            doc_id,
        ))
        rankings.append(head + tail)
    return rankings


def model_rankings(
    cases: Sequence[QueryCase],
    *,
    model: HistGradientBoostingRegressor,
    context: bool,
    preserve_top_k: int,
) -> list[list[str]]:
    rankings = []
    for case in cases:
        features = case.context_features if context else case.local_features
        rankings.append(protected_order(
            case,
            model.predict(features),
            preserve_top_k=preserve_top_k,
        ))
    return rankings


def evaluate_fold(
    *,
    train: Sequence[QueryCase],
    holdout: Sequence[QueryCase],
    holdout_name: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    local_model = fit_tail_model(
        train,
        context=False,
        args=args,
        seed_offset=1,
    )
    context_model = fit_tail_model(
        train,
        context=True,
        args=args,
        seed_offset=2,
    )
    rankings = {
        'dense': [case.dense for case in holdout],
        'm1549_teacher': [case.teacher for case in holdout],
        'protected_raw_lexical': raw_lexical_rankings(
            holdout,
            preserve_top_k=args.preserve_top_k,
        ),
        'protected_local_tail': model_rankings(
            holdout,
            model=local_model,
            context=False,
            preserve_top_k=args.preserve_top_k,
        ),
        'protected_context_tail': model_rankings(
            holdout,
            model=context_model,
            context=True,
            preserve_top_k=args.preserve_top_k,
        ),
    }
    metrics = {
        policy: evaluate_rankings(
            holdout,
            rows,
            candidate_union=policy != 'dense',
            preserve_top_k=args.preserve_top_k,
        )
        for policy, rows in rankings.items()
    }
    dense = metrics['dense']
    teacher = metrics['m1549_teacher']
    for policy in POLICIES[1:]:
        metrics[policy]['delta_vs_dense'] = quality_delta(
            metrics[policy], dense
        )
        if policy != 'm1549_teacher':
            metrics[policy]['recall_gain_retention'] = gain_retention(
                metrics[policy], dense, teacher
            )
    return {
        'holdout': holdout_name,
        'metrics': metrics,
        'query_count': len(holdout),
        'train_datasets': sorted({case.dataset for case in train}),
    }


def macro_policy(
    folds: Sequence[dict[str, Any]],
    policy: str,
) -> dict[str, Any]:
    rows = [fold['metrics'][policy] for fold in folds]
    scalar_keys = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float)) and key != 'query_count'
    ]
    result = {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in scalar_keys
        if all(row.get(key) is not None for row in rows)
    }
    result['query_count'] = sum(int(row['query_count']) for row in rows)
    return result


def teacher_gain_retention(
    macro: dict[str, dict[str, Any]],
    policy: str,
) -> float | None:
    dense = macro['dense']['recall_at_100']
    teacher = macro['m1549_teacher']['recall_at_100']
    denominator = teacher - dense
    if denominator <= 1.0e-12:
        return None
    return (macro[policy]['recall_at_100'] - dense) / denominator


def policy_gate(
    folds: Sequence[dict[str, Any]],
    macro: dict[str, dict[str, Any]],
    *,
    policy: str,
) -> dict[str, Any]:
    failures = []
    positive_teacher_rows = 0
    for fold in folds:
        dense = fold['metrics']['dense']
        teacher = fold['metrics']['m1549_teacher']
        row = fold['metrics'][policy]
        teacher_gain = teacher['recall_at_100'] - dense['recall_at_100']
        reasons = []
        if row['dense_head_retention_at_100'] < 1.0 - 1.0e-12:
            reasons.append('dense_head')
        if row['dense_overlap_at_10'] < 1.0 - 1.0e-12:
            reasons.append('dense_top10')
        if row['ndcg_at_10'] < dense['ndcg_at_10'] - 1.0e-12:
            reasons.append('ndcg_harm')
        if row['mrr_at_20'] < dense['mrr_at_20'] - 1.0e-12:
            reasons.append('mrr_harm')
        if teacher_gain >= 0.001:
            positive_teacher_rows += 1
            retention = row.get('recall_gain_retention')
            if retention is None or retention < 0.50:
                reasons.append('row_recall_gain_retention')
        if reasons:
            failures.append({'dataset': fold['holdout'], 'reasons': reasons})
    macro_retention = teacher_gain_retention(macro, policy)
    if macro_retention is None or macro_retention < 0.80:
        failures.append({
            'dataset': 'macro',
            'reasons': ['macro_recall_gain_retention'],
        })
    return {
        'failures': failures,
        'macro_recall_gain_retention': macro_retention,
        'passed': not failures and positive_teacher_rows > 0,
        'positive_teacher_rows': positive_teacher_rows,
    }


def raw_lexical_parity_gate(
    folds: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    mismatches = []
    for fold in folds:
        teacher = fold['metrics']['m1549_teacher']
        lexical = fold['metrics']['protected_raw_lexical']
        delta = {
            key: float(lexical[key]) - float(teacher[key])
            for key in QUALITY_KEYS
        }
        ranking_mismatch = (
            lexical['boundary_target_at_100'] < 1.0 - 1.0e-12
            or lexical['teacher_top100_overlap'] < 1.0 - 1.0e-12
        )
        if (
            any(abs(value) > 1.0e-12 for value in delta.values())
            or ranking_mismatch
        ):
            mismatches.append({
                'dataset': fold['holdout'],
                'delta': delta,
                'boundary_target_at_100': lexical[
                    'boundary_target_at_100'
                ],
                'teacher_top100_overlap': lexical[
                    'teacher_top100_overlap'
                ],
            })
    return {'mismatches': mismatches, 'passed': not mismatches}


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M1551 Protected Tail Selector Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Holdout | Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
        'Head@100 | Target@100 | Gain kept |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for fold in payload['folds']:
        for policy in POLICIES:
            row = fold['metrics'][policy]
            retention = row.get('recall_gain_retention')
            retention_text = '-' if retention is None else f'{retention:.3f}'
            lines.append(
                f"| {fold['holdout']} | {policy} | "
                f"{row['ndcg_at_10']:.6f} | {row['map_at_100']:.6f} | "
                f"{row['recall_at_100']:.6f} | {row['mrr_at_20']:.6f} | "
                f"{row['dense_head_retention_at_100']:.6f} | "
                f"{row['boundary_target_at_100']:.6f} | {retention_text} |"
            )
    lines.extend(['', '## Gates', ''])
    for policy, gate in payload['gates'].items():
        lines.append(
            f"- `{policy}`: passed=`{gate['passed']}`, "
            f"macro gain kept=`{gate.get('macro_recall_gain_retention')}`"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    datasets = parse_csv(args.datasets)
    if len(datasets) < 3:
        raise ValueError('at least three datasets are required for LODO')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    started = time.monotonic()
    cases_by_dataset: dict[str, list[QueryCase]] = {}
    with psycopg.connect(args.dsn) as conn:
        conn.prepare_threshold = None
        conn.execute('SELECT set_config(%s, %s, false)', ('statement_timeout', '0'))
        for dataset in datasets:
            fetch_dataset_info(conn, schema=args.schema, dataset=dataset)
            cases_by_dataset[dataset] = build_cases(
                conn,
                args=args,
                dataset=dataset,
            )

    folds = []
    for holdout in datasets:
        train = [
            case
            for dataset, cases in cases_by_dataset.items()
            if dataset != holdout
            for case in cases
        ]
        folds.append(evaluate_fold(
            train=train,
            holdout=cases_by_dataset[holdout],
            holdout_name=holdout,
            args=args,
        ))
    macro = {policy: macro_policy(folds, policy) for policy in POLICIES}
    gates = {
        policy: policy_gate(folds, macro, policy=policy)
        for policy in POLICIES[2:]
    }
    parity = raw_lexical_parity_gate(folds)
    if not parity['passed']:
        decision = 'stop_raw_lexical_teacher_mismatch'
        interpretation = (
            'Raw lexical scores do not reproduce the protected M1549 teacher. '
            'Resolve score/rank parity before training a residual head.'
        )
    elif gates['protected_local_tail']['passed']:
        decision = 'authorize_m1552_frozen_lexical_residual_distillation'
        interpretation = (
            'A pair-local lexical tail model retains the teacher gain while '
            'the hard controller preserves dense top99. Test text-to-posting '
            'residual generation with the semantic path frozen.'
        )
    elif gates['protected_context_tail']['passed']:
        decision = 'keep_context_selector_inside_unified_index'
        interpretation = (
            'Tail selection still needs retrieval context. Keep both lexical '
            'admission and protected selection inside the unified index rather '
            'than forcing a blind encoder score.'
        )
    else:
        decision = 'keep_deterministic_lexical_head_and_controller'
        interpretation = (
            'Only the deterministic lexical score reproduces M1549 safely. '
            'Do not spend GPU time distilling the selector.'
        )
    payload = {
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'gates': gates,
        'interpretation': interpretation,
        'macro': macro,
        'qrels_usage': 'evaluation_and_query_eligibility_only',
        'raw_lexical_parity_gate': parity,
        'reference_summary': str(args.reference_summary),
        'schema': SCHEMA,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'decision': decision,
        'elapsed_seconds': payload['elapsed_seconds'],
        'gates': gates,
        'raw_lexical_parity_gate': parity,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
