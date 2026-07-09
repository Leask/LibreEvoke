#!/usr/bin/env python3
"""Run M733B source-risk calibrated delta canary.

M733B keeps the M733A substrate and atom source fixed, but tests whether a
small scale/risk policy can make the admitted query-local posting delta safe.
It is still a unified-posting probe, not a reranker:

* document posting geometry is frozen at P1.3/M549U native signed-dot;
* atom candidates reuse the M733A source-aware interface;
* the selector is the same small global gate;
* the only new behavior is conservative scale admission from inference-time
  risk features.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m733a_source_aware_fixed_delta_canary as m733a


DEFAULT_OUTPUT_ROOT = Path('runs/m733b_source_risk_delta_canary_v1')

SCALE_GRID = (0.005, 0.01, 0.02, 0.03, 0.05)
ALL_SCALE_SOURCES = {
    0.01: 'm733b_s001_all',
    0.02: 'm733b_s002_all',
}
GATE_SCALE_SOURCES = {
    0.005: 'm733b_s0005_gate',
    0.01: 'm733b_s001_gate',
    0.02: 'm733b_s002_gate',
    0.03: 'm733b_s003_gate',
    0.05: 'm733a_s005_gate',
}
SOURCE_ORDER = (
    'm674',
    'm733b_s001_all',
    'm733b_s002_all',
    'm733b_s0005_gate',
    'm733b_s001_gate',
    'm733b_s002_gate',
    'm733b_s003_gate',
    'm733a_s005_gate',
    'm733b_risk_gate',
)


def parse_args() -> argparse.Namespace:
    args = m733a.parse_args()
    if args.output_root == m733a.DEFAULT_OUTPUT_ROOT:
        args.output_root = DEFAULT_OUTPUT_ROOT
    return args


def scaled_args(args: argparse.Namespace, scale: float) -> argparse.Namespace:
    values = vars(args).copy()
    values['expansion_scale'] = float(scale)
    return argparse.Namespace(**values)


def bounded_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 1.0e-12:
        return 0.0
    return max(0.0, min(1.0, numerator / denominator))


def source_risk_score(features: dict[str, float]) -> float:
    same = float(features.get('selected_same_sign_sum', 0.0))
    opposite = float(features.get('selected_opposite_sign_sum', 0.0))
    sign_total = abs(same) + abs(opposite)
    opposite_share = bounded_ratio(abs(opposite), sign_total)
    boundary_share = max(
        0.0,
        min(1.0, float(features.get('boundary_atom_share', 0.0))),
    )
    negative_share = max(
        0.0,
        min(1.0, float(features.get('delta_negative_vote_mean', 0.0))),
    )
    query_share = max(
        0.0,
        min(1.0, float(features.get('delta_in_query_share', 0.0))),
    )
    boundary_impact = max(
        0.0,
        float(features.get('max_boundary_abs_impact', 0.0)),
    )
    delta_impact = max(
        1.0e-12,
        float(features.get('max_delta_abs_vote', 0.0)),
    )
    boundary_impact_share = bounded_ratio(boundary_impact, delta_impact)
    risk = (
        0.35 * opposite_share
        + 0.20 * boundary_share
        + 0.15 * boundary_impact_share
        + 0.15 * negative_share
        + 0.15 * (1.0 - query_share)
    )
    return max(0.0, min(1.0, risk))


def risk_calibrated_scale(
    *,
    features: dict[str, float],
    gate_score: float,
    threshold: float,
) -> tuple[float, float, str]:
    if gate_score < threshold:
        return 0.0, source_risk_score(features), 'selector_abstained'
    risk = source_risk_score(features)
    confidence_margin = gate_score - threshold
    if risk >= 0.55:
        return 0.0, risk, 'risk_abstained'
    if risk >= 0.40:
        return 0.005, risk, 'risk_high_s0005'
    if risk >= 0.28 or confidence_margin < 0.05:
        return 0.01, risk, 'risk_mid_s001'
    return 0.02, risk, 'risk_low_s002'


def generated_docs_for_scale(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_ord_map_table: str,
    eval_args: argparse.Namespace,
    query: Any,
    scale: float,
    selected: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    generated = m733a.generated_query_from_atoms(
        args=scaled_args(args, scale),
        query=query,
        selected=selected,
    )
    rows = m733a.query_native_hybrid_feature_rows(
        conn,
        args=eval_args,
        doc_ord_map_table=doc_ord_map_table,
        query=generated,
    )
    return [str(row['doc_id']) for row in m733a.baseline_order(rows)], rows


def evaluated_candidate(
    *,
    baseline_dense: dict[str, float],
    baseline_metrics: dict[str, float],
    candidate_k: int,
    dense_docs: list[str],
    docs: list[str],
    qrels: dict[str, float],
    selected: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, float], str]:
    metrics = m733a.metrics_for_query(docs, qrels, candidate_k=candidate_k)
    dense = m733a.dense_overlap_metrics(dense_docs, docs)
    failure_class = m733a.classify_delta(
        baseline_dense=baseline_dense,
        baseline_metrics=baseline_metrics,
        candidate_dense=dense,
        candidate_metrics=metrics,
        gate_applied=True,
        selected=selected,
    )
    return metrics, dense, failure_class


def add_source_row(
    rows: dict[str, Any],
    *,
    baseline_dense: dict[str, float],
    baseline_docs: list[str],
    candidate_k: int,
    dense: dict[str, float],
    dense_docs: list[str],
    docs: list[str],
    failure_class: str,
    gate_applied: bool,
    gate_score_value: float,
    holdout: bool,
    qrels: dict[str, float],
    query_id: str,
    scale: float,
    source: str,
) -> None:
    row = m733a.query_result_row(
        baseline_dense=baseline_dense,
        baseline_docs=baseline_docs,
        candidate_k=candidate_k,
        dense_docs=dense_docs,
        docs=docs,
        failure_class=failure_class,
        gate_applied=gate_applied,
        gate_score_value=gate_score_value,
        holdout=holdout,
        qrels=qrels,
        query_id=query_id,
    )
    row['dense_metrics'] = dense
    row['dense_delta'] = m733a.summary_delta(baseline_dense, dense)
    row['delta_scale'] = float(scale)
    rows['full'][source].append(row)
    if holdout:
        rows['holdout'][source].append(row)


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    gate_model: m733a.GateModel,
) -> dict[str, Any]:
    m733a.ensure_eval_compat_args(args)
    eval_args = m733a.build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = m733a.query_map_for_dataset(args, dataset)
    qrels = m733a.load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    query_ids = m733a.query_ids_for_dataset(
        limit_queries=args.limit_queries,
        qrels=qrels,
        queries=queries,
    )
    dense_rankings = m733a.load_dense_rankings(
        args.dense_root / dataset / 'dense_rankings.jsonl',
    )
    eval_args, doc_ord_map_table, contexts = m733a.load_query_contexts(
        conn,
        args=args,
        dataset=dataset,
        query_ids=query_ids,
        queries=queries,
    )
    rows: dict[str, Any] = {
        'full': defaultdict(list),
        'holdout': defaultdict(list),
    }
    risk_reasons: Counter[str] = Counter()
    risk_scales: Counter[str] = Counter()
    for query_id in query_ids:
        boundary, feature_rows, query, doc_atoms = contexts[query_id]
        holdout = (
            m733a.split_for_query(args, dataset=dataset, query_id=query_id)
            == 'holdout'
        )
        query_qrels = qrels[query_id]
        dense_docs = dense_rankings.get(query_id, [])
        baseline_docs = [
            str(row['doc_id']) for row in m733a.baseline_order(feature_rows)
        ]
        baseline_metrics = m733a.metrics_for_query(
            baseline_docs,
            query_qrels,
            candidate_k=args.candidate_k,
        )
        baseline_dense = m733a.dense_overlap_metrics(dense_docs, baseline_docs)
        m674_docs = [
            str(row['doc_id'])
            for row in m733a.m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        m674_dense = m733a.dense_overlap_metrics(dense_docs, m674_docs)
        selected, source_stats = m733a.select_source_aware_atoms(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            query=query,
        )
        features = m733a.gate_features(
            feature_rows=feature_rows,
            query=query,
            selected=selected,
            source_stats=source_stats,
        )
        gate_score = m733a.gate_score(gate_model, features)
        apply_gate = gate_score >= gate_model.threshold
        scale_docs: dict[float, list[str]] = {}
        scale_metrics: dict[float, dict[str, float]] = {}
        scale_dense: dict[float, dict[str, float]] = {}
        scale_failure: dict[float, str] = {}
        for scale in SCALE_GRID:
            docs, _rows = generated_docs_for_scale(
                conn,
                args=args,
                doc_ord_map_table=doc_ord_map_table,
                eval_args=eval_args,
                query=query,
                scale=scale,
                selected=selected,
            )
            metrics, dense, failure = evaluated_candidate(
                baseline_dense=baseline_dense,
                baseline_metrics=baseline_metrics,
                candidate_k=args.candidate_k,
                dense_docs=dense_docs,
                docs=docs,
                qrels=query_qrels,
                selected=selected,
            )
            scale_docs[scale] = docs
            scale_metrics[scale] = metrics
            scale_dense[scale] = dense
            scale_failure[scale] = failure

        add_source_row(
            rows,
            baseline_dense=baseline_dense,
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            dense=baseline_dense,
            dense_docs=dense_docs,
            docs=baseline_docs,
            failure_class='baseline',
            gate_applied=False,
            gate_score_value=0.0,
            holdout=holdout,
            qrels=query_qrels,
            query_id=query_id,
            scale=0.0,
            source='baseline',
        )
        add_source_row(
            rows,
            baseline_dense=baseline_dense,
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            dense=m674_dense,
            dense_docs=dense_docs,
            docs=m674_docs,
            failure_class='m674',
            gate_applied=True,
            gate_score_value=1.0,
            holdout=holdout,
            qrels=query_qrels,
            query_id=query_id,
            scale=0.0,
            source='m674',
        )
        for scale, source in ALL_SCALE_SOURCES.items():
            add_source_row(
                rows,
                baseline_dense=baseline_dense,
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                dense=scale_dense[scale],
                dense_docs=dense_docs,
                docs=scale_docs[scale],
                failure_class=scale_failure[scale],
                gate_applied=True,
                gate_score_value=gate_score,
                holdout=holdout,
                qrels=query_qrels,
                query_id=query_id,
                scale=scale,
                source=source,
            )
        for scale, source in GATE_SCALE_SOURCES.items():
            if apply_gate:
                docs = scale_docs[scale]
                dense = scale_dense[scale]
                failure = scale_failure[scale]
            else:
                docs = baseline_docs
                dense = baseline_dense
                failure = 'selector_abstained'
            add_source_row(
                rows,
                baseline_dense=baseline_dense,
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                dense=dense,
                dense_docs=dense_docs,
                docs=docs,
                failure_class=failure,
                gate_applied=apply_gate,
                gate_score_value=gate_score,
                holdout=holdout,
                qrels=query_qrels,
                query_id=query_id,
                scale=scale if apply_gate else 0.0,
                source=source,
            )
        risk_scale, risk, reason = risk_calibrated_scale(
            features=features,
            gate_score=gate_score,
            threshold=gate_model.threshold,
        )
        risk_reasons[reason] += 1
        risk_scales[f'{risk_scale:.4f}'] += 1
        if risk_scale > 0.0:
            docs = scale_docs[risk_scale]
            dense = scale_dense[risk_scale]
            failure = scale_failure[risk_scale]
            applied = True
        else:
            docs = baseline_docs
            dense = baseline_dense
            failure = reason
            applied = False
        add_source_row(
            rows,
            baseline_dense=baseline_dense,
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            dense=dense,
            dense_docs=dense_docs,
            docs=docs,
            failure_class=failure,
            gate_applied=applied,
            gate_score_value=gate_score,
            holdout=holdout,
            qrels=query_qrels,
            query_id=query_id,
            scale=risk_scale,
            source='m733b_risk_gate',
        )
        _ = risk
    return {
        'dataset': dataset,
        'full': m733a.summarize_source_rows(rows['full']),
        'holdout': m733a.summarize_source_rows(rows['holdout']),
        'risk_policy': {
            'reason_counts': dict(sorted(risk_reasons.items())),
            'scale_counts': dict(sorted(risk_scales.items())),
        },
    }


def gate_passed(surface: dict[str, Any], source: str) -> bool:
    return m733a.gate_passed(surface, source)


def interpretation(payload: dict[str, Any]) -> str:
    holdout = payload['surfaces']['holdout']
    full = payload['surfaces']['full']
    source = 'm733b_risk_gate'
    if gate_passed(holdout, source) and gate_passed(full, source):
        return (
            'M733B passes the canary gate. Expand the same source-risk '
            'calibrated policy to native shared15 before any deep compiler.'
        )
    row = holdout['sources'].get(source, {})
    delta = row.get('delta_vs_baseline', {})
    failures = row.get('summary', {}).get('failure_classes', {})
    return (
        'Do not expand M733B yet. Source-risk calibration did not clear the '
        f'holdout gate. Holdout deltas: '
        f"R@100={delta.get('recall_at_100', 0.0):+.6f}, "
        f"MAP={delta.get('map_at_100', 0.0):+.6f}, "
        f"O@100={delta.get('dense_overlap_at_100', 0.0):+.6f}, "
        f"O@256={delta.get('dense_overlap_at_256', 0.0):+.6f}. "
        f'Failure classes: {failures}.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M733B Source-Risk Calibrated Delta Canary',
        '',
        'M733B reuses the M733A source-aware atom interface, but adds',
        'conservative scale/risk calibration.  It still emits query-local',
        'unified-posting deltas and keeps P1.3/M549U document geometry frozen.',
        '',
        '## Gate Stats',
        '',
        f"- Train rows: `{payload['gate_train_stats']['row_count']}`",
        f"- Train positives: `{payload['gate_train_stats']['positive_rows']}`",
        f"- Train AUC: `{payload['gate_train_stats']['auc']:.6f}`",
        f"- Holdout rows: `{payload['gate_holdout_stats']['row_count']}`",
        f"- Holdout positives: `{payload['gate_holdout_stats']['positive_rows']}`",
        f"- Holdout AUC: `{payload['gate_holdout_stats']['auc']:.6f}`",
        f"- Holdout precision: `{payload['gate_holdout_stats']['precision']:.6f}`",
        f"- Holdout recall: `{payload['gate_holdout_stats']['recall']:.6f}`",
        '',
        '## Risk Policy',
        '',
        '```json',
        json.dumps(payload['risk_policy'], indent=2, sort_keys=True),
        '```',
        '',
    ]
    for surface_name in ('full', 'holdout'):
        surface = payload['surfaces'][surface_name]
        lines.extend([
            f'## {surface_name.title()} Canary Surface',
            '',
            '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | '
            'CUB | O@100 | O@256 | Apply |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: | ---: |',
            m733a.format_metric_row('baseline', surface['baseline']),
        ])
        for source in SOURCE_ORDER:
            row = surface['sources'].get(source)
            if row:
                lines.append(m733a.format_metric_row(source, row['summary']))
        lines.extend([
            '',
            f'## {surface_name.title()} Delta vs Baseline',
            '',
            '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 | '
            'dO@256 | Apply |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: |',
        ])
        for source in SOURCE_ORDER:
            row = surface['sources'].get(source)
            if row:
                lines.append(m733a.format_delta_row(source, row))
        lines.append('')
    lines.extend([
        '## Failure Classes',
        '',
        '```json',
        json.dumps(
            payload['surfaces']['holdout']['sources']['m733b_risk_gate'][
                'summary'
            ].get('failure_classes', {}),
            indent=2,
            sort_keys=True,
        ),
        '```',
        '',
        '## Decision',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = m733a.parse_csv(args.datasets)
    oracle_rows = [
        row for row in m733a.iter_jsonl(args.m683_oracle_rows)
        if str(row['dataset']) in set(datasets)
    ]
    with psycopg.connect(args.dsn) as conn:
        train_rows, holdout_rows, collect_stats = m733a.collect_gate_rows(
            conn,
            args=args,
            oracle_rows=oracle_rows,
        )
        gate_model, gate_train_stats = m733a.train_gate(
            train_rows,
            threshold=args.gate_threshold,
            threshold_mode=args.gate_threshold_mode,
        )
        gate_holdout_stats = m733a.gate_eval_stats(gate_model, holdout_rows)
        dataset_rows = [
            evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                gate_model=gate_model,
            )
            for dataset in datasets
        ]
    surfaces = {
        'full': m733a.aggregate_dataset_rows(dataset_rows, surface_name='full'),
        'holdout': m733a.aggregate_dataset_rows(
            dataset_rows,
            surface_name='holdout',
        ),
    }
    risk_reasons: Counter[str] = Counter()
    risk_scales: Counter[str] = Counter()
    for row in dataset_rows:
        risk_reasons.update(row['risk_policy']['reason_counts'])
        risk_scales.update(row['risk_policy']['scale_counts'])
    output_json = args.output_json or args.output_root / 'm733b_summary.json'
    output_md = args.output_md or args.output_root / 'm733b_report.md'
    payload = {
        'config': {
            'datasets': datasets,
            'gate_threshold': gate_model.threshold,
            'quota_mode': m733a.QUOTA_MODE,
            'scale_grid': list(SCALE_GRID),
            'selected_atom_count': args.selected_atom_count,
            'shared_boost': args.shared_boost,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'gate_collect_stats': collect_stats,
        'gate_holdout_stats': gate_holdout_stats,
        'gate_train_stats': gate_train_stats,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'risk_policy': {
            'reason_counts': dict(sorted(risk_reasons.items())),
            'scale_counts': dict(sorted(risk_scales.items())),
        },
        'schema': 'm733b_source_risk_delta_canary_v1',
        'surfaces': surfaces,
        'interpretation': '',
    }
    payload['interpretation'] = interpretation(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
