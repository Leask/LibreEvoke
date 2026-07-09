#!/usr/bin/env python3
"""Audit accepted-delta failure modes for M733B/M733C.

M733D is not a new compiler.  It replays the current canary policies and writes
per-query evidence explaining why admitted query-local posting deltas still
fail the dense-equivalence gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m733a_source_aware_fixed_delta_canary as m733a
import train_m733b_source_risk_calibrated_delta_canary as m733b
import train_m733c_atom_head_risk_selection_canary as m733c


DEFAULT_OUTPUT_ROOT = Path('runs/m733d_accepted_delta_failure_audit_v1')
AUDIT_FEATURES = (
    'atom_count',
    'boundary_count',
    'bm25_visible_mean',
    'head_risk_max',
    'head_risk_mean',
    'in_query_share',
    'negative_share_mean',
    'opposite_share_mean',
    'p1_visible_mean',
    'same_minus_opposite',
    'unsupported_new_count',
)
POLICIES = ('m733b_source_atoms', 'm733c_head_risk_atoms')


Selector = Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]]


def parse_args() -> Any:
    args = m733a.parse_args()
    args.output_root = DEFAULT_OUTPUT_ROOT
    # Reuse M733A arguments by reparsing sys.argv with its parser would be
    # invasive.  This audit is intentionally run with default canary settings.
    return args


def selector_for_policy(policy: str) -> tuple[Selector, int]:
    if policy == 'm733b_source_atoms':
        return m733a.select_source_aware_atoms, 8
    if policy == 'm733c_head_risk_atoms':
        return m733c.select_head_risk_atoms, 4
    raise ValueError(f'unknown policy: {policy}')


def args_for_policy(args: argparse.Namespace, selected_count: int) -> argparse.Namespace:
    values = vars(args).copy()
    values['selected_atom_count'] = selected_count
    return argparse.Namespace(**values)


def safe_auc(labels: list[int], scores: list[float]) -> float:
    if not labels or len(set(labels)) < 2:
        return 0.5
    return m733a.safe_binary_auc(
        np.asarray(labels, dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
    )


def atom_summary(selected: list[dict[str, Any]]) -> dict[str, Any]:
    if not selected:
        return {
            'atom_count': 0,
            'atom_ids': [],
            'boundary_count': 0,
            'bm25_visible_mean': 0.0,
            'head_risk_max': 0.0,
            'head_risk_mean': 0.0,
            'in_query_share': 0.0,
            'negative_share_mean': 0.0,
            'opposite_share_mean': 0.0,
            'p1_visible_mean': 0.0,
            'same_minus_opposite': 0.0,
            'unsupported_new_count': 0,
        }
    risks = []
    opposite_shares = []
    negative_shares = []
    p1_visible = []
    bm25_visible = []
    in_query = []
    boundary_count = 0
    unsupported = 0
    same_total = 0.0
    opposite_total = 0.0
    atom_ids = []
    for row in selected:
        risk, parts = m733c.atom_head_risk(row)
        features = row['features']
        atom_ids.append(int(row['atom_id']))
        risks.append(risk)
        opposite_shares.append(parts['opposite_share'])
        negative_shares.append(parts['negative_share'])
        p1_visible.append(parts['p1_visible'])
        bm25_visible.append(parts['bm25_visible'])
        in_query.append(parts['in_query'])
        boundary_count += int(bool(parts['boundary_atom']))
        unsupported += int(
            parts['in_query'] <= 0.0
            and parts['p1_visible'] < 0.5
            and parts['bm25_visible'] < 0.5
        )
        same_total += abs(float(features.get('same_sign_vote_sum', 0.0)))
        opposite_total += abs(float(features.get('opposite_sign_vote_sum', 0.0)))
    return {
        'atom_count': len(selected),
        'atom_ids': atom_ids,
        'boundary_count': boundary_count,
        'bm25_visible_mean': m733a.mean(bm25_visible),
        'head_risk_max': max(risks),
        'head_risk_mean': m733a.mean(risks),
        'in_query_share': m733a.mean(in_query),
        'negative_share_mean': m733a.mean(negative_shares),
        'opposite_share_mean': m733a.mean(opposite_shares),
        'p1_visible_mean': m733a.mean(p1_visible),
        'same_minus_opposite': same_total - opposite_total,
        'unsupported_new_count': unsupported,
    }


def train_policy_gate(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    oracle_rows: list[dict[str, Any]],
    selector: Selector,
) -> tuple[m733a.GateModel, dict[str, Any], dict[str, Any], dict[str, Any]]:
    original_selector = m733a.select_source_aware_atoms
    m733a.select_source_aware_atoms = selector
    try:
        train_rows, holdout_rows, collect_stats = m733a.collect_gate_rows(
            conn,
            args=args,
            oracle_rows=oracle_rows,
        )
    finally:
        m733a.select_source_aware_atoms = original_selector
    model, train_stats = m733a.train_gate(
        train_rows,
        threshold=args.gate_threshold,
        threshold_mode=args.gate_threshold_mode,
    )
    holdout_stats = m733a.gate_eval_stats(model, holdout_rows)
    return model, train_stats, holdout_stats, collect_stats


def evaluate_policy_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    gate_model: m733a.GateModel,
    policy: str,
    selector: Selector,
) -> list[dict[str, Any]]:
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
    rows = []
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
        selected, source_stats = selector(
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
        risk_scale, risk_score, risk_reason = m733b.risk_calibrated_scale(
            features=features,
            gate_score=gate_score,
            threshold=gate_model.threshold,
        )
        if risk_scale > 0.0:
            docs, _native_rows = m733b.generated_docs_for_scale(
                conn,
                args=args,
                doc_ord_map_table=doc_ord_map_table,
                eval_args=eval_args,
                query=query,
                scale=risk_scale,
                selected=selected,
            )
            metrics = m733a.metrics_for_query(
                docs,
                query_qrels,
                candidate_k=args.candidate_k,
            )
            dense = m733a.dense_overlap_metrics(dense_docs, docs)
            failure = m733a.classify_delta(
                baseline_dense=baseline_dense,
                baseline_metrics=baseline_metrics,
                candidate_dense=dense,
                candidate_metrics=metrics,
                gate_applied=True,
                selected=selected,
            )
        else:
            metrics = baseline_metrics
            dense = baseline_dense
            failure = risk_reason
        metric_delta = m733a.summary_delta(baseline_metrics, metrics)
        dense_delta = m733a.summary_delta(baseline_dense, dense)
        atom_stats = atom_summary(selected)
        rows.append({
            'atom_summary': atom_stats,
            'dataset': dataset,
            'dense_delta': dense_delta,
            'failure_class': failure,
            'gate_score': gate_score,
            'gate_threshold': gate_model.threshold,
            'holdout': holdout,
            'metric_delta': metric_delta,
            'policy': policy,
            'query_id': query_id,
            'risk_reason': risk_reason,
            'risk_scale': risk_scale,
            'risk_score': risk_score,
            'selected_atom_ids': atom_stats['atom_ids'],
        })
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'failure_classes': dict(sorted(Counter(
            row['failure_class'] for row in rows
        ).items())),
        'holdout_rows': sum(1 for row in rows if row['holdout']),
        'query_rows': len(rows),
        'risk_reasons': dict(sorted(Counter(
            row['risk_reason'] for row in rows
        ).items())),
    }
    for prefix, key in (
        ('d_recall_at_100', ('metric_delta', 'recall_at_100')),
        ('d_map_at_100', ('metric_delta', 'map_at_100')),
        ('d_ndcg_at_10', ('metric_delta', 'ndcg_at_10')),
        ('d_mrr_at_20', ('metric_delta', 'mrr_at_20')),
        ('d_cub', ('metric_delta', 'candidate_upper_bound')),
        ('d_o100', ('dense_delta', 'dense_overlap_at_100')),
        ('d_o256', ('dense_delta', 'dense_overlap_at_256')),
    ):
        root, field = key
        summary[prefix] = m733a.mean([
            float(row[root].get(field, 0.0))
            for row in rows
        ])
    applied_rows = [row for row in rows if float(row['risk_scale']) > 0.0]
    summary['applied_rows'] = len(applied_rows)
    summary['applied_rate'] = len(applied_rows) / len(rows) if rows else 0.0
    return summary


def feature_separability(rows: list[dict[str, Any]]) -> dict[str, Any]:
    applied = [row for row in rows if float(row['risk_scale']) > 0.0]
    labels_o100 = [
        int(float(row['dense_delta'].get('dense_overlap_at_100', 0.0)) < 0.0)
        for row in applied
    ]
    labels_safe = [
        int(row['failure_class'] == 'accepted')
        for row in applied
    ]
    aucs = {}
    for feature in AUDIT_FEATURES:
        scores = [float(row['atom_summary'].get(feature, 0.0)) for row in applied]
        aucs[f'{feature}.o100_regression_auc'] = safe_auc(labels_o100, scores)
        aucs[f'{feature}.accepted_auc'] = safe_auc(labels_safe, scores)
    aucs['risk_score.o100_regression_auc'] = safe_auc(
        labels_o100,
        [float(row['risk_score']) for row in applied],
    )
    aucs['risk_score.accepted_auc'] = safe_auc(
        labels_safe,
        [float(row['risk_score']) for row in applied],
    )
    best_o100 = sorted(
        ((name, value) for name, value in aucs.items()
         if name.endswith('.o100_regression_auc')),
        key=lambda item: max(item[1], 1.0 - item[1]),
        reverse=True,
    )[:8]
    best_safe = sorted(
        ((name, value) for name, value in aucs.items()
         if name.endswith('.accepted_auc')),
        key=lambda item: max(item[1], 1.0 - item[1]),
        reverse=True,
    )[:8]
    return {
        'applied_rows': len(applied),
        'best_accepted_auc': best_safe,
        'best_o100_regression_auc': best_o100,
        'o100_regression_rows': sum(labels_o100),
        'safe_accepted_rows': sum(labels_safe),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M733D Accepted-Delta Failure Audit',
        '',
        'M733D replays M733B and M733C on the canary surface and records',
        'per-query selected atoms, source/risk features, metric deltas, and',
        'dense-overlap deltas.  It does not train a new compiler.',
        '',
        '## Outputs',
        '',
        f"- Query rows: `{payload['outputs']['query_rows']}`",
        f"- JSON: `{payload['outputs']['json']}`",
        '',
        '## Policy Summary',
        '',
        '| Policy | Rows | Applied | dRecall | dMAP | dNDCG | dMRR | dCUB | '
        'dO@100 | dO@256 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for policy in POLICIES:
        row = payload['policies'][policy]['summary']
        lines.append(
            f"| `{policy}` | {row['query_rows']} | {row['applied_rows']} | "
            f"{row['d_recall_at_100']:+.6f} | "
            f"{row['d_map_at_100']:+.6f} | "
            f"{row['d_ndcg_at_10']:+.6f} | "
            f"{row['d_mrr_at_20']:+.6f} | "
            f"{row['d_cub']:+.6f} | "
            f"{row['d_o100']:+.6f} | "
            f"{row['d_o256']:+.6f} |"
        )
    lines.extend([
        '',
        '## Separability',
        '',
    ])
    for policy in POLICIES:
        sep = payload['policies'][policy]['separability']
        lines.extend([
            f'### `{policy}`',
            '',
            f"- Applied rows: `{sep['applied_rows']}`",
            f"- O@100 regression rows: `{sep['o100_regression_rows']}`",
            f"- Safe accepted rows: `{sep['safe_accepted_rows']}`",
            '',
            'Best O@100-regression feature AUCs:',
            '',
            '```json',
            json.dumps(sep['best_o100_regression_auc'], indent=2),
            '```',
            '',
            'Best accepted-feature AUCs:',
            '',
            '```json',
            json.dumps(sep['best_accepted_auc'], indent=2),
            '```',
            '',
        ])
    lines.extend([
        '## Decision',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    best = []
    for policy in POLICIES:
        sep = payload['policies'][policy]['separability']
        auc_values = [
            max(float(value), 1.0 - float(value))
            for _name, value in sep['best_o100_regression_auc']
        ]
        best.append(max(auc_values, default=0.5))
    best_auc = max(best, default=0.5)
    if best_auc >= 0.80:
        return (
            'There is a strong inference-time feature separating O@100 loss. '
            'A small atom-risk selector is justified before stopping M733.'
        )
    if best_auc >= 0.70:
        return (
            'There is moderate O@100-loss separability.  Try one bounded '
            'atom-risk selector, but keep it canary-only and reject if hard '
            'gates do not pass.'
        )
    return (
        'No strong inference-time atom/source signature separates O@100 loss. '
        'Do not train a deeper compiler from this surface; either redesign the '
        'teacher/interface or stop the M733 compiler line at canary evidence.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    output_root = args.output_root
    output_json = output_root / 'm733d_summary.json'
    output_md = output_root / 'm733d_report.md'
    output_rows = output_root / 'm733d_query_rows.jsonl'
    datasets = m733a.parse_csv(args.datasets)
    oracle_rows = [
        row for row in m733a.iter_jsonl(args.m683_oracle_rows)
        if str(row['dataset']) in set(datasets)
    ]
    all_rows = []
    payload: dict[str, Any] = {
        'config': {
            'datasets': datasets,
            'policies': POLICIES,
        },
        'created_at_unix': time.time(),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'query_rows': str(output_rows),
        },
        'policies': {},
        'schema': 'm733d_accepted_delta_failure_audit_v1',
    }
    with psycopg.connect(args.dsn) as conn:
        for policy in POLICIES:
            selector, selected_count = selector_for_policy(policy)
            policy_args = args_for_policy(args, selected_count)
            if policy == 'm733c_head_risk_atoms':
                m733c.POLICY_COUNTER.clear()
            gate_model, train_stats, holdout_stats, collect_stats = train_policy_gate(
                conn,
                args=policy_args,
                oracle_rows=oracle_rows,
                selector=selector,
            )
            policy_rows = []
            for dataset in datasets:
                policy_rows.extend(evaluate_policy_dataset(
                    conn,
                    args=policy_args,
                    dataset=dataset,
                    gate_model=gate_model,
                    policy=policy,
                    selector=selector,
                ))
            all_rows.extend(policy_rows)
            payload['policies'][policy] = {
                'collect_stats': collect_stats,
                'gate_holdout_stats': holdout_stats,
                'gate_train_stats': train_stats,
                'policy_counter': dict(sorted(m733c.POLICY_COUNTER.items()))
                if policy == 'm733c_head_risk_atoms' else {},
                'separability': feature_separability(policy_rows),
                'summary': summarize_rows(policy_rows),
            }
    payload['elapsed_seconds'] = time.monotonic() - started
    payload['interpretation'] = interpretation(payload)
    write_jsonl(output_rows, all_rows)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_report(output_md, payload)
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
