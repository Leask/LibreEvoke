#!/usr/bin/env python3
"""Run M733C atom-level head-risk selection canary.

M733C keeps the M733B retrieval-conditioned evaluator and scale policy, but
changes the atom interface: atoms are filtered before quota selection using
only inference-time head-risk features.  This tests whether the M733B
O@100/O@256 regressions are caused by unsafe atoms rather than query-level
scale.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m733a_source_aware_fixed_delta_canary as m733a
import train_m733b_source_risk_calibrated_delta_canary as m733b


DEFAULT_OUTPUT_ROOT = Path('runs/m733c_atom_head_risk_selection_canary_v1')
POLICY_COUNTER: Counter[str] = Counter()


def parse_args() -> argparse.Namespace:
    args = m733a.parse_args()
    if args.output_root == m733a.DEFAULT_OUTPUT_ROOT:
        args.output_root = DEFAULT_OUTPUT_ROOT
    if args.selected_atom_count == 8:
        args.selected_atom_count = 4
    return args


def bounded_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 1.0e-12:
        return 0.0
    return max(0.0, min(1.0, numerator / denominator))


def atom_head_risk(row: dict[str, Any]) -> tuple[float, dict[str, float]]:
    features = row['features']
    same = abs(float(features.get('same_sign_vote_sum', 0.0)))
    opposite = abs(float(features.get('opposite_sign_vote_sum', 0.0)))
    signed_total = same + opposite
    opposite_share = bounded_ratio(opposite, signed_total)
    boundary_atom = float(features.get('boundary_atom', 0.0))
    boundary_impact = abs(float(features.get('boundary_abs_impact', 0.0)))
    max_impact = max(1.0e-12, abs(float(features.get('max_abs_impact', 0.0))))
    boundary_share = bounded_ratio(boundary_impact, max_impact)
    negative_share = max(
        0.0,
        min(1.0, float(features.get('negative_vote_share', 0.0))),
    )
    in_query = max(0.0, min(1.0, float(features.get('in_query', 0.0))))
    p1_visible = max(
        0.0,
        min(1.0, float(features.get('p1_visible_share', 0.0))),
    )
    bm25_visible = max(
        0.0,
        min(1.0, float(features.get('bm25_visible_share', 0.0))),
    )
    risk = (
        0.30 * opposite_share
        + 0.20 * boundary_atom
        + 0.15 * boundary_share
        + 0.15 * negative_share
        + 0.10 * (1.0 - in_query)
        + 0.05 * (1.0 - p1_visible)
        + 0.05 * (1.0 - bm25_visible)
    )
    parts = {
        'bm25_visible': bm25_visible,
        'boundary_atom': boundary_atom,
        'boundary_share': boundary_share,
        'in_query': in_query,
        'negative_share': negative_share,
        'opposite_share': opposite_share,
        'p1_visible': p1_visible,
        'risk': max(0.0, min(1.0, risk)),
    }
    return parts['risk'], parts


def atom_utility(row: dict[str, Any], risk: float) -> float:
    features = row['features']
    abs_vote = math.log1p(max(0.0, float(features.get('abs_vote_sum', 0.0))))
    score_weight = math.log1p(
        max(0.0, float(features.get('score_weight_sum', 0.0))),
    )
    same = math.log1p(abs(float(features.get('same_sign_vote_sum', 0.0))))
    p1_visible = float(features.get('p1_visible_share', 0.0))
    bm25_visible = float(features.get('bm25_visible_share', 0.0))
    return (
        0.35 * abs_vote
        + 0.25 * score_weight
        + 0.15 * same
        + 0.15 * p1_visible
        + 0.10 * bm25_visible
        - 1.25 * risk
    )


def rejection_reason(row: dict[str, Any], risk_parts: dict[str, float]) -> str:
    features = row['features']
    same = abs(float(features.get('same_sign_vote_sum', 0.0)))
    opposite = abs(float(features.get('opposite_sign_vote_sum', 0.0)))
    if risk_parts['boundary_atom']:
        return 'reject_boundary_atom'
    if risk_parts['in_query'] <= 0.0 and risk_parts['p1_visible'] < 0.50:
        if risk_parts['bm25_visible'] < 0.50:
            return 'reject_unsupported_new_atom'
    if risk_parts['in_query'] <= 0.0 and opposite > 0.0:
        return 'reject_new_opposite'
    if opposite > same:
        return 'reject_opposite_dominant'
    if risk_parts['opposite_share'] >= 0.35:
        return 'reject_opposite_share'
    if risk_parts['negative_share'] >= 0.50:
        return 'reject_negative_share'
    if risk_parts['risk'] >= 0.35:
        return 'reject_high_risk'
    return ''


def select_head_risk_atoms(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    query: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    current = m733a.proposal_pool(
        feature_rows,
        bm25_tail_size=args.bm25_tail_size,
        native_tail_size=args.native_tail_size,
        p1_tail_size=args.p1_tail_size,
        pool_size=args.proposal_pool_size,
        preserve_top_k=args.preserve_top_k,
    )
    base_pools = m733a.source_pools(
        args=args,
        current=current,
        events=[],
        feature_rows=feature_rows,
    )
    pools = m733a.corpus_source_pools(
        args=args,
        base_pools=base_pools,
        doc_atoms=doc_atoms,
        feature_rows=feature_rows,
        query=query,
    )
    selected_atom_ids = m733a.quota_atoms(
        args=args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        mode=m733a.QUOTA_MODE,
        pools=pools,
        query=query,
    )
    source_docs = m733a.unique_rows([
        *pools.get('current_tail', []),
        *pools.get('corpus_support_tail', []),
    ])
    atom_rows = m733a.atom_candidate_rows(
        args=args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        pool=source_docs,
        query=query,
    )
    candidates = [
        row for row in atom_rows
        if int(row['atom_id']) in selected_atom_ids
    ]
    accepted = []
    rejected = []
    for row in candidates:
        risk, parts = atom_head_risk(row)
        row = dict(row)
        features = dict(row['features'])
        features['head_risk_score'] = risk
        row['features'] = features
        row['head_risk_parts'] = parts
        reason = rejection_reason(row, parts)
        if reason:
            POLICY_COUNTER[reason] += 1
            rejected.append(row)
            continue
        POLICY_COUNTER['accepted_atoms'] += 1
        accepted.append(row)
    accepted.sort(
        key=lambda row: (
            -atom_utility(row, float(row['features']['head_risk_score'])),
            int(row['atom_id']),
        ),
    )
    selected = accepted[:args.selected_atom_count]
    POLICY_COUNTER['queries'] += 1
    POLICY_COUNTER['candidate_atoms'] += len(candidates)
    POLICY_COUNTER['selected_atoms'] += len(selected)
    return selected, {
        'accepted_atom_count': len(accepted),
        'candidate_atom_count': len(candidates),
        'corpus_support_pool_size': len(pools.get('corpus_support_tail', [])),
        'current_pool_size': len(current),
        'quota_atom_count': len(selected_atom_ids),
        'selected_atom_count': len(selected),
        'source_doc_count': len(source_docs),
    }


def interpretation(payload: dict[str, Any]) -> str:
    holdout = payload['surfaces']['holdout']
    full = payload['surfaces']['full']
    source = 'm733b_risk_gate'
    if m733b.gate_passed(holdout, source) and m733b.gate_passed(full, source):
        return (
            'M733C passes the canary gate. Expand atom-level head-risk '
            'selection to native shared15 before any deep compiler.'
        )
    row = holdout['sources'].get(source, {})
    delta = row.get('delta_vs_baseline', {})
    failures = row.get('summary', {}).get('failure_classes', {})
    return (
        'Do not expand M733C yet. Atom-level head-risk selection did not '
        f'clear the holdout gate. Holdout deltas: '
        f"R@100={delta.get('recall_at_100', 0.0):+.6f}, "
        f"MAP={delta.get('map_at_100', 0.0):+.6f}, "
        f"O@100={delta.get('dense_overlap_at_100', 0.0):+.6f}, "
        f"O@256={delta.get('dense_overlap_at_256', 0.0):+.6f}. "
        f'Failure classes: {failures}.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    POLICY_COUNTER.clear()
    original_selector = m733a.select_source_aware_atoms
    m733a.select_source_aware_atoms = select_head_risk_atoms
    try:
        payload = m733b.run(args)
    finally:
        m733a.select_source_aware_atoms = original_selector
    payload['schema'] = 'm733c_atom_head_risk_selection_canary_v1'
    payload['config']['atom_policy'] = 'head_risk_selection_v1'
    payload['config']['selected_atom_count'] = args.selected_atom_count
    payload['atom_policy'] = dict(sorted(POLICY_COUNTER.items()))
    payload['interpretation'] = interpretation(payload)
    output_json = args.output_json or args.output_root / 'm733c_summary.json'
    output_md = args.output_md or args.output_root / 'm733c_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    m733b.render_markdown(output_md, payload)
    text = output_md.read_text(encoding='utf-8')
    text = text.replace(
        '# M733B Source-Risk Calibrated Delta Canary',
        '# M733C Atom-Level Head-Risk Selection Canary',
        1,
    )
    text = text.replace(
        'M733B reuses the M733A source-aware atom interface, but adds\n'
        'conservative scale/risk calibration.',
        'M733C reuses the M733B evaluator, but filters source-aware atoms\n'
        'with an inference-time head-risk policy before quota selection.',
        1,
    )
    text = text.replace(
        'Do not expand M733B yet.',
        'Do not expand M733C yet.',
    )
    text = text.replace(
        'M733B passes the canary gate.',
        'M733C passes the canary gate.',
    )
    output_md.write_text(text, encoding='utf-8')
    return payload


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'atom_policy': payload['atom_policy'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
