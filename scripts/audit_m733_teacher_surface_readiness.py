#!/usr/bin/env python3
"""Audit M733 teacher/interface readiness from prior evidence.

M733 should not restart from a blind query-side compiler.  This read-only audit
summarizes the current M683-M732 evidence into a concrete next action:

* skip repeating M684/M685 plain selector/document-copy variants;
* keep the M686 atom-delta signal;
* use the M697 source-aware atom quota interface as the next M733A substrate;
* do not launch deep compiler training until native canary gates pass.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_ROOT = Path('runs/m733_teacher_surface_readiness_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M733 teacher surface readiness.',
    )
    parser.add_argument(
        '--m683-rows',
        type=Path,
        default=Path(
            'runs/m683_support_safe_boundary_crossing_v1/'
            'm683_oracle_rows.jsonl',
        ),
    )
    parser.add_argument(
        '--m684-summary',
        type=Path,
        default=Path('runs/m684_query_local_safe_selector_v1/m684_summary.json'),
    )
    parser.add_argument(
        '--m685-summary',
        type=Path,
        default=Path(
            'runs/m685_boundary_proposal_delta_compiler_v1/'
            'm685_summary.json',
        ),
    )
    parser.add_argument(
        '--m686-summary',
        type=Path,
        default=Path('runs/m686_atom_delta_compiler_v1/m686_summary.json'),
    )
    parser.add_argument(
        '--m691-summary',
        type=Path,
        default=Path(
            'runs/m691_retrieval_teacher_proposal_expansion_all_v1/'
            'm691_summary.json',
        ),
    )
    parser.add_argument(
        '--m697-summary',
        type=Path,
        default=Path('runs/m697_atom_quota_expansion_v1/m697_summary.json'),
    )
    parser.add_argument(
        '--m699-summary',
        type=Path,
        default=Path(
            'runs/m699_dense_boundary_source_size384_v1/'
            'm698_summary.json',
        ),
    )
    parser.add_argument(
        '--m727-summary',
        type=Path,
        default=Path(
            'runs/m727_pre_retrieval_confidence_proxy_v1/'
            'm727_summary.json',
        ),
    )
    parser.add_argument(
        '--m728-summary',
        type=Path,
        default=Path(
            'runs/m728_training_depth_vs_gate_audit_v1/'
            'm728_summary.json',
        ),
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected JSON object')
    return data


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            rows.append(row)
    return rows


def nested(
    data: dict[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def metric_delta(
    summary: dict[str, Any],
    *,
    split: str,
    source: str,
) -> dict[str, float]:
    value = nested(
        summary,
        'surfaces',
        split,
        'sources',
        source,
        'delta_vs_baseline',
        default={},
    )
    if not isinstance(value, dict):
        return {}
    return {
        str(key): float(number)
        for key, number in value.items()
        if isinstance(number, int | float)
    }


def source_summary(
    summary: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    value = nested(
        summary,
        'aggregate',
        'source_summary',
        mode,
        default={},
    )
    return value if isinstance(value, dict) else {}


def m683_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    event_rows = [
        row for row in rows
        if int(row.get('event_count') or 0) > 0
    ]
    rank_safe = [
        row for row in rows
        if (row.get('rank_safe_oracle') or {}).get('accepted')
    ]
    support_safe = [
        row for row in rows
        if (row.get('support_safe_oracle') or {}).get('accepted')
    ]
    datasets = sorted({str(row.get('dataset')) for row in rows})
    event_datasets = sorted({str(row.get('dataset')) for row in event_rows})
    return {
        'datasets': datasets,
        'event_datasets': event_datasets,
        'event_query_count': len(event_rows),
        'rank_safe_accepted': len(rank_safe),
        'rank_safe_accept_rate': len(rank_safe) / total if total else 0.0,
        'support_safe_accepted': len(support_safe),
        'support_safe_accept_rate': (
            len(support_safe) / total if total else 0.0
        ),
        'total_query_count': total,
    }


def readiness_decision(payload: dict[str, Any]) -> dict[str, Any]:
    m697_support = payload['interface_visibility']['m697_support_atoms384']
    m699_support = payload['interface_visibility']['m699_support_atoms384']
    m684_delta = payload['prior_selector_results']['m684_holdout_gate_delta']
    m685_delta = payload['prior_selector_results']['m685_holdout_gate_delta']
    m686_delta = payload['prior_selector_results']['m686_holdout_atom_delta_all']
    m727 = payload['stop_signals']['m727_proxy_auc']
    m728 = payload['stop_signals']['m728_depth_audit']

    m697_ready = m697_support.get('atom_visibility_share', 0.0) >= 0.80
    dense_interface_not_ready = (
        m699_support.get('atom_visibility_share', 0.0) < 0.80
        or m699_support.get('full_hit_share', 0.0) < 0.05
    )
    plain_selector_failed = (
        m684_delta.get('recall_at_100', 0.0) <= 0.0
        or m685_delta.get('recall_at_100', 0.0) <= 0.0
        or m685_delta.get('map_at_100', 0.0) <= 0.0
    )
    atom_delta_has_signal = (
        m686_delta.get('recall_at_100', 0.0) > 0.0
        and m686_delta.get('candidate_upper_bound', 0.0) > 0.0
    )
    proxy_not_deployable = (
        m727.get('train_auc', 0.0) - m727.get('eval_auc', 0.0) > 0.25
    )
    depth_not_primary = (
        m728.get('loss_decreased_o100_down_count', 0)
        >= max(1, int(0.4 * m728.get('loss_decreased_count', 0)))
    )

    checks = {
        'atom_delta_has_signal': atom_delta_has_signal,
        'dense_interface_not_ready_for_deep_training': (
            dense_interface_not_ready
        ),
        'm697_source_aware_visibility_ready': m697_ready,
        'plain_selector_failed': plain_selector_failed,
        'proxy_not_deployable': proxy_not_deployable,
        'training_depth_not_primary': depth_not_primary,
    }
    if m697_ready and plain_selector_failed and atom_delta_has_signal:
        action = 'start_m733a_source_aware_fixed_delta_canary'
    else:
        action = 'collect_more_teacher_surface_before_training'
    if dense_interface_not_ready:
        deep_training = 'not_ready'
    else:
        deep_training = 'eligible_after_canary'
    return {
        'action': action,
        'checks': checks,
        'deep_training_status': deep_training,
        'status': (
            'ready_for_small_m733a_canary'
            if action.startswith('start_m733a') else 'not_ready'
        ),
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    m683_rows = iter_jsonl(args.m683_rows)
    m684 = load_json(args.m684_summary)
    m685 = load_json(args.m685_summary)
    m686 = load_json(args.m686_summary)
    m691 = load_json(args.m691_summary)
    m697 = load_json(args.m697_summary)
    m699 = load_json(args.m699_summary)
    m727 = load_json(args.m727_summary)
    m728 = load_json(args.m728_summary)

    payload: dict[str, Any] = {
        'artifacts': {
            'm683_rows': str(args.m683_rows),
            'm684_summary': str(args.m684_summary),
            'm685_summary': str(args.m685_summary),
            'm686_summary': str(args.m686_summary),
            'm691_summary': str(args.m691_summary),
            'm697_summary': str(args.m697_summary),
            'm699_summary': str(args.m699_summary),
            'm727_summary': str(args.m727_summary),
            'm728_summary': str(args.m728_summary),
        },
        'created_at_unix': time.time(),
        'interface_visibility': {
            'm697_oracle_teacher48': source_summary(m697, 'oracle_teacher48'),
            'm697_support_atoms48': source_summary(m697, 'support_atoms48'),
            'm697_support_atoms384': source_summary(m697, 'support_atoms384'),
            'm699_inference_heads24': source_summary(
                m699,
                'inference_heads24',
            ),
            'm699_support_atoms384': source_summary(m699, 'support_atoms384'),
        },
        'm683': m683_stats(m683_rows),
        'm691': {
            'best_mode': m691.get('best_mode'),
            'interpretation': m691.get('interpretation'),
        },
        'prior_selector_results': {
            'm684_gate_holdout_auc': nested(
                m684,
                'gate_holdout_stats',
                'auc',
            ),
            'm684_holdout_gate_delta': metric_delta(
                m684,
                split='holdout',
                source='selector_expansion_gate',
            ),
            'm685_gate_holdout_auc': nested(
                m685,
                'gate_holdout_stats',
                'auc',
            ),
            'm685_holdout_gate_delta': metric_delta(
                m685,
                split='holdout',
                source='proposal_expansion_gate',
            ),
            'm686_atom_auc': nested(m686, 'atom_stats', 'auc'),
            'm686_holdout_atom_delta_all': metric_delta(
                m686,
                split='holdout',
                source='atom_delta_all',
            ),
            'm686_holdout_atom_delta_gate': metric_delta(
                m686,
                split='holdout',
                source='atom_delta_gate',
            ),
        },
        'schema': 'm733_teacher_surface_readiness_v1',
        'stop_signals': {
            'm727_interpretation': m727.get('interpretation'),
            'm727_proxy_auc': {
                'eval_auc': nested(m727, 'training', 'eval_auc'),
                'train_auc': nested(m727, 'training', 'train_auc'),
            },
            'm728_depth_audit': nested(m728, 'summary', default={}),
        },
    }
    payload['decision'] = readiness_decision(payload)
    return payload


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    if value is None:
        return 'n/a'
    return str(value)


def render_report(payload: dict[str, Any]) -> str:
    decision = payload['decision']
    m683 = payload['m683']
    selectors = payload['prior_selector_results']
    visibility = payload['interface_visibility']
    checks = decision['checks']
    lines = [
        '# M733A Teacher Surface Readiness Audit',
        '',
        f"Status: `{decision['status']}`",
        '',
        'This is a read-only audit for the first M733 executable step.  It',
        'does not train a compiler and does not modify native index geometry.',
        'It decides whether the next step should reuse the M697 source-aware',
        'atom interface for a small fixed-delta canary, or whether more',
        'teacher/interface work is needed first.',
        '',
        '## M683 Oracle Surface',
        '',
        '| Item | Value |',
        '| --- | ---: |',
        f"| Total queries | {m683['total_query_count']} |",
        f"| Event queries | {m683['event_query_count']} |",
        f"| Rank-safe accepted | {m683['rank_safe_accepted']} |",
        f"| Support-safe accepted | {m683['support_safe_accepted']} |",
        '',
        'M683 remains the positive feasibility proof, but it is an oracle',
        'surface.  The deployable route must replace qrels/event knowledge with',
        'inference-time native and atom-source features.',
        '',
        '## Prior Selector Results',
        '',
        '| Source | Key signal | dRecall@100 | dMAP@100 | dCUB |',
        '| --- | ---: | ---: | ---: | ---: |',
        '| M684 holdout gate | '
        f"{fmt(selectors['m684_gate_holdout_auc'])} AUC | "
        f"{fmt(selectors['m684_holdout_gate_delta'].get('recall_at_100'))} | "
        f"{fmt(selectors['m684_holdout_gate_delta'].get('map_at_100'))} | "
        f"{fmt(selectors['m684_holdout_gate_delta'].get('candidate_upper_bound'))} |",
        '| M685 holdout gate | '
        f"{fmt(selectors['m685_gate_holdout_auc'])} AUC | "
        f"{fmt(selectors['m685_holdout_gate_delta'].get('recall_at_100'))} | "
        f"{fmt(selectors['m685_holdout_gate_delta'].get('map_at_100'))} | "
        f"{fmt(selectors['m685_holdout_gate_delta'].get('candidate_upper_bound'))} |",
        '| M686 atom all | '
        f"{fmt(selectors['m686_atom_auc'])} atom AUC | "
        f"{fmt(selectors['m686_holdout_atom_delta_all'].get('recall_at_100'))} | "
        f"{fmt(selectors['m686_holdout_atom_delta_all'].get('map_at_100'))} | "
        f"{fmt(selectors['m686_holdout_atom_delta_all'].get('candidate_upper_bound'))} |",
        '',
        'Interpretation: query-level gates are not the bottleneck by themselves;',
        'the document-copy delta basis failed.  Atom-level deltas have signal,',
        'but need a better source-aware candidate interface and hard gates.',
        '',
        '## Atom Interface Visibility',
        '',
        '| Surface | Visibility | Full-hit share | Rows |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name in [
        'm697_support_atoms48',
        'm697_support_atoms384',
        'm697_oracle_teacher48',
        'm699_inference_heads24',
        'm699_support_atoms384',
    ]:
        row = visibility[name]
        lines.append(
            f"| {name} | "
            f"{fmt(row.get('atom_visibility_share'))} | "
            f"{fmt(row.get('full_hit_share'))} | "
            f"{fmt(row.get('rows'))} |",
        )
    lines.extend([
        '',
        'M697 shows that source-aware support atom budgets can expose the',
        'M691/M683-style retrieval target.  M699 shows the dense-boundary',
        'version is only partially ready and should not jump straight to deep',
        'training.',
        '',
        '## Stop Signals',
        '',
        '| Check | Pass |',
        '| --- | --- |',
    ])
    for key, value in sorted(checks.items()):
        lines.append(f'| `{key}` | `{str(value).lower()}` |')
    lines.extend([
        '',
        '## Decision',
        '',
        f"- Action: `{decision['action']}`.",
        f"- Deep training status: `{decision['deep_training_status']}`.",
        '',
        'M733A should use a small source-aware fixed-delta canary, not a deep',
        'compiler.  The candidate interface should start from the M697',
        '`support_atoms384` shape with protected head atoms as explicit risk',
        'features.  Promotion still requires native canary metrics to be',
        'non-negative for Recall@100, MAP@100, CUB, O@100/O@256, NDCG@10, and',
        'MRR@20.',
        '',
        '## Next Step',
        '',
        'Implement M733A as a native canary over',
        '`fiqa,arguana,scidocs,cqadupstack`: fixed source-aware atom quota,',
        'fixed small delta family, and a train-only global selector.  Do not',
        'expand to shared15 until canary passes the hard dense-equivalence',
        'gates.',
        '',
    ])
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.output_root / 'm733a_summary.json'
    output_md = args.output_md or args.output_root / 'm733a_report.md'

    payload = build_payload(args)
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    output_md.write_text(render_report(payload), encoding='utf-8')


if __name__ == '__main__':
    main()
