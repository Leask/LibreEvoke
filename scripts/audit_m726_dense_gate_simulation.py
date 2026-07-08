#!/usr/bin/env python3
"""Simulate dense-only gates over M722/M725 per-query replay outputs.

M726 is a diagnostic step.  It asks whether M721b movement has a safe subset
when selected only by dense-equivalence signals.  The gate does not use qrels;
qrels-based retrieval metrics are only read from prior native replay outputs
for post-hoc evaluation.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


METRIC_NAMES = (
    'candidate_upper_bound',
    'dense_overlap_at_10',
    'dense_overlap_at_50',
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'query_support_cosine',
    'query_support_recall',
    'recall_at_100',
)


GateFn = Callable[[dict[str, float]], bool]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Simulate dense-only gates over M722/M725 outputs.',
    )
    parser.add_argument(
        '--roots',
        nargs='+',
        type=Path,
        default=[
            Path('runs/m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1'),
            Path('runs/m725_p1p3_pair_interaction_retrieval_bridge_scale001_v1'),
            Path('runs/m725_p1p3_pair_interaction_retrieval_bridge_scale0005_v1'),
        ],
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=Path('runs/m726_dense_gate_simulation_v1'),
    )
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def metric_delta(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, float]:
    return {
        name: float(candidate.get(name, 0.0)) - float(baseline.get(name, 0.0))
        for name in METRIC_NAMES
    }


def dense_all_nonnegative(delta: dict[str, float]) -> bool:
    return (
        delta['dense_overlap_at_10'] >= 0.0
        and delta['dense_overlap_at_50'] >= 0.0
        and delta['dense_overlap_at_100'] >= 0.0
        and delta['dense_overlap_at_256'] >= 0.0
    )


def build_gates() -> dict[str, GateFn]:
    return {
        'all_candidate': lambda delta: True,
        'head_nonneg': lambda delta: (
            delta['dense_overlap_at_10'] >= 0.0
            and delta['dense_overlap_at_50'] >= 0.0
        ),
        'head_nonneg_support99999': lambda delta: (
            delta['dense_overlap_at_10'] >= 0.0
            and delta['dense_overlap_at_50'] >= 0.0
            and delta['query_support_cosine'] >= -1.0e-5
        ),
        'dense_all_nonneg': dense_all_nonnegative,
        'o100_gain_head_nonneg': lambda delta: (
            delta['dense_overlap_at_100'] > 0.0
            and delta['dense_overlap_at_10'] >= 0.0
            and delta['dense_overlap_at_50'] >= 0.0
        ),
        'o100_gain_dense_all_nonneg': lambda delta: (
            delta['dense_overlap_at_100'] > 0.0
            and dense_all_nonnegative(delta)
        ),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'query_count': len(rows),
    }
    for name in METRIC_NAMES:
        values = [
            row['metrics'].get(name)
            for row in rows
            if row['metrics'].get(name) is not None
        ]
        summary[name] = mean([float(value) for value in values])
    return summary


def macro_summary(datasets: dict[str, Any]) -> dict[str, Any]:
    rows = list(datasets.values())
    summary: dict[str, Any] = {
        'dataset_count': len(rows),
        'query_count': sum(int(row['query_count']) for row in rows),
    }
    for name in METRIC_NAMES:
        summary[name] = mean([float(row[name]) for row in rows])
    return summary


def rows_by_query(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['query_id']): row for row in rows}


def simulate_gate(
    *,
    candidate_rows: list[dict[str, Any]],
    gate: GateFn,
    baseline_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    baseline_by_id = rows_by_query(baseline_rows)
    candidate_by_id = rows_by_query(candidate_rows)
    mixed_rows = []
    accepted = 0
    dense_positive = 0
    dense_positive_accepted = 0
    for query_id, baseline in baseline_by_id.items():
        candidate = candidate_by_id.get(query_id)
        if candidate is None:
            mixed_rows.append(baseline)
            continue
        delta = metric_delta(candidate['metrics'], baseline['metrics'])
        has_o100_gain = delta['dense_overlap_at_100'] > 0.0
        use_candidate = gate(delta)
        accepted += int(use_candidate)
        dense_positive += int(has_o100_gain)
        dense_positive_accepted += int(use_candidate and has_o100_gain)
        mixed_rows.append(candidate if use_candidate else baseline)
    query_count = len(baseline_by_id)
    meta = {
        'accepted_queries': accepted,
        'accepted_share': accepted / float(query_count) if query_count else 0.0,
        'dense_o100_gain_queries': dense_positive,
        'dense_o100_gain_accepted': dense_positive_accepted,
        'dense_o100_gain_accept_share': (
            dense_positive_accepted / float(dense_positive)
            if dense_positive else 0.0
        ),
        'query_count': query_count,
    }
    return mixed_rows, meta


def evaluate_root(root: Path, gates: dict[str, GateFn]) -> dict[str, Any]:
    summary = load_json(root / 'm722_summary.json')
    dataset_payloads: dict[str, Any] = {}
    gate_payloads: dict[str, Any] = {}
    for dataset_path in sorted((root / 'datasets').glob('*.json')):
        dataset = dataset_path.stem
        payload = load_json(dataset_path)
        baseline_rows = payload['query_rows']['P1.3']
        candidate_rows = payload['query_rows']['M721b']
        dataset_payloads[dataset] = {
            'P1.3': summarize_rows(baseline_rows),
            'M721b': summarize_rows(candidate_rows),
        }
        for gate_name, gate in gates.items():
            mixed_rows, meta = simulate_gate(
                baseline_rows=baseline_rows,
                candidate_rows=candidate_rows,
                gate=gate,
            )
            gate_payloads.setdefault(gate_name, {
                'datasets': {},
                'meta': defaultdict(float),
            })
            gate_payloads[gate_name]['datasets'][dataset] = summarize_rows(
                mixed_rows,
            )
            for key, value in meta.items():
                gate_payloads[gate_name]['meta'][key] += float(value)

    baseline_macro = summary['macro']['P1.3']
    candidate_macro = summary['macro']['M721b']
    result_gates = {}
    for gate_name, gate_payload in gate_payloads.items():
        macro = macro_summary(gate_payload['datasets'])
        meta = dict(gate_payload['meta'])
        query_count = meta.get('query_count', 0.0)
        dense_gain = meta.get('dense_o100_gain_queries', 0.0)
        meta['accepted_share'] = (
            meta.get('accepted_queries', 0.0) / query_count
            if query_count else 0.0
        )
        meta['dense_o100_gain_accept_share'] = (
            meta.get('dense_o100_gain_accepted', 0.0) / dense_gain
            if dense_gain else 0.0
        )
        result_gates[gate_name] = {
            'delta_vs_p1': metric_delta(macro, baseline_macro),
            'macro': macro,
            'meta': meta,
        }

    return {
        'baseline_macro': baseline_macro,
        'candidate_delta_vs_p1': metric_delta(candidate_macro, baseline_macro),
        'candidate_macro': candidate_macro,
        'config': summary['config'],
        'gates': result_gates,
        'root': str(root),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M726 Dense-Only Gate Simulation',
        '',
        'M726 simulates confidence gates over M722/M725 per-query native '
        'replay outputs.  Gates use dense-equivalence metrics only; qrels '
        'metrics are used only for post-hoc evaluation.',
        '',
        '## Summary',
        '',
        '| Root | Gate | Accepted | O@100-gain accepted | dNDCG@10 | '
        'dMAP@100 | dR@100 | dMRR@20 | dO@100 | dO@256 | dCUB | '
        'dSupport cos |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for root_result in payload['roots']:
        root_name = Path(root_result['root']).name
        for gate_name, gate_result in root_result['gates'].items():
            delta = gate_result['delta_vs_p1']
            meta = gate_result['meta']
            lines.append(
                f"| `{root_name}` | `{gate_name}` | "
                f"{meta['accepted_share']:.3f} | "
                f"{meta['dense_o100_gain_accept_share']:.3f} | "
                f"{delta['ndcg_at_10']:+.6f} | "
                f"{delta['map_at_100']:+.6f} | "
                f"{delta['recall_at_100']:+.6f} | "
                f"{delta['mrr_at_20']:+.6f} | "
                f"{delta['dense_overlap_at_100']:+.6f} | "
                f"{delta['dense_overlap_at_256']:+.6f} | "
                f"{delta['candidate_upper_bound']:+.6f} | "
                f"{delta['query_support_cosine']:+.6f} |"
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    passing = []
    near_passing = []
    for root_result in payload['roots']:
        for gate_name, gate_result in root_result['gates'].items():
            delta = gate_result['delta_vs_p1']
            meta = gate_result['meta']
            nontrivial = (
                meta['accepted_share'] >= 0.01
                and delta['dense_overlap_at_100'] > 0.0
            )
            if (
                nontrivial
                and delta['dense_overlap_at_100'] >= 0.0
                and delta['candidate_upper_bound'] >= 0.0
                and delta['recall_at_100'] >= 0.0
                and delta['ndcg_at_10'] >= 0.0
                and delta['map_at_100'] >= 0.0
                and delta['mrr_at_20'] >= 0.0
            ):
                passing.append((root_result['root'], gate_name))
            if (
                nontrivial
                and delta['dense_overlap_at_100'] > 0.0
                and delta['candidate_upper_bound'] >= -1.0e-5
                and delta['recall_at_100'] >= 0.0
                and delta['ndcg_at_10'] >= 0.0
                and delta['map_at_100'] >= 0.0
                and delta['mrr_at_20'] >= -1.0e-9
            ):
                near_passing.append((root_result['root'], gate_name))
    if passing:
        return (
            'At least one nontrivial dense-only gate clears the strict full '
            'promotion gate in post-hoc replay.  This is a diagnostic positive '
            'signal: a safe movement subset exists, but a deployable gate still '
            'needs to avoid relying on post-retrieval dense-overlap '
            'measurements.'
        )
    if near_passing:
        return (
            'No nontrivial dense-only gate clears the strict full promotion '
            'gate.  However, at least one gate is a near-pass: rank metrics and '
            'dense overlap improve while candidate upper bound only regresses '
            'within 1e-5.  This is a bounded diagnostic signal, not a '
            'promotion.'
        )
    return (
        'No nontrivial dense-only gate clears the strict full promotion gate.  '
        'The current movement family cannot be rescued by simple '
        'dense-overlap/support selection over existing replay outputs.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    gates = build_gates()
    payload = {
        'gates': sorted(gates),
        'roots': [evaluate_root(root, gates) for root in args.roots],
        'schema': 'm726_dense_gate_simulation_v1',
    }
    payload['interpretation'] = interpret(payload)
    return payload


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = args.output_root / 'm726_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm726_report.md'
    payload = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'interpretation': payload['interpretation'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
