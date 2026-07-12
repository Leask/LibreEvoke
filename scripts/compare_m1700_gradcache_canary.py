#!/usr/bin/env python3
"""Compare root and step-4 M1700 GradCache validation surfaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


SCHEMA = 'm1700_gradcache_canary_comparison_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root-summary', type=Path, required=True)
    parser.add_argument('--candidate-summary', type=Path, required=True)
    parser.add_argument('--canary-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def metric_delta(
    root: Mapping[str, Any],
    candidate: Mapping[str, Any],
    names: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    return {
        name: {
            'root': float(root[name]),
            'candidate': float(candidate[name]),
            'delta': float(candidate[name]) - float(root[name]),
        }
        for name in names
    }


def decide(
    *,
    canary_pass: bool,
    broad: Mapping[str, Mapping[str, float]],
    hard: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    broad_loss_ratio = (
        broad['infonce']['candidate']
        / max(broad['infonce']['root'], 1.0e-12)
    )
    checks = {
        'mechanism_pass': canary_pass,
        'broad_infonce_improves_1pct': broad_loss_ratio <= 0.99,
        'broad_top1_floor': broad['positive_top1']['delta'] >= -0.001,
        'broad_mrr_floor': broad['positive_mrr']['delta'] >= -0.001,
        'hard_top1_floor': hard['positive_top1']['delta'] >= -0.01,
        'hard_mrr_floor': hard['positive_mrr']['delta'] >= -0.01,
        'hard_pairwise_floor': hard['pairwise_accuracy']['delta'] >= -0.005,
    }
    if all(checks.values()):
        decision = 'authorize_s1_fixed_50_update_broad_run'
    elif canary_pass:
        decision = 'skip_broad_and_authorize_rlhn_mechanism_canary'
    else:
        decision = 'stop_gradcache_route'
    return {
        'decision': decision,
        'checks': checks,
        'broad_infonce_ratio': broad_loss_ratio,
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1700 GradCache Canary Comparison',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Surface | Metric | Root | Step 4 | Delta |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    for surface in ('broad_2048', 'hard'):
        for name, metric in payload['metrics'][surface].items():
            lines.append(
                f"| {surface} | {name} | {metric['root']:.6f} | "
                f"{metric['candidate']:.6f} | {metric['delta']:+.6f} |"
            )
    lines.extend(['', '## Gate', ''])
    for name, passed in payload['gate']['checks'].items():
        lines.append(f'- {name}: `{passed}`')
    lines.append('')
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    root = load_json(args.root_summary)
    candidate = load_json(args.candidate_summary)
    canary = load_json(args.canary_summary)
    if root.get('schema') != 'm1700_signal_observability_v1':
        raise ValueError('unexpected root signal schema')
    if candidate.get('schema') != root.get('schema'):
        raise ValueError('candidate signal schema mismatch')
    if canary.get('schema') != 'm1700_gradcache_canary_v1':
        raise ValueError('unexpected GradCache canary schema')
    broad = metric_delta(
        root['broad']['2048'],
        candidate['broad']['2048'],
        ('infonce', 'positive_top1', 'positive_mrr'),
    )
    hard = metric_delta(
        root['hard'],
        candidate['hard'],
        (
            'infonce',
            'positive_top1',
            'positive_mrr',
            'pairwise_accuracy',
        ),
    )
    gate = decide(
        canary_pass=bool(canary['gate']['pass']),
        broad=broad,
        hard=hard,
    )
    payload = {
        'schema': SCHEMA,
        'decision': gate['decision'],
        'inputs': {
            'root_summary': str(args.root_summary.resolve()),
            'candidate_summary': str(args.candidate_summary.resolve()),
            'canary_summary': str(args.canary_summary.resolve()),
        },
        'metrics': {
            'broad_2048': broad,
            'hard': hard,
        },
        'gate': gate,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(payload['decision'])


if __name__ == '__main__':
    main()
