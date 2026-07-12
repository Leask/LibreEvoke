#!/usr/bin/env python3
"""Select an M1700 broad checkpoint without retrieval benchmark qrels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA = 'm1700_broad_checkpoint_selection_v1'
STEPS = (10, 25, 50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root-summary', type=Path, required=True)
    parser.add_argument(
        '--candidate-summary',
        type=Path,
        action='append',
        required=True,
    )
    parser.add_argument('--training-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def checkpoint_gate(
    root: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    root_broad = root['broad']['2048']
    candidate_broad = candidate['broad']['2048']
    root_hard = root['hard']
    candidate_hard = candidate['hard']
    checks = {
        'broad_infonce_improves': (
            candidate_broad['infonce'] <= 0.99 * root_broad['infonce']
        ),
        'broad_top1_floor': (
            candidate_broad['positive_top1']
            >= root_broad['positive_top1'] - 0.001
        ),
        'broad_mrr_floor': (
            candidate_broad['positive_mrr']
            >= root_broad['positive_mrr'] - 0.001
        ),
        'hard_top1_floor': (
            candidate_hard['positive_top1']
            >= root_hard['positive_top1'] - 0.01
        ),
        'hard_mrr_floor': (
            candidate_hard['positive_mrr']
            >= root_hard['positive_mrr'] - 0.01
        ),
        'hard_pairwise_floor': (
            candidate_hard['pairwise_accuracy']
            >= root_hard['pairwise_accuracy'] - 0.005
        ),
    }
    return {
        'pass': all(checks.values()),
        'checks': checks,
        'broad_infonce': float(candidate_broad['infonce']),
        'broad_infonce_ratio': (
            float(candidate_broad['infonce'])
            / max(float(root_broad['infonce']), 1.0e-12)
        ),
    }


def select(
    root: Mapping[str, Any],
    candidates: Sequence[tuple[int, Mapping[str, Any], str]],
    *,
    training_pass: bool,
) -> dict[str, Any]:
    evaluations = []
    for step, candidate, path in candidates:
        gate = checkpoint_gate(root, candidate)
        evaluations.append(
            {
                'step': step,
                'summary': path,
                'gate': gate,
            }
        )
    passed = [item for item in evaluations if item['gate']['pass']]
    selected = min(
        passed,
        key=lambda item: item['gate']['broad_infonce'],
        default=None,
    )
    if not training_pass:
        decision = 'stop_broad_training_integrity'
        selected = None
    elif selected is None:
        decision = 'skip_broad_and_authorize_rlhn_mechanism_canary'
    else:
        decision = 'authorize_m1691_ordering_and_cost_gate'
    return {
        'decision': decision,
        'training_pass': training_pass,
        'evaluations': evaluations,
        'selected_step': selected['step'] if selected is not None else None,
        'selected_summary': (
            selected['summary'] if selected is not None else None
        ),
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1700 Broad Checkpoint Selection',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Step | Broad InfoNCE | Ratio | Gate |',
        '| ---: | ---: | ---: | --- |',
    ]
    for item in payload['evaluations']:
        gate = item['gate']
        lines.append(
            f"| {item['step']} | {gate['broad_infonce']:.6f} | "
            f"{gate['broad_infonce_ratio']:.4f} | "
            f"{'pass' if gate['pass'] else 'fail'} |"
        )
    lines.extend(
        [
            '',
            f"Selected step: `{payload['selected_step']}`",
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if len(args.candidate_summary) != len(STEPS):
        raise ValueError('expected exactly three fixed candidate summaries')
    root = load_json(args.root_summary)
    training = load_json(args.training_summary)
    candidates = []
    for step, path in zip(STEPS, args.candidate_summary, strict=True):
        payload = load_json(path)
        if payload.get('schema') != 'm1700_signal_observability_v1':
            raise ValueError(f'unexpected signal schema: {path}')
        candidates.append((step, payload, str(path.resolve())))
    selection = select(
        root,
        candidates,
        training_pass=bool(training['gate']['pass']),
    )
    payload = {
        'schema': SCHEMA,
        **selection,
        'inputs': {
            'root_summary': str(args.root_summary.resolve()),
            'training_summary': str(args.training_summary.resolve()),
        },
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
