#!/usr/bin/env python3
"""Select the M1701A depth checkpoint without retrieval qrels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SCHEMA = 'm1701a_depth_checkpoint_selection_v1'
STEPS = (1, 2, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-summary', type=Path, required=True)
    parser.add_argument('--root-signal-summary', type=Path, required=True)
    parser.add_argument(
        '--ordering-summary',
        type=Path,
        action='append',
        required=True,
    )
    parser.add_argument(
        '--teacher-summary',
        type=Path,
        action='append',
        required=True,
    )
    parser.add_argument(
        '--signal-summary',
        type=Path,
        action='append',
        required=True,
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def checkpoint_gate(
    *,
    ordering: dict[str, Any],
    teacher: dict[str, Any],
    signal: dict[str, Any],
    root_signal: dict[str, Any],
) -> dict[str, Any]:
    broad = signal['broad']['2048']
    root_broad = root_signal['broad']['2048']
    hard = signal['hard']
    root_hard = root_signal['hard']
    checks = {
        'ordering_gate': ordering.get('decision') == 'authorize_native_shared3',
        'teacher_gate': bool(teacher.get('gate', {}).get('pass')),
        'broad_top1_floor': (
            broad['positive_top1'] >= root_broad['positive_top1'] - 0.001
        ),
        'broad_mrr_floor': (
            broad['positive_mrr'] >= root_broad['positive_mrr'] - 0.001
        ),
        'hard_top1_nonnegative': (
            hard['positive_top1'] >= root_hard['positive_top1']
        ),
        'hard_mrr_nonnegative': (
            hard['positive_mrr'] >= root_hard['positive_mrr']
        ),
        'hard_pairwise_nonnegative': (
            hard['pairwise_accuracy'] >= root_hard['pairwise_accuracy']
        ),
    }
    return {
        'pass': all(checks.values()),
        'checks': checks,
        'teacher_listwise_kl': float(teacher['candidate']['listwise_kl']),
        'teacher_mrr_delta': float(teacher['gate']['deltas']['positive_mrr']),
        'broad_top1_delta': (
            float(broad['positive_top1']) - float(root_broad['positive_top1'])
        ),
        'broad_mrr_delta': (
            float(broad['positive_mrr']) - float(root_broad['positive_mrr'])
        ),
        'hard_mrr_delta': (
            float(hard['positive_mrr']) - float(root_hard['positive_mrr'])
        ),
    }


def select(
    *,
    training: dict[str, Any],
    root_signal: dict[str, Any],
    orderings: list[dict[str, Any]],
    teachers: list[dict[str, Any]],
    signals: list[dict[str, Any]],
) -> dict[str, Any]:
    if training.get('schema') != 'm1701a_projected_gradcache_canary_v1':
        raise ValueError('unexpected M1701A training schema')
    if root_signal.get('schema') != 'm1700_signal_observability_v1':
        raise ValueError('unexpected root signal schema')
    if not bool(training.get('gate', {}).get('pass')):
        raise ValueError('M1701A depth training did not pass')
    if not (len(orderings) == len(teachers) == len(signals) == len(STEPS)):
        raise ValueError('expected exactly three depth summaries per surface')
    evaluations = []
    for step, ordering, teacher, signal in zip(
        STEPS,
        orderings,
        teachers,
        signals,
        strict=True,
    ):
        if ordering.get('schema') != 'm1700_ordering_cost_gate_v1':
            raise ValueError(f'unexpected ordering schema at step {step}')
        if teacher.get('schema') != 'm1701a_disjoint_teacher_surface_v1':
            raise ValueError(f'unexpected teacher schema at step {step}')
        if signal.get('schema') != 'm1700_signal_observability_v1':
            raise ValueError(f'unexpected signal schema at step {step}')
        evaluations.append(
            {
                'step': step,
                'gate': checkpoint_gate(
                    ordering=ordering,
                    teacher=teacher,
                    signal=signal,
                    root_signal=root_signal,
                ),
            }
        )
    passed = [row for row in evaluations if row['gate']['pass']]
    selected = min(
        passed,
        key=lambda row: row['gate']['teacher_listwise_kl'],
        default=None,
    )
    return {
        'decision': (
            'authorize_m1701a_selected_native_shared3'
            if selected is not None else 'stop_m1701a_depth_route'
        ),
        'evaluations': evaluations,
        'selected_step': selected['step'] if selected is not None else None,
        'selected_checkpoint': (
            training['checkpoints'][str(selected['step'])]
            if selected is not None else None
        ),
    }


def render(payload: dict[str, Any]) -> str:
    lines = [
        '# M1701A Depth Checkpoint Selection',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Step | Teacher KL | Teacher MRR delta | Broad top1 delta | Broad MRR delta | Hard MRR delta | Gate |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['evaluations']:
        gate = row['gate']
        lines.append(
            f"| {row['step']} | {gate['teacher_listwise_kl']:.6f} | "
            f"{gate['teacher_mrr_delta']:+.6f} | "
            f"{gate['broad_top1_delta']:+.6f} | "
            f"{gate['broad_mrr_delta']:+.6f} | "
            f"{gate['hard_mrr_delta']:+.6f} | "
            f"{'pass' if gate['pass'] else 'fail'} |"
        )
    lines.extend(['', f"Selected step: `{payload['selected_step']}`", ''])
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    result = select(
        training=load(args.training_summary),
        root_signal=load(args.root_signal_summary),
        orderings=[load(path) for path in args.ordering_summary],
        teachers=[load(path) for path in args.teacher_summary],
        signals=[load(path) for path in args.signal_summary],
    )
    payload = {
        'schema': SCHEMA,
        **result,
        'inputs': {
            'training_summary': str(args.training_summary.resolve()),
            'root_signal_summary': str(args.root_signal_summary.resolve()),
            'ordering_summaries': [
                str(path.resolve()) for path in args.ordering_summary
            ],
            'teacher_summaries': [
                str(path.resolve()) for path in args.teacher_summary
            ],
            'signal_summaries': [
                str(path.resolve()) for path in args.signal_summary
            ],
        },
        'qrels_usage': 'none',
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
