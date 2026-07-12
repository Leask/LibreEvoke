#!/usr/bin/env python3
"""Compare the two locked M1690 S2A branches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


SCHEMA = 'm1690_paired_sparse_kd_comparison_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stored-summary', type=Path, required=True)
    parser.add_argument('--ensemble-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load_summary(path: Path, branch: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != 'm1690_paired_sparse_kd_v1':
        raise ValueError(f'invalid M1690 branch schema: {path}')
    if payload.get('branch') != branch:
        raise ValueError(f'expected {branch}, found {payload.get("branch")}')
    return payload


def selected_metrics(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    step = payload.get('selection', {}).get('selected_step')
    if step is None:
        return None
    for evaluation in payload['evaluations']:
        if evaluation['step'] == step:
            return evaluation['metrics']
    raise ValueError(f'selected step {step} has no evaluation')


def lowest_kl_trained_metrics(
    payload: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    trained = [
        evaluation
        for evaluation in payload['evaluations']
        if int(evaluation['step']) > 0
    ]
    if not trained:
        return None
    return min(
        trained,
        key=lambda evaluation: float(
            evaluation['metrics']['normalized_kl']
        ),
    )['metrics']


def branch_comparison(
    stored: Mapping[str, Any],
    ensemble: Mapping[str, Any],
) -> dict[str, Any]:
    identity = (
        stored['step_zero_scores']['array_sha256']
        == ensemble['step_zero_scores']['array_sha256']
    )
    stored_metrics = lowest_kl_trained_metrics(stored)
    ensemble_metrics = selected_metrics(ensemble)
    stored_complete = (
        any(int(item['step']) == 2000 for item in stored['evaluations'])
        and stored.get('decision') in ('candidate_branch_pass', 'branch_stop')
        and stored_metrics is not None
    )
    ensemble_pass = (
        ensemble.get('decision') == 'candidate_branch_pass'
        and ensemble_metrics is not None
    )
    comparisons: dict[str, Any] = {}
    if stored_complete and ensemble_pass:
        assert stored_metrics is not None
        assert ensemble_metrics is not None
        specifications = {
            'normalized_kl': 'lower',
            'pairwise_agreement': 'higher',
            'top1_agreement': 'higher',
        }
        for name, direction in specifications.items():
            stored_value = float(stored_metrics[name])
            ensemble_value = float(ensemble_metrics[name])
            delta = ensemble_value - stored_value
            better = delta < 0.0 if direction == 'lower' else delta > 0.0
            not_worse = delta <= 0.0 if direction == 'lower' else delta >= 0.0
            comparisons[name] = {
                'direction': direction,
                'stored': stored_value,
                'ensemble': ensemble_value,
                'ensemble_minus_stored': delta,
                'better': better,
                'not_worse': not_worse,
            }
    better_count = sum(
        int(metric['better']) for metric in comparisons.values()
    )
    no_loss = bool(comparisons) and all(
        metric['not_worse'] for metric in comparisons.values()
    )
    return {
        'step_zero_identity': identity,
        'stored_control_complete': stored_complete,
        'ensemble_pass': ensemble_pass,
        'metrics': comparisons,
        'ensemble_better_count': better_count,
        'ensemble_no_loss': no_loss,
        'authorize_s2': (
            identity
            and stored_complete
            and ensemble_pass
            and better_count >= 2
            and no_loss
        ),
    }


def render(payload: Mapping[str, Any]) -> str:
    gate = payload['gate']
    lines = [
        '# M1690 S2A Paired Comparison',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        f"- step-zero identity: `{gate['step_zero_identity']}`",
        f"- stored control complete: `{gate['stored_control_complete']}`",
        f"- ensemble joint gate pass: `{gate['ensemble_pass']}`",
        f"- ensemble wins: `{gate['ensemble_better_count']}/3`",
        f"- ensemble has no loss: `{gate['ensemble_no_loss']}`",
        '',
        '| Metric | Stored | Ensemble | Ensemble - stored | Better |',
        '| --- | ---: | ---: | ---: | --- |',
    ]
    for name, metric in gate['metrics'].items():
        lines.append(
            f"| {name} | {metric['stored']:.6f} | "
            f"{metric['ensemble']:.6f} | "
            f"{metric['ensemble_minus_stored']:+.6f} | "
            f"{'yes' if metric['better'] else 'no'} |"
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    stored = load_summary(args.stored_summary, 'stored_cross_kd')
    ensemble = load_summary(args.ensemble_summary, 'ensemble_kd')
    gate = branch_comparison(stored, ensemble)
    payload = {
        'schema': SCHEMA,
        'decision': 'authorize_s2' if gate['authorize_s2'] else 'stop_s2',
        'gate': gate,
        'inputs': {
            'stored_summary': str(args.stored_summary.resolve()),
            'ensemble_summary': str(args.ensemble_summary.resolve()),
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
    print(f"[m1690-compare] decision={payload['decision']}", flush=True)


if __name__ == '__main__':
    main()
