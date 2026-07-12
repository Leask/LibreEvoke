#!/usr/bin/env python3
"""Compare the two completed M1691 paper-schedule branches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from compare_m1690_paired_sparse_kd import branch_comparison


SCHEMA = 'm1691_paper_schedule_comparison_v1'
BRANCH_SCHEMA = 'm1691_paper_schedule_sparse_kd_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stored-summary', type=Path, required=True)
    parser.add_argument('--ensemble-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load_summary(path: Path, branch: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != BRANCH_SCHEMA:
        raise ValueError(f'invalid M1691 branch schema: {path}')
    if payload.get('branch') != branch:
        raise ValueError(f'expected {branch}, found {payload.get("branch")}')
    return payload


def render(payload: Mapping[str, Any]) -> str:
    gate = payload['gate']
    lines = [
        '# M1691 Paper-Schedule Paired Comparison',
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
        '| --- | ---: | ---: | ---: | ---: |',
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
        'decision': 'authorize_scale' if gate['authorize_s2'] else 'stop_kd',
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
    print(f"[m1691-compare] decision={payload['decision']}", flush=True)


if __name__ == '__main__':
    main()
