#!/usr/bin/env python3
"""Audit M641 nonlinear scorer dominance and promotion readiness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_RUNS = (
    (
        'canary',
        Path(
            'runs/m641_p1p3_nonlinear_native_boundary_ranker_canary_v1/'
            'm641_p1p3_nonlinear_native_boundary_replay.json',
        ),
    ),
    (
        'validation',
        Path(
            'runs/m641_p1p3_nonlinear_native_boundary_ranker_validation_v1/'
            'm641_p1p3_nonlinear_native_boundary_replay.json',
        ),
    ),
    (
        'fullgrid',
        Path(
            'runs/m641_p1p3_nonlinear_native_boundary_ranker_fullgrid_v1/'
            'm641_p1p3_nonlinear_native_boundary_replay.json',
        ),
    ),
)
DEFAULT_OUTPUT_ROOT = Path('runs/m642_p1p3_m641_dominance_audit_v1')


def parse_run_spec(value: str) -> tuple[str, Path]:
    if '=' not in value:
        path = Path(value)
        return path.parent.name or path.stem, path
    label, path = value.split('=', 1)
    if not label:
        raise argparse.ArgumentTypeError('run label must not be empty')
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M641 replay dominance and promotion readiness.',
    )
    parser.add_argument(
        '--run',
        action='append',
        default=None,
        type=parse_run_spec,
        help='Replay input as LABEL=PATH. Defaults to canary/validation/fullgrid.',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--promotion-recall-threshold', type=float, default=0.005)
    parser.add_argument('--dataset-regression-threshold', type=float,
                        default=0.001)
    parser.add_argument('--max-positive-dataset-share', type=float,
                        default=0.75)
    parser.add_argument('--m629-reference-recall-delta', type=float,
                        default=0.001923)
    parser.add_argument('--m629-reference-map-delta', type=float,
                        default=0.000078)
    return parser.parse_args()


def load_replay(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def positive_share(dataset_deltas: dict[str, float]) -> dict[str, Any]:
    positives = {
        dataset: delta
        for dataset, delta in dataset_deltas.items()
        if delta > 0.0
    }
    positive_sum = sum(positives.values())
    if not positives or positive_sum <= 0.0:
        return {
            'max_positive_dataset': None,
            'max_positive_delta': 0.0,
            'max_positive_share': 0.0,
            'positive_dataset_count': 0,
            'positive_delta_sum': 0.0,
        }
    max_dataset, max_delta = max(positives.items(), key=lambda item: item[1])
    return {
        'max_positive_dataset': max_dataset,
        'max_positive_delta': max_delta,
        'max_positive_share': max_delta / positive_sum,
        'positive_dataset_count': len(positives),
        'positive_delta_sum': positive_sum,
    }


def analyze_run(
    label: str,
    path: Path,
    replay: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    best = replay['best_result']
    deltas = best['deltas']
    counts = best['candidate']['promotion_counts']
    dataset_deltas = {
        dataset: float(delta)
        for dataset, delta in best['dataset_recall_deltas'].items()
    }
    major_regressions = {
        dataset: delta
        for dataset, delta in dataset_deltas.items()
        if delta < -args.dataset_regression_threshold
    }
    share = positive_share(dataset_deltas)
    net_top100 = (
        int(counts['candidate_positive_top100'])
        - int(counts['baseline_positive_top100'])
    )
    promoted = int(counts['under_ranked_positive_promoted'])
    efficiency = net_top100 / promoted if promoted > 0 else 0.0
    dominance_passed = (
        not major_regressions
        and share['max_positive_share'] <= args.max_positive_dataset_share
    )
    promotion_ready = (
        best['gate_status'] == 'offline_gate_passed'
        and deltas['recall_at_100'] >= args.promotion_recall_threshold
        and deltas['map_at_100'] >= 0.0
        and deltas['ndcg_at_10'] >= 0.0
        and deltas['mrr_at_20'] >= 0.0
        and dominance_passed
    )
    beats_m629 = (
        deltas['recall_at_100'] > args.m629_reference_recall_delta
        and deltas['map_at_100'] > args.m629_reference_map_delta
    )
    if promotion_ready:
        status = 'promotion_ready'
    elif beats_m629:
        status = 'capacity_breakthrough_not_promotion_ready'
    else:
        status = 'not_promoted'

    return {
        'beats_m629_reference': beats_m629,
        'best_config': {
            'gate_status': best['gate_status'],
            'model_blend_alpha': best['model_blend_alpha'],
            'preserve_top_k': best['preserve_top_k'],
            'rerank_max_rank': best['rerank_max_rank'],
        },
        'dataset_recall_deltas': dataset_deltas,
        'deltas': deltas,
        'dominance_passed': dominance_passed,
        'input_json': str(path),
        'label': label,
        'major_regressions': major_regressions,
        'net_top100_positives': net_top100,
        'positive_gain_efficiency': efficiency,
        'positive_share': share,
        'promotion_counts': counts,
        'promotion_ready': promotion_ready,
        'status': status,
    }


def choose_best_audit(audits: list[dict[str, Any]]) -> dict[str, Any]:
    if not audits:
        raise ValueError('no audits')
    return max(
        audits,
        key=lambda audit: (
            audit['promotion_ready'],
            audit['deltas']['recall_at_100'],
            audit['deltas']['map_at_100'],
        ),
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    best = payload['best_audit']
    lines = [
        '# M642 / M641 Dominance Audit',
        '',
        f"Status: `{payload['status']}`",
        '',
        '## Goal',
        '',
        (
            'M642 audits whether the M641 nonlinear native-boundary scorer is '
            'ready for native DB/plugin promotion, or whether it is only a '
            'capacity-positive but dominance-limited signal.'
        ),
        '',
        '## Run Summary',
        '',
        '| Run | Status | alpha | preserve | window | dRecall | dMAP | '
        'net top100 | max positive share | major regressions |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for audit in payload['audits']:
        config = audit['best_config']
        deltas = audit['deltas']
        regressions = ', '.join(sorted(audit['major_regressions'])) or 'none'
        lines.append(
            f"| `{audit['label']}` | `{audit['status']}` | "
            f"{config['model_blend_alpha']:.3f} | "
            f"{config['preserve_top_k']} | "
            f"{config['rerank_max_rank']} | "
            f"{deltas['recall_at_100']:+.6f} | "
            f"{deltas['map_at_100']:+.6f} | "
            f"{audit['net_top100_positives']} | "
            f"{audit['positive_share']['max_positive_share']:.3f} | "
            f"{regressions} |"
        )

    lines.extend([
        '',
        '## Best Audit',
        '',
        f"- Best run: `{best['label']}`",
        f"- Status: `{best['status']}`",
        f"- Promotion ready: `{best['promotion_ready']}`",
        f"- Dominance passed: `{best['dominance_passed']}`",
        f"- Net top100 positives: `{best['net_top100_positives']}`",
        (
            f"- Positive gain efficiency: "
            f"`{best['positive_gain_efficiency']:.3f}`"
        ),
        (
            f"- Max positive dataset: "
            f"`{best['positive_share']['max_positive_dataset']}` "
            f"share `{best['positive_share']['max_positive_share']:.3f}`"
        ),
        '',
        '## Dataset Recall Deltas For Best Run',
        '',
        '| Dataset | dRecall@100 |',
        '| --- | ---: |',
    ])
    for dataset, delta in sorted(best['dataset_recall_deltas'].items()):
        lines.append(f'| `{dataset}` | {delta:+.6f} |')

    lines.extend([
        '',
        '## Interpretation',
        '',
    ])
    if payload['status'] == 'promotion_ready':
        lines.append(
            'M641 passes the recall threshold, non-regression checks, and '
            'dominance gate.  The next step should be native DB/plugin replay.'
        )
    else:
        lines.append(
            'M641 remains a real capacity breakthrough over M629, but it is '
            'not promotion-ready.  Full-grid scaling did not cross the '
            '+0.005 Recall@100 gate, and gains remain concentrated enough that '
            'native DB promotion would be premature.'
        )
        lines.append('')
        lines.append(
            'The next useful work is dominance-aware training or first-stage '
            'generated-posting repair using M641 recovered/displaced examples. '
            'Another unconstrained alpha/grid expansion is unlikely to be the '
            'core breakthrough.'
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    run_specs = args.run or list(DEFAULT_RUNS)
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm642_m641_dominance_audit.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm642_m641_dominance_audit.md'
    )

    audits = [
        analyze_run(label, path, load_replay(path), args)
        for label, path in run_specs
    ]
    best = choose_best_audit(audits)
    status = (
        'promotion_ready'
        if any(audit['promotion_ready'] for audit in audits)
        else 'breakthrough_not_promotion_ready'
    )
    payload = {
        'audits': audits,
        'best_audit': best,
        'criteria': {
            'dataset_regression_threshold': args.dataset_regression_threshold,
            'm629_reference_map_delta': args.m629_reference_map_delta,
            'm629_reference_recall_delta': args.m629_reference_recall_delta,
            'max_positive_dataset_share': args.max_positive_dataset_share,
            'promotion_recall_threshold': args.promotion_recall_threshold,
        },
        'output_md': str(output_md),
        'schema': 'm642_m641_dominance_audit_v1',
        'status': status,
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'best': payload['best_audit']['label'],
        'output_md': payload['output_md'],
        'status': payload['status'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
