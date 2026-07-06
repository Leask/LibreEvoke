#!/usr/bin/env python3
"""Export M630 eval-style rows and cross-line gap deltas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_ROOT = Path('runs/m630_p1p4_gap_delta_smoke_v1')
DEFAULT_EVAL_ROOT = Path('runs/m630_p1p4_eval_style_smoke_v1')
DEFAULT_M629_GAP_DELTA = Path(
    'runs/m629_p1p3_gap_delta_shared15_v1/'
    'm629_p1p3_gap_delta_shared15.json',
)
DEFAULT_REPLAYS = {
    'listwise': Path(
        'runs/m630_p1p4_dense_calibrated_scorer_smoke_v1/'
        'm630_p1p4_dense_calibrated_replay.json',
    ),
    'listwise_anchor_0.10': Path(
        'runs/m630_p1p4_dense_calibrated_scorer_smoke_anchor010_v1/'
        'm630_p1p4_dense_calibrated_replay.json',
    ),
    'listwise_anchor_0.25': Path(
        'runs/m630_p1p4_dense_calibrated_scorer_smoke_anchor025_v1/'
        'm630_p1p4_dense_calibrated_replay.json',
    ),
    'listwise_anchor_0.50': Path(
        'runs/m630_p1p4_dense_calibrated_scorer_smoke_anchor050_v1/'
        'm630_p1p4_dense_calibrated_replay.json',
    ),
    'listwise_anchor_1.00': Path(
        'runs/m630_p1p4_dense_calibrated_scorer_smoke_anchor100_v1/'
        'm630_p1p4_dense_calibrated_replay.json',
    ),
    'dense_top100_pairwise': Path(
        'runs/m630_p1p4_dense_calibrated_scorer_smoke_pairwise_v1/'
        'm630_p1p4_dense_calibrated_replay.json',
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize completed M630 smoke replay artifacts.',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--surface', default='m630_p1p4_smoke')
    parser.add_argument('--m629-gap-delta', type=Path, default=DEFAULT_M629_GAP_DELTA)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding='utf-8'))


def metric_delta(
    candidate: dict[str, float],
    baseline: dict[str, float],
    key: str,
) -> float:
    return float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))


def dataset_deltas(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    result = {}
    baseline = payload['baseline']['dataset_macro']
    candidate = payload['candidate']['dataset_macro']
    for dataset, base_row in baseline.items():
        cand_row = candidate[dataset]
        result[dataset] = {
            key: metric_delta(cand_row, base_row, key)
            for key in (
                'ndcg_at_10',
                'map_at_100',
                'recall_at_100',
                'mrr_at_20',
                'dense_overlap_at_100',
            )
        }
    return result


def variant_summary(label: str, path: Path) -> dict[str, Any]:
    payload = load_json(path)
    return {
        'baseline_macro': payload['baseline']['macro'],
        'candidate_macro': payload['candidate']['macro'],
        'dataset_deltas': dataset_deltas(payload),
        'gate_status': payload['gate_status'],
        'input': str(path),
        'macro_delta': payload['deltas'],
        'model_json': payload['model_json'],
        'query_count': payload['baseline']['query_count'],
        'variant': label,
    }


def write_eval_style_outputs(
    *,
    eval_root: Path,
    payload: dict[str, Any],
    source_label: str,
    source_key: str,
    surface: str,
) -> list[str]:
    written = []
    for dataset, summary in payload[source_key]['dataset_macro'].items():
        output_path = eval_root / surface / dataset / source_label / 'eval.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps({
                'dataset': dataset,
                'input_jsonl': payload['input_jsonl'],
                'model_json': payload['model_json'],
                'schema': 'm630_eval_style_summary_v1',
                'source': source_label,
                'summary': summary,
                'surface': surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output_path))
    return written


def context_from_m629(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            'note': 'M629 gap delta artifact missing',
            'path': str(path),
        }
    payload = load_json(path)
    keep = {}
    for name in ('M628 same split', 'M629-B pairwise cross'):
        if name in payload.get('models', {}):
            row = payload['models'][name]
            keep[name] = {
                'baseline_macro': row['baseline_macro'],
                'candidate_macro': row['candidate_macro'],
                'macro_delta': row['macro_delta'],
                'net_top100_positive': row.get('net_top100_positive'),
                'promotion_counts': row.get('promotion_counts'),
            }
    return {
        'decision': payload.get('decision'),
        'note': 'Context only: M628/M629 rows use shared15 eval split, not M630 smoke split.',
        'path': str(path),
        'selected_models': keep,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M630 / P1.4 Gap Delta and Eval Rows',
        '',
        f"- Decision: `{payload['decision']['status']}`",
        f"- Reason: {payload['decision']['reason']}",
        f"- Eval-style root: `{payload['eval_root']}`",
        '',
        '## M630 Smoke Delta',
        '',
        '| Variant | Gate | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dDense overlap@100 | dDense KL |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, row in payload['m630_variants'].items():
        delta = row['macro_delta']
        lines.append(
            f"| `{label}` | `{row['gate_status']}` | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} | "
            f"{delta['dense_kl']:+.6f} |"
        )
    lines.extend([
        '',
        '## Context From Prior Lines',
        '',
        'These rows are not same-split comparisons; they are retained only to '
        'judge whether M630 exceeds the previously observed improvement scale.',
        '',
        '| Model | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | Net top100 positives |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    context = payload['context_vs_m628_m629'].get('selected_models', {})
    for label, row in context.items():
        delta = row['macro_delta']
        lines.append(
            f"| `{label}` | {delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{int(row.get('net_top100_positive') or 0)} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm630_p1p4_gap_delta_smoke.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm630_p1p4_gap_delta_smoke.md'
    )
    variants = {
        label: variant_summary(label, path)
        for label, path in DEFAULT_REPLAYS.items()
    }
    best_label = 'listwise_anchor_0.10'
    best_payload = load_json(DEFAULT_REPLAYS[best_label])
    eval_outputs = write_eval_style_outputs(
        eval_root=args.eval_root,
        payload=best_payload,
        source_key='baseline',
        source_label='P1.3-a010',
        surface=args.surface,
    )
    eval_outputs.extend(write_eval_style_outputs(
        eval_root=args.eval_root,
        payload=best_payload,
        source_key='candidate',
        source_label='P1.4-M630B-anchor010',
        surface=args.surface,
    ))
    payload = {
        'context_vs_m628_m629': context_from_m629(args.m629_gap_delta),
        'decision': {
            'best_m630_variant': best_label,
            'reason': (
                'Best bounded M630 variant improves KL/MAP/MRR on smoke but '
                'has zero Recall@100 delta, below both the +0.005 acceptance '
                'target and the M629-B +0.001923 context gain.'
            ),
            'status': 'stop_calibration_line_not_promoted',
        },
        'eval_root': str(args.eval_root),
        'eval_style_outputs': eval_outputs,
        'm630_variants': variants,
        'schema': 'm630_gap_delta_summary_v1',
        'surface': args.surface,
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
        'decision': payload['decision'],
        'eval_style_count': len(payload['eval_style_outputs']),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
