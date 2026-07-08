#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from rankstage_l_common import read_jsonl, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Apply inference-visible query gates to RankStage-L score rows.'
    )
    parser.add_argument('--candidate-scores', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label-prefix', required=True)
    parser.add_argument(
        '--config',
        action='append',
        required=True,
        help=(
            'Gate config as min_top20_overlap:min_top50_overlap[:mode], e.g. 18:0 '
            'or 18:43:all. mode=any falls back when any threshold fails; mode=all '
            'falls back only when all active thresholds fail.'
        ),
    )
    parser.add_argument('--depth', type=int, default=100)
    parser.add_argument(
        '--fallback-action',
        choices=('b800', 'local20', 'local50'),
        default='b800',
        help='Action for gated queries: full B800 fallback, rerank only original top20, or rerank only original top50.',
    )
    return parser.parse_args()


def parse_config(value: str) -> tuple[int, int, str]:
    parts = value.split(':')
    if len(parts) not in (2, 3):
        raise ValueError(f'bad --config {value!r}; expected min20:min50[:mode]')
    mode = parts[2] if len(parts) == 3 else 'any'
    if mode not in ('any', 'all'):
        raise ValueError(f'bad gate mode {mode!r}; expected any or all')
    return int(parts[0]), int(parts[1]), mode


def label_for(prefix: str, min20: int, min50: int, mode: str) -> str:
    suffix = f'top20ov{min20}'
    if min50 > 0:
        suffix += f'_top50ov{min50}'
    if mode != 'any':
        suffix += f'_{mode}'
    return f'{prefix}_gate_{suffix}'


def fallback_scores(scores: list[float]) -> list[float]:
    return [-float(index + 1) for index in range(len(scores))]


def local_rerank_scores(scores: list[float], local_depth: int) -> list[float]:
    depth = min(local_depth, len(scores))
    local_order = sorted(range(depth), key=lambda index: (-float(scores[index]), index))
    output = [-10000.0 - float(index + 1) for index in range(len(scores))]
    for rerank_index, original_index in enumerate(local_order):
        output[original_index] = float(depth - rerank_index)
    return output


def action_scores(scores: list[float], action: str) -> list[float]:
    if action == 'b800':
        return fallback_scores(scores)
    if action == 'local20':
        return local_rerank_scores(scores, 20)
    if action == 'local50':
        return local_rerank_scores(scores, 50)
    raise ValueError(f'unsupported fallback action: {action}')


def gate_features(scores: list[float], *, depth: int) -> dict[str, Any]:
    active_depth = min(depth, len(scores))
    order = sorted(range(active_depth), key=lambda index: (-float(scores[index]), index))
    top20 = order[: min(20, active_depth)]
    top50 = order[: min(50, active_depth)]
    top20_original = set(range(min(20, active_depth)))
    top50_original = set(range(min(50, active_depth)))
    return {
        'active_depth': active_depth,
        'top20_overlap': len(set(top20) & top20_original),
        'top50_overlap': len(set(top50) & top50_original),
        'top20_from_beyond20': sum(1 for index in top20 if index >= 20),
        'top50_from_beyond50': sum(1 for index in top50 if index >= 50),
    }


def gated_rows(
    rows: Iterable[dict[str, Any]],
    *,
    label: str,
    min20: int,
    min50: int,
    mode: str,
    fallback_action: str,
    depth: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    by_surface: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        scores = [float(value) for value in row.get('scores') or []]
        features = gate_features(scores, depth=depth)
        failed_reasons: list[str] = []
        if features['top20_overlap'] < min20:
            failed_reasons.append('top20_overlap')
        if min50 > 0 and features['top50_overlap'] < min50:
            failed_reasons.append('top50_overlap')
        active_thresholds = 1 + int(min50 > 0)
        fallback = (
            bool(failed_reasons)
            if mode == 'any'
            else len(failed_reasons) == active_thresholds
        )

        surface = str(row.get('surface') or '')
        counts['rows'] += 1
        by_surface[surface]['rows'] += 1
        if fallback:
            counts['fallback_rows'] += 1
            by_surface[surface]['fallback_rows'] += 1

        gated = dict(row)
        gated['model_id'] = label
        gated['scores'] = action_scores(scores, fallback_action) if fallback else scores
        gated['gate'] = {
            'source_model_id': row.get('model_id'),
            'policy': 'b800_fallback_on_low_top_overlap',
            'min_top20_overlap': min20,
            'min_top50_overlap': min50,
            'mode': mode,
            'fallback_action': fallback_action,
            'fallback': fallback,
            'failed_reasons': failed_reasons,
            'fallback_reasons': failed_reasons if fallback else [],
            'features': features,
        }
        output.append(gated)
    summary = {
        'rows': counts['rows'],
        'fallback_rows': counts['fallback_rows'],
        'fallback_rate': counts['fallback_rows'] / counts['rows'] if counts['rows'] else 0.0,
        'by_surface': {
            key: {
                'rows': value['rows'],
                'fallback_rows': value['fallback_rows'],
                'fallback_rate': value['fallback_rows'] / value['rows'] if value['rows'] else 0.0,
            }
            for key, value in sorted(by_surface.items())
        },
    }
    return output, summary


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    source_rows = list(read_jsonl(args.candidate_scores))
    outputs: list[dict[str, Any]] = []
    for config in args.config:
        min20, min50, mode = parse_config(config)
        label = label_for(args.label_prefix, min20, min50, mode)
        if args.fallback_action != 'b800':
            label = f'{label}_{args.fallback_action}'
        rows, gate_summary = gated_rows(
            source_rows,
            label=label,
            min20=min20,
            min50=min50,
            mode=mode,
            fallback_action=args.fallback_action,
            depth=args.depth,
        )
        path = args.output_root / f'{label}.scores.jsonl'
        with path.open('w', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        outputs.append({
            'label': label,
            'path': str(path),
            'config': {
                'min_top20_overlap': min20,
                'min_top50_overlap': min50,
                'mode': mode,
                'fallback_action': args.fallback_action,
            },
            'gate_summary': gate_summary,
        })

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'candidate_scores': str(args.candidate_scores),
        'label_prefix': args.label_prefix,
        'depth': args.depth,
        'fallback_action': args.fallback_action,
        'outputs': outputs,
    }
    summary_path = args.output_root / f'{args.label_prefix}_gate_manifest.json'
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
