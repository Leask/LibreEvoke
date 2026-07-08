#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Iterable

from rankstage_l_common import read_jsonl, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Derive a RankStage-L calibrated score file at a different depth by '
            'removing a known rank prior and applying a target rank prior.'
        )
    )
    parser.add_argument('--source-scores', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument(
        '--source-prior',
        choices=('reciprocal_rank', 'log_discount', 'top20_boost', 'negative_log_rank'),
        required=True,
    )
    parser.add_argument('--source-alpha', type=float, required=True)
    parser.add_argument('--source-depth', type=int, required=True)
    parser.add_argument(
        '--target-prior',
        choices=('reciprocal_rank', 'log_discount', 'top20_boost', 'negative_log_rank'),
        required=True,
    )
    parser.add_argument('--target-alpha', type=float, required=True)
    parser.add_argument('--target-depth', type=int, required=True)
    return parser.parse_args()


def prior_value(rank: int, *, prior: str) -> float:
    if prior == 'reciprocal_rank':
        return 1.0 / float(rank)
    if prior == 'log_discount':
        return 1.0 / math.log2(rank + 1.0)
    if prior == 'top20_boost':
        return 1.0 if rank <= 20 else 0.0
    if prior == 'negative_log_rank':
        return -math.log(float(rank))
    raise ValueError(f'unsupported prior: {prior}')


def derived_rows(
    rows: Iterable[dict[str, Any]],
    *,
    label: str,
    source_prior: str,
    source_alpha: float,
    source_depth: int,
    target_prior: str,
    target_alpha: float,
    target_depth: int,
) -> Iterable[dict[str, Any]]:
    for row in rows:
        scores = [float(value) for value in row.get('scores') or []]
        raw_scores = list(scores)
        source_active_depth = min(max(0, source_depth), len(raw_scores))
        for index in range(source_active_depth):
            rank = index + 1
            raw_scores[index] -= float(source_alpha) * prior_value(rank, prior=source_prior)

        target_scores = list(raw_scores)
        target_active_depth = min(max(0, target_depth), len(target_scores))
        for index in range(target_active_depth):
            rank = index + 1
            target_scores[index] += float(target_alpha) * prior_value(rank, prior=target_prior)

        output = dict(row)
        output['scores'] = target_scores
        output['model_id'] = label
        output['calibration'] = {
            'source_model_id': row.get('model_id'),
            'derived_from_model_id': row.get('model_id'),
            'removed_prior': source_prior,
            'removed_alpha': float(source_alpha),
            'removed_depth': source_active_depth,
            'prior': target_prior,
            'alpha': float(target_alpha),
            'depth': target_active_depth,
            'score_formula': (
                'source_score - source_alpha * source_prior(rank) '
                '+ target_alpha * target_prior(rank)'
            ),
        }
        yield output


def main() -> int:
    args = parse_args()
    if args.source_depth <= 0 or args.target_depth <= 0:
        raise ValueError('source and target depths must be positive')

    args.output_root.mkdir(parents=True, exist_ok=True)
    output_path = args.output_root / f'{args.label}.scores.jsonl'
    row_count = 0
    with output_path.open('w', encoding='utf-8') as handle:
        for row in derived_rows(
            read_jsonl(args.source_scores),
            label=args.label,
            source_prior=args.source_prior,
            source_alpha=float(args.source_alpha),
            source_depth=int(args.source_depth),
            target_prior=args.target_prior,
            target_alpha=float(args.target_alpha),
            target_depth=int(args.target_depth),
        ):
            row_count += 1
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'source_scores': str(args.source_scores),
        'label': args.label,
        'output_scores': str(output_path),
        'row_count': row_count,
        'source_prior': args.source_prior,
        'source_alpha': float(args.source_alpha),
        'source_depth': int(args.source_depth),
        'target_prior': args.target_prior,
        'target_alpha': float(args.target_alpha),
        'target_depth': int(args.target_depth),
    }
    summary_path = args.output_root / f'{args.label}_derive_summary.json'
    write_json(summary_path, summary)
    print(json.dumps({'summary': str(summary_path), 'scores': str(output_path)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
