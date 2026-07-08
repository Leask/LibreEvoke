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
        description='Apply simple runtime-safe RankStage-L score calibration priors.'
    )
    parser.add_argument('--candidate-scores', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label-prefix', required=True)
    parser.add_argument(
        '--prior',
        choices=('reciprocal_rank', 'log_discount', 'top20_boost', 'negative_log_rank'),
        required=True,
    )
    parser.add_argument('--alpha', type=float, action='append', required=True)
    parser.add_argument('--depth', type=int, default=100)
    return parser.parse_args()


def safe_float_label(value: float) -> str:
    text = f'{value:g}'.replace('-', 'm').replace('.', 'p')
    return text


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


def calibrated_rows(
    rows: Iterable[dict[str, Any]],
    *,
    alpha: float,
    prior: str,
    depth: int,
    label: str,
) -> Iterable[dict[str, Any]]:
    for row in rows:
        scores = [float(value) for value in row.get('scores') or []]
        active_depth = min(depth, len(scores))
        calibrated = list(scores)
        for index in range(active_depth):
            rank = index + 1
            calibrated[index] = float(scores[index]) + float(alpha) * prior_value(rank, prior=prior)
        output = dict(row)
        output['scores'] = calibrated
        output['model_id'] = label
        output['calibration'] = {
            'source_model_id': row.get('model_id'),
            'prior': prior,
            'alpha': alpha,
            'depth': active_depth,
            'score_formula': f'score + alpha * {prior}',
        }
        yield output


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, Any]] = []
    source_rows = list(read_jsonl(args.candidate_scores))
    for alpha in args.alpha:
        label = f'{args.label_prefix}_{args.prior}_a{safe_float_label(alpha)}'
        path = args.output_root / f'{label}.scores.jsonl'
        with path.open('w', encoding='utf-8') as handle:
            for row in calibrated_rows(
                source_rows,
                alpha=float(alpha),
                prior=args.prior,
                depth=args.depth,
                label=label,
            ):
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        outputs.append({
            'label': label,
            'path': str(path),
            'alpha': float(alpha),
            'prior': args.prior,
        })

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'candidate_scores': str(args.candidate_scores),
        'label_prefix': args.label_prefix,
        'prior': args.prior,
        'depth': args.depth,
        'outputs': outputs,
    }
    summary_path = args.output_root / f'{args.label_prefix}_{args.prior}_calibration_manifest.json'
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
