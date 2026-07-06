#!/usr/bin/env python3
"""Replay a saved M617 recovery ranker over M604-style candidate JSONL."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m617_recovery_ranker import FEATURES
from train_m617_recovery_ranker import PairwiseRecoveryModel
from train_m617_recovery_ranker import evaluate_rows
from train_m617_recovery_ranker import iter_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay a saved M617 model over M604 JSONL rows.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--model-json', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--model-blend-alpha', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=10)
    parser.add_argument('--rerank-max-rank', type=int, default=0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.model_json.exists():
        raise FileNotFoundError(args.model_json)
    for path in args.input_jsonl:
        if not path.exists():
            raise FileNotFoundError(path)
    if not 0.0 <= args.model_blend_alpha <= 1.0:
        raise ValueError('--model-blend-alpha must be in [0, 1]')
    if args.preserve_top_k < 0:
        raise ValueError('--preserve-top-k must be non-negative')
    if args.rerank_max_rank < 0:
        raise ValueError('--rerank-max-rank must be non-negative')


def load_model_json(path: Path) -> PairwiseRecoveryModel:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('features') != list(FEATURES):
        raise ValueError('model features do not match M617 FEATURES')
    if payload.get('model_type') != 'm617_pairwise_recovery_linear':
        raise ValueError('expected m617_pairwise_recovery_linear model')
    coef = payload.get('coef')
    intercept = payload.get('intercept')
    if not (
        isinstance(coef, list)
        and len(coef) == 1
        and isinstance(coef[0], list)
        and isinstance(intercept, list)
    ):
        raise ValueError('invalid M617 model JSON')
    return PairwiseRecoveryModel(
        coef=np.asarray(coef[0], dtype=np.float64),
        scaler_mean=np.asarray(payload['scaler_mean'], dtype=np.float64),
        scaler_scale=np.asarray(payload['scaler_scale'], dtype=np.float64),
    )


def load_eval_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        for row in iter_jsonl(path):
            row = dict(row)
            row['split'] = 'eval'
            rows.append(row)
    return rows


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    candidate = payload['m617_ranker']['macro']
    lines = [
        '# M617 Saved-Model Replay',
        '',
        f"- Query count: `{payload['baseline']['query_count']}`",
        f"- Candidate rows: `{payload['candidate_rows']}`",
        f"- Model blend alpha: `{payload['model_blend_alpha']}`",
        f"- Preserve top-k: `{payload['preserve_top_k']}`",
        f"- Rerank max rank: `{payload['rerank_max_rank']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| `baseline` | {baseline['ndcg_at_10']:.6f} | "
            f"{baseline['map_at_100']:.6f} | "
            f"{baseline['recall_at_100']:.6f} | "
            f"{baseline['mrr_at_20']:.6f} | "
            f"{baseline['candidate_upper_bound']:.6f} |"
        ),
        (
            f"| `m617_ranker` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} |"
        ),
        '',
        '## Per-Dataset Deltas',
        '',
        '| Dataset | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset in sorted(payload['baseline']['dataset_macro']):
        base_row = payload['baseline']['dataset_macro'][dataset]
        cand_row = payload['m617_ranker']['dataset_macro'][dataset]
        lines.append(
            f"| `{dataset}` | "
            f"{cand_row['ndcg_at_10'] - base_row['ndcg_at_10']:+.6f} | "
            f"{cand_row['map_at_100'] - base_row['map_at_100']:+.6f} | "
            f"{cand_row['recall_at_100'] - base_row['recall_at_100']:+.6f} | "
            f"{cand_row['mrr_at_20'] - base_row['mrr_at_20']:+.6f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    rows = load_eval_rows(args.input_jsonl)
    model = load_model_json(args.model_json)
    baseline = evaluate_rows(
        rows,
        model=None,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    candidate = evaluate_rows(
        rows,
        model=model,
        model_blend_alpha=args.model_blend_alpha,
        preserve_top_k=args.preserve_top_k,
        rerank_max_rank=args.rerank_max_rank,
        split='eval',
    )
    payload = {
        'baseline': baseline,
        'candidate_rows': len(rows),
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'm617_ranker': candidate,
        'model_blend_alpha': args.model_blend_alpha,
        'model_json': str(args.model_json),
        'preserve_top_k': args.preserve_top_k,
        'rerank_max_rank': args.rerank_max_rank,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'baseline': payload['baseline']['macro'],
        'm617_ranker': payload['m617_ranker']['macro'],
        'output_json': str(args.output_json),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
