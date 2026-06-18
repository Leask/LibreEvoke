#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from research_sae_common import write_json
from research_sae_m307_eval_posting_scorer import load_eval_surface
from research_sae_m307_source_bucket_scorer import (
    BUCKETS,
    SourceBucketScorer,
    score_examples,
)
from research_sae_m307_train_posting_scorer import (
    FEATURES,
    evaluate_source,
    metric_deltas,
    normalize_examples,
)
from research_sae_m110_full_corpus_index_eval import evaluate_rankings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate a trained M307 source-bucket scorer.',
    )
    parser.add_argument('--surface-root', type=Path, required=True)
    parser.add_argument('--scorer-checkpoint', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'cuda':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def load_scorer(
    checkpoint: Path,
    *,
    device: torch.device,
) -> tuple[SourceBucketScorer, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    args = payload.get('args') or {}
    features = payload.get('features') or list(FEATURES)
    buckets = payload.get('buckets') or list(BUCKETS)
    if list(features) != list(FEATURES):
        raise ValueError('M307 feature contract mismatch')
    if list(buckets) != list(BUCKETS):
        raise ValueError('M307 source-bucket contract mismatch')
    model = SourceBucketScorer(
        feature_dim=len(FEATURES),
        hidden_dim=int(args.get('hidden_dim', 96)),
        residual_alpha=float(args.get('residual_alpha', 0.35)),
    )
    state = payload.get('model')
    if not isinstance(state, dict):
        raise ValueError(f'checkpoint has no model state: {checkpoint}')
    model.load_state_dict(state)
    model.eval()
    return model.to(device), payload


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    examples = load_eval_surface(args.surface_root)
    normalize_examples(examples)
    model, checkpoint = load_scorer(args.scorer_checkpoint, device=device)
    baselines = {
        source: evaluate_source(examples, source, top_k=args.top_k)
        for source in ('bm25', 'sae', 'base', 'traversal')
    }
    rankings = score_examples(
        model,
        examples,
        device=device,
        top_k=args.top_k,
    )
    model_metrics = evaluate_rankings(
        rankings,
        [example.relevant for example in examples],
    )
    output = {
        'baselines': baselines,
        'bucket_contract': {'buckets': list(BUCKETS)},
        'checkpoint_args': checkpoint.get('args') or {},
        'config': {
            'device': str(device),
            'scorer_checkpoint': str(args.scorer_checkpoint),
            'surface_root': str(args.surface_root),
            'top_k': args.top_k,
        },
        'examples': len(examples),
        'model': model_metrics,
        'model_delta_vs_base': metric_deltas(model_metrics, baselines['base']),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
