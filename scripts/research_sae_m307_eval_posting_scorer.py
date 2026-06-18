#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings
from research_sae_m307_train_posting_scorer import (
    FEATURES,
    PostingExample,
    PostingScorer,
    candidate_features,
    evaluate_source,
    metric_deltas,
    normalize_examples,
    score_examples,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate a trained M307 posting-level scorer.',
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
    return torch.device(name)


def load_scorer(
    checkpoint: Path,
    *,
    device: torch.device,
) -> tuple[PostingScorer, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    args = payload.get('args') or {}
    features = payload.get('features') or list(FEATURES)
    if list(features) != list(FEATURES):
        raise ValueError('M307 feature contract mismatch')
    model = PostingScorer(
        feature_dim=len(FEATURES),
        hidden_dim=int(args.get('hidden_dim', 96)),
        residual_alpha=float(args.get('residual_alpha', 0.35)),
        score_mode=str(args.get('score_mode', 'residual')),
    )
    state = payload.get('model')
    if not isinstance(state, dict):
        raise ValueError(f'checkpoint has no model state: {checkpoint}')
    model.load_state_dict(state)
    return model.to(device), payload


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_eval_surface(root: Path) -> list[PostingExample]:
    examples: list[PostingExample] = []
    files = sorted(root.glob('*/posting_surface.jsonl'))
    if not files and (root / 'posting_surface.jsonl').exists():
        files = [root / 'posting_surface.jsonl']
    if not files:
        raise ValueError(f'no posting_surface.jsonl files under {root}')
    for path in files:
        for row in read_jsonl(path):
            candidates = row.get('candidates') or []
            if not candidates:
                continue
            doc_ids = [str(candidate['doc_id']) for candidate in candidates]
            relevant = set(str(value) for value in row.get('relevant') or [])
            labels = torch.tensor(
                [1.0 if doc_id in relevant else 0.0 for doc_id in doc_ids],
                dtype=torch.float32,
            )
            features = torch.tensor(
                [candidate_features(candidate) for candidate in candidates],
                dtype=torch.float32,
            )
            scores = {
                'base': torch.tensor(
                    [float(c.get('posting_score') or 0.0) for c in candidates],
                    dtype=torch.float32,
                ),
                'bm25': torch.tensor(
                    [float(c.get('bm25_score') or 0.0) for c in candidates],
                    dtype=torch.float32,
                ),
                'sae': torch.tensor(
                    [float(c.get('sae_score') or 0.0) for c in candidates],
                    dtype=torch.float32,
                ),
                'traversal': torch.tensor(
                    [
                        float(c.get('posting_traversal_score') or 0.0)
                        for c in candidates
                    ],
                    dtype=torch.float32,
                ),
            }
            examples.append(PostingExample(
                dataset=str(row.get('dataset')),
                query_id=str(row.get('query_id')),
                doc_ids=doc_ids,
                features=features,
                labels=labels,
                relevant=relevant,
                scores=scores,
            ))
    if not examples:
        raise ValueError(f'no eval examples under {root}')
    return examples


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
        'config': {
            'surface_root': str(args.surface_root),
            'scorer_checkpoint': str(args.scorer_checkpoint),
            'top_k': args.top_k,
            'device': str(device),
        },
        'baselines': baselines,
        'model': model_metrics,
        'model_delta_vs_base': metric_deltas(model_metrics, baselines['base']),
        'checkpoint_args': checkpoint.get('args') or {},
        'examples': len(examples),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, output)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
