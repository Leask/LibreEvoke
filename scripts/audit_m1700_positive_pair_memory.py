#!/usr/bin/env python3
"""Run the fixed M1700 positive-pair forward/backward memory canary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from train_m1690_paired_sparse_kd import (
    load_model,
    pooled_impacts,
    set_seed,
    source_signature,
)


SCHEMA = 'm1700_positive_pair_memory_canary_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=192)
    parser.add_argument('--max-reserved-ratio', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=1700)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def positive_infonce(
    queries: torch.Tensor,
    documents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if queries.shape != documents.shape or queries.ndim != 2:
        raise ValueError('query/document matrices must have equal 2D shape')
    scores = queries @ documents.T
    labels = torch.arange(scores.shape[0], device=scores.device)
    return torch.nn.functional.cross_entropy(scores, labels), scores


def memory_gate(
    *,
    finite_loss: bool,
    finite_gradients: bool,
    peak_reserved_bytes: int,
    total_bytes: int,
    max_reserved_ratio: float,
) -> dict[str, Any]:
    ratio = peak_reserved_bytes / max(total_bytes, 1)
    return {
        'finite_loss': finite_loss,
        'finite_gradients': finite_gradients,
        'peak_reserved_ratio': ratio,
        'max_reserved_ratio': max_reserved_ratio,
        'memory_pass': ratio < max_reserved_ratio,
        'pass': (
            finite_loss
            and finite_gradients
            and ratio < max_reserved_ratio
        ),
    }


def gradients_finite(model: Any) -> bool:
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    return bool(gradients) and all(
        bool(torch.isfinite(gradient).all()) for gradient in gradients
    )


def load_batch(path: Path, batch_size: int) -> tuple[list[str], list[str]]:
    import pyarrow.parquet as parquet

    table = parquet.read_table(
        path,
        columns=['query', 'positive_text'],
    ).slice(0, batch_size)
    rows = table.to_pylist()
    if len(rows) != batch_size:
        raise ValueError('not enough rows for the locked canary batch')
    return (
        [str(row['query']) for row in rows],
        [str(row['positive_text']) for row in rows],
    )


def render(payload: Mapping[str, Any]) -> str:
    gate = payload['gate']
    memory = payload['memory']
    return '\n'.join(
        [
            '# M1700 Positive-Pair Memory Canary',
            '',
            f"Decision: **{payload['decision']}**",
            '',
            f"- batch: `{payload['config']['batch_size']}`",
            f"- InfoNCE: `{payload['metrics']['infonce']:.6f}`",
            f"- positive top1: `{payload['metrics']['positive_top1']:.6f}`",
            f"- peak allocated bytes: `{memory['peak_allocated_bytes']}`",
            f"- peak reserved bytes: `{memory['peak_reserved_bytes']}`",
            f"- device bytes: `{memory['total_bytes']}`",
            f"- reserved ratio: `{gate['peak_reserved_ratio']:.2%}`",
            f"- finite gradients: `{gate['finite_gradients']}`",
            '',
        ]
    )


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.batch_size != 128:
        raise ValueError('M1700 resource canary is locked to batch 128')
    if args.query_max_length != 64 or args.document_max_length != 192:
        raise ValueError('M1700 canary is locked to query64/document192')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    query_texts, document_texts = load_batch(args.data, args.batch_size)
    tokenizer, model = load_model(args.model_path, device)
    model.train()
    model.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    queries = pooled_impacts(
        model,
        tokenizer,
        query_texts,
        device=device,
        max_length=args.query_max_length,
    ).float()
    documents = pooled_impacts(
        model,
        tokenizer,
        document_texts,
        device=device,
        max_length=args.document_max_length,
    ).float()
    loss, scores = positive_infonce(queries, documents)
    loss.backward()
    finite_loss = bool(torch.isfinite(loss))
    finite_gradients = gradients_finite(model)
    labels = torch.arange(args.batch_size, device=device)
    positive_top1 = float((scores.argmax(dim=1) == labels).float().mean())
    if device.type == 'cuda':
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        total_bytes = torch.cuda.get_device_properties(device).total_memory
    else:
        peak_allocated = 0
        peak_reserved = 0
        total_bytes = 1
    gate = memory_gate(
        finite_loss=finite_loss,
        finite_gradients=finite_gradients,
        peak_reserved_bytes=peak_reserved,
        total_bytes=total_bytes,
        max_reserved_ratio=args.max_reserved_ratio,
    )
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_s1_positive_pair_mechanism'
            if gate['pass'] else 'stop_before_s1'
        ),
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
        },
        'metrics': {
            'infonce': float(loss.detach()),
            'positive_top1': positive_top1,
            'score_finite': bool(torch.isfinite(scores).all()),
        },
        'memory': {
            'peak_allocated_bytes': peak_allocated,
            'peak_reserved_bytes': peak_reserved,
            'total_bytes': total_bytes,
        },
        'gate': gate,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    model.zero_grad(set_to_none=True)
    print(payload['decision'])


if __name__ == '__main__':
    main()
