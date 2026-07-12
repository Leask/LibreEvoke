#!/usr/bin/env python3
"""Audit whether broad or curated M1700 contrastive data has signal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from train_m1690_paired_sparse_kd import (
    load_model,
    pooled_impacts,
    set_seed,
    source_signature,
)


SCHEMA = 'm1700_signal_observability_v1'
POOL_SIZES = (128, 512, 2048)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--broad-data', type=Path, required=True)
    parser.add_argument('--hard-data', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--broad-windows', type=int, default=4)
    parser.add_argument('--hard-rows', type=int, default=1024)
    parser.add_argument('--encode-batch-size', type=int, default=32)
    parser.add_argument('--hard-row-batch-size', type=int, default=16)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=192)
    parser.add_argument('--seed', type=int, default=1700)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def quantiles(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().float().cpu()
    return {
        'p05': float(torch.quantile(values, 0.05)),
        'p10': float(torch.quantile(values, 0.10)),
        'p50': float(torch.quantile(values, 0.50)),
        'p90': float(torch.quantile(values, 0.90)),
        'p95': float(torch.quantile(values, 0.95)),
    }


def ranking_observations(
    scores: torch.Tensor,
    positive_indices: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if scores.ndim != 2 or positive_indices.shape != (scores.shape[0],):
        raise ValueError('invalid score matrix or positive indices')
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('non-finite retrieval score')
    rows = torch.arange(scores.shape[0], device=scores.device)
    positive = scores[rows, positive_indices]
    mask = torch.nn.functional.one_hot(
        positive_indices,
        num_classes=scores.shape[1],
    ).bool()
    negative = scores.masked_fill(mask, -torch.inf)
    hardest = negative.max(dim=1).values
    ranks = 1 + (negative > positive.unsqueeze(1)).sum(dim=1)
    losses = torch.nn.functional.cross_entropy(
        scores,
        positive_indices,
        reduction='none',
    )
    return {
        'positive': positive,
        'hardest_negative': hardest,
        'margin': positive - hardest,
        'rank': ranks,
        'loss': losses,
    }


def summarize_observations(
    observations: Sequence[Mapping[str, torch.Tensor]],
) -> dict[str, Any]:
    if not observations:
        raise ValueError('no ranking observations')
    combined = {
        key: torch.cat([item[key].detach().cpu() for item in observations])
        for key in observations[0]
    }
    ranks = combined['rank'].float()
    margins = combined['margin'].float()
    return {
        'queries': int(ranks.numel()),
        'infonce': float(combined['loss'].float().mean()),
        'positive_top1': float((ranks == 1).float().mean()),
        'positive_mrr': float(torch.reciprocal(ranks).mean()),
        'positive_rank_mean': float(ranks.mean()),
        'positive_rank_max': int(ranks.max()),
        'margin': quantiles(margins),
        'positive_score': quantiles(combined['positive']),
        'hardest_negative_score': quantiles(
            combined['hardest_negative']
        ),
    }


def signal_decision(
    broad_2048: Mapping[str, Any],
    hard: Mapping[str, Any],
) -> dict[str, Any]:
    broad_informative = (
        broad_2048['positive_top1'] < 0.995
        or broad_2048['infonce'] >= 0.01
    )
    hard_informative = (
        hard['positive_top1'] < 0.995
        or hard['infonce'] >= 0.01
        or hard['pairwise_accuracy'] < 0.999
    )
    if broad_informative:
        decision = 'authorize_s1_gradcache_mechanism_canary'
    elif hard_informative:
        decision = 'authorize_s1_rlhn_mechanism_canary'
    else:
        decision = 'stop_m1700_before_training'
    return {
        'broad_large_pool_informative': broad_informative,
        'hard_negative_informative': hard_informative,
        'decision': decision,
        'thresholds': {
            'top1_saturation_floor': 0.995,
            'infonce_signal_floor': 0.01,
            'hard_pairwise_saturation_floor': 0.999,
        },
    }


def load_broad_rows(path: Path, rows: int) -> list[dict[str, Any]]:
    import pyarrow.parquet as parquet

    table = parquet.read_table(
        path,
        columns=['query', 'positive_text'],
    ).slice(0, rows)
    result = table.to_pylist()
    if len(result) != rows:
        raise ValueError(f'expected {rows} broad rows, found {len(result)}')
    return result


def load_hard_rows(path: Path, rows: int) -> list[dict[str, Any]]:
    import pyarrow.parquet as parquet

    table = parquet.read_table(
        path,
        columns=['query', 'positive_text', 'negative_texts'],
    ).slice(0, rows)
    result = table.to_pylist()
    if len(result) != rows:
        raise ValueError(f'expected {rows} hard rows, found {len(result)}')
    if any(len(row['negative_texts']) != 15 for row in result):
        raise ValueError('hard rows must contain exactly 15 negatives')
    return result


def encode(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
    batch_size: int,
) -> torch.Tensor:
    outputs = []
    for offset in range(0, len(texts), batch_size):
        outputs.append(
            pooled_impacts(
                model,
                tokenizer,
                texts[offset:offset + batch_size],
                device=device,
                max_length=max_length,
            ).float()
        )
    return torch.cat(outputs)


@torch.inference_mode()
def audit_broad(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    windows: int,
    encode_batch_size: int,
    query_max_length: int,
    document_max_length: int,
) -> dict[str, Any]:
    largest = max(POOL_SIZES)
    observations = {size: [] for size in POOL_SIZES}
    for window in range(windows):
        start = window * largest
        selected = rows[start:start + largest]
        queries = encode(
            model,
            tokenizer,
            [str(row['query']) for row in selected],
            device=device,
            max_length=query_max_length,
            batch_size=encode_batch_size,
        )
        documents = encode(
            model,
            tokenizer,
            [str(row['positive_text']) for row in selected],
            device=device,
            max_length=document_max_length,
            batch_size=encode_batch_size,
        )
        for size in POOL_SIZES:
            scores = queries[:size] @ documents[:size].T
            labels = torch.arange(size, device=device)
            observations[size].append(ranking_observations(scores, labels))
        del queries, documents
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return {
        str(size): summarize_observations(observations[size])
        for size in POOL_SIZES
    }


@torch.inference_mode()
def audit_hard(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    row_batch_size: int,
    encode_batch_size: int,
    query_max_length: int,
    document_max_length: int,
) -> dict[str, Any]:
    observations = []
    near_positive = []
    pairwise = []
    for offset in range(0, len(rows), row_batch_size):
        batch = rows[offset:offset + row_batch_size]
        queries = encode(
            model,
            tokenizer,
            [str(row['query']) for row in batch],
            device=device,
            max_length=query_max_length,
            batch_size=encode_batch_size,
        )
        document_texts = []
        for row in batch:
            document_texts.append(str(row['positive_text']))
            document_texts.extend(str(text) for text in row['negative_texts'])
        documents = encode(
            model,
            tokenizer,
            document_texts,
            device=device,
            max_length=document_max_length,
            batch_size=encode_batch_size,
        ).reshape(len(batch), 16, -1)
        scores = torch.einsum('bv,bcv->bc', queries, documents)
        labels = torch.zeros(len(batch), dtype=torch.long, device=device)
        observed = ranking_observations(scores, labels)
        observations.append(observed)
        positive = scores[:, :1]
        negatives = scores[:, 1:]
        pairwise.append((positive > negatives).float().flatten().cpu())
        near_positive.append(
            (negatives >= (0.95 * positive)).any(dim=1).float().cpu()
        )
        del queries, documents, scores
    result = summarize_observations(observations)
    result['pairwise_accuracy'] = float(torch.cat(pairwise).mean())
    result['rows_with_negative_at_95pct_positive'] = float(
        torch.cat(near_positive).mean()
    )
    return result


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1700 Contrastive Signal Observability',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '## Broad Weak Pairs',
        '',
        '| Negative pool | Queries | InfoNCE | Top1 | MRR | Margin p10 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for size in POOL_SIZES:
        metric = payload['broad'][str(size)]
        lines.append(
            f"| {size} | {metric['queries']} | "
            f"{metric['infonce']:.6f} | "
            f"{metric['positive_top1']:.6f} | "
            f"{metric['positive_mrr']:.6f} | "
            f"{metric['margin']['p10']:.6f} |"
        )
    hard = payload['hard']
    lines.extend(
        [
            '',
            '## RLHN 1+15',
            '',
            f"- rows: `{hard['queries']}`",
            f"- InfoNCE: `{hard['infonce']:.6f}`",
            f"- positive top1: `{hard['positive_top1']:.6f}`",
            f"- positive MRR: `{hard['positive_mrr']:.6f}`",
            f"- pairwise accuracy: `{hard['pairwise_accuracy']:.6f}`",
            f"- rows with a negative at >=95% of positive score: "
            f"`{hard['rows_with_negative_at_95pct_positive']:.6f}`",
            f"- margin p10: `{hard['margin']['p10']:.6f}`",
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.broad_windows != 4 or args.hard_rows != 1024:
        raise ValueError('M1700 signal audit is locked to 4 windows and 1024')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    tokenizer, model = load_model(args.model_path, device)
    model.eval()
    broad_rows = load_broad_rows(
        args.broad_data,
        args.broad_windows * max(POOL_SIZES),
    )
    hard_rows = load_hard_rows(args.hard_data, args.hard_rows)
    broad = audit_broad(
        model,
        tokenizer,
        broad_rows,
        device=device,
        windows=args.broad_windows,
        encode_batch_size=args.encode_batch_size,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
    )
    hard = audit_hard(
        model,
        tokenizer,
        hard_rows,
        device=device,
        row_batch_size=args.hard_row_batch_size,
        encode_batch_size=args.encode_batch_size,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
    )
    gate = signal_decision(broad['2048'], hard)
    payload = {
        'schema': SCHEMA,
        'decision': gate['decision'],
        'config': {
            **vars(args),
            'broad_data': source_signature(args.broad_data),
            'hard_data': source_signature(args.hard_data),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
            'pool_sizes': POOL_SIZES,
        },
        'broad': broad,
        'hard': hard,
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
    print(payload['decision'])


if __name__ == '__main__':
    main()
