#!/usr/bin/env python3
"""Audit query-key action budgets for a locked M1610B token source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from train_m1600_balanced_discrete_posting import resolve_device
from train_m1610_contextual_token_source import (
    ContextualTokenRouter,
    TokenPool,
    evaluate_routes,
    load_dense_pool,
    parse_read_ratios,
    route_tokens,
)


SCHEMA = 'm1610_token_query_budget_audit_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense-cache-dir', type=Path, required=True)
    parser.add_argument('--token-cache-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--query-topks', default='2,4,8,16,32,64')
    parser.add_argument('--document-topk', type=int, default=2)
    parser.add_argument('--read-ratios', default='0.075,0.15')
    return parser.parse_args()


def parse_topks(raw: str) -> tuple[int, ...]:
    values = tuple(int(value.strip()) for value in raw.split(',') if value)
    if not values or any(value <= 0 for value in values):
        raise ValueError('query top-k values must be positive')
    return values


def load_tokens(path: Path) -> TokenPool:
    data = np.load(path, allow_pickle=False)
    return TokenPool(
        query_states=data['query_states'],
        query_mask=data['query_mask'],
        query_token_ids=data['query_token_ids'],
        document_states=data['document_states'],
        document_mask=data['document_mask'],
        document_token_ids=data['document_token_ids'],
    )


def load_model(
    path: Path,
    *,
    device: torch.device,
) -> ContextualTokenRouter:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    config = payload['config']
    model = ContextualTokenRouter(
        int(payload['dimension']),
        keys=int(config['keys']),
        logit_scale=float(config['logit_scale']),
    ).to(device)
    model.load_state_dict(payload['model'])
    model.eval()
    return model


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1610B Query-Key Budget Audit',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| qTopK | Cap | O@10 | O@100 | O@256 | Reads | Query keys |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for topk, rows in summary['policies'].items():
        for ratio, row in rows.items():
            lines.append(
                f'| {topk} | {ratio}x | '
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{row['posting_read_ratio']:.6f}x | "
                f"{row['query_keys_mean']:.2f} |"
            )
    lines.extend(
        [
            '',
            '## Gate',
            '',
            '```json',
            json.dumps(summary['gate'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    topks = parse_topks(args.query_topks)
    ratios = parse_read_ratios(args.read_ratios)
    device = resolve_device(args.device)
    dense = load_dense_pool(args.dense_cache_dir / 'validation.npz')
    tokens = load_tokens(args.token_cache_dir / 'validation.npz')
    model = load_model(args.checkpoint, device=device)
    document_routes = route_tokens(
        model,
        tokens.document_states,
        tokens.document_mask,
        topk=args.document_topk,
        device=device,
    )
    policies = {}
    for topk in topks:
        query_routes = route_tokens(
            model,
            tokens.query_states,
            tokens.query_mask,
            topk=topk,
            device=device,
        )
        policies[str(topk)] = evaluate_routes(
            dense,
            query_routes,
            document_routes,
            key_count=model.keys,
            read_ratios=ratios,
        )
    passing = []
    for topk, rows in policies.items():
        target = rows[f'{max(ratios):.3f}']
        if (
            target['dense_overlap_at_100'] >= 0.95
            and target['dense_overlap_at_256'] >= 0.90
            and target['posting_read_ratio'] <= max(ratios)
        ):
            passing.append(int(topk))
    gate = {
        'deterministic_dense_equivalence': bool(passing),
        'passing_query_topks': passing,
        'max_read_ratio': max(ratios),
    }
    decision = (
        'authorize_high-budget_router_training'
        if passing
        else 'stop_contextual_token_query_expansion'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'query_topks': topks,
            'document_topk': args.document_topk,
            'read_ratios': ratios,
            'checkpoint': str(args.checkpoint),
        },
        'policies': policies,
        'gate': gate,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    print(json.dumps({'decision': decision, 'gate': gate}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
