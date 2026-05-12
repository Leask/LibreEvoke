#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from research_sae_block_max_sql_sidecar import build_artifact
from research_sae_common import (
    load_embedding_records,
    load_latent_records,
    write_json,
)


DEFAULT_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Estimate packed SAE micro-block generation size.',
    )
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument('--query-active-dims', type=int, default=0)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--layout', default='sae_tree')
    parser.add_argument('--micro-block-size', type=int, default=2)
    parser.add_argument('--signature-dims', type=int, default=4)
    parser.add_argument('--simhash-bits', type=int, default=16)
    parser.add_argument('--tree-min-balance', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def estimate_current_blockmax_bytes(
    *,
    docs: int,
    blocks: int,
    dimensions: int,
    block_entries: int,
    postings: int,
) -> int:
    return (
        32
        + docs * 12
        + blocks * 12
        + dimensions * 20
        + block_entries * 24
        + postings * 24
    )


def estimate_wand_posting_bytes(
    *,
    docs: int,
    dimensions: int,
    postings: int,
) -> int:
    return 32 + docs * 8 + dimensions * 16 + postings * 8


def estimate_packed_microblock_bytes(
    *,
    docs: int,
    dimensions: int,
    block_entries: int,
    postings: int,
) -> int:
    # Fixed-size estimate for an exact prototype:
    # - doc table keeps TID/tie metadata outside pruning entries;
    # - dimension directory stores range/count/max metadata;
    # - each micro-block entry stores block delta + doc mask + count in 4 bytes;
    # - exact float32 impact is stored once per posting.
    return 32 + docs * 12 + dimensions * 16 + block_entries * 4 + postings * 4


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.work_dir / dataset
    latent_dir = dataset_dir / f'sae_{args.latent_dims}_{args.active_dims}'
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(latent_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_dir / 'query_latents.jsonl')
    artifact = build_artifact(
        run_id=f'packed-{dataset}',
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        score_mode=args.score_mode,
        layout_name=args.layout,
        block_size=args.micro_block_size,
        query_active_dims=args.query_active_dims,
        sae_query_max_df_ratio=args.sae_query_max_df_ratio,
        signature_dims=args.signature_dims,
        simhash_bits=args.simhash_bits,
        tree_min_balance=args.tree_min_balance,
        seed=args.seed,
        top_k=args.top_k,
    )
    docs = artifact.stats['documents']
    blocks = artifact.stats['blocks']
    dimensions = artifact.stats['dimensions']
    block_entries = artifact.stats['block_entries']
    postings = artifact.stats['postings']
    current = estimate_current_blockmax_bytes(
        docs=docs,
        blocks=blocks,
        dimensions=dimensions,
        block_entries=block_entries,
        postings=postings,
    )
    wand = estimate_wand_posting_bytes(
        docs=docs,
        dimensions=dimensions,
        postings=postings,
    )
    packed = estimate_packed_microblock_bytes(
        docs=docs,
        dimensions=dimensions,
        block_entries=block_entries,
        postings=postings,
    )
    return {
        'dataset': dataset,
        'layout': args.layout,
        'micro_block_size': args.micro_block_size,
        'stats': artifact.stats,
        'bytes': {
            'current_blockmax_estimate': current,
            'wand_postings_estimate': wand,
            'packed_microblock_estimate': packed,
            'packed_vs_current_ratio': packed / current if current else 0.0,
            'packed_vs_wand_ratio': packed / wand if wand else 0.0,
        },
        'bytes_per_posting': {
            'current_blockmax': current / postings if postings else 0.0,
            'wand_postings': wand / postings if postings else 0.0,
            'packed_microblock': packed / postings if postings else 0.0,
        },
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Packed Micro-Block Size Estimate',
        '',
        'This estimates a compact exact micro-block generation. The pruning '
        'unit is a fixed-size micro-block, but postings are encoded inline '
        'with a small doc mask instead of storing a full posting row per doc.',
        '',
        '| Dataset | Blocks | Entries | Postings | Current bytes | '
        'Packed bytes | WAND bytes | Packed/current |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        stats = result['stats']
        sizes = result['bytes']
        lines.append(
            f"| `{dataset}` | {stats['blocks']} | "
            f"{stats['block_entries']} | {stats['postings']} | "
            f"{sizes['current_blockmax_estimate']} | "
            f"{sizes['packed_microblock_estimate']} | "
            f"{sizes['wand_postings_estimate']} | "
            f"{sizes['packed_vs_current_ratio']:.3f} |"
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.micro_block_size <= 0:
        raise ValueError('--micro-block-size must be positive.')
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'work_dir': str(args.work_dir),
            'datasets': args.datasets,
            'latent_dims': args.latent_dims,
            'active_dims': args.active_dims,
            'query_active_dims': args.query_active_dims,
            'sae_query_max_df_ratio': args.sae_query_max_df_ratio,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'layout': args.layout,
            'micro_block_size': args.micro_block_size,
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] estimating packed micro-block generation', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        write_json(args.output_dir / 'packed_microblock_estimate.json', payload)
        render_markdown(payload, args.output_dir / 'packed_microblock_estimate.md')
    payload['elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'packed_microblock_estimate.json', payload)
    render_markdown(payload, args.output_dir / 'packed_microblock_estimate.md')
    print(f'wrote packed micro-block estimate -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
