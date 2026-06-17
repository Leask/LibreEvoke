#!/usr/bin/env python3

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    TopKTokenSAE,
    jsonable_config,
    load_hf_model,
    log,
    resolve_device,
    train_sae,
)
from research_sae_m1040_atom_posting_utility import (
    batch_idf,
    batch_vectors,
    evaluate_rows,
    normalize_tf,
    posting_scores,
)
from research_sae_m1050_broad_atom_posting_terms import (
    aggregate_rows,
    collect_seed_tokens,
    prepare_dataset,
)
from research_sae_m1030_direct_posting_objective import hidden_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1060: train reusable atom posting terms with a df reuse band.'
        ),
    )
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--eval-dataset', action='append', default=[])
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--checkpoint-path', type=Path)
    parser.add_argument(
        '--model-id',
        default='perplexity-ai/pplx-embed-v1-0.6B',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1060)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--hidden-batch-size', type=int, default=16)
    parser.add_argument('--latent-dims', type=int, default=4096)
    parser.add_argument('--token-active-k', type=int, default=8)
    parser.add_argument('--doc-post-active-k', type=int, default=96)
    parser.add_argument('--query-post-active-k', type=int, default=80)
    parser.add_argument('--pretrain-max-tokens', type=int, default=2048)
    parser.add_argument('--pretrain-epochs', type=int, default=0)
    parser.add_argument('--rank-epochs', type=int, default=8)
    parser.add_argument('--rank-batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--margin', type=float, default=0.08)
    parser.add_argument('--activation-l1', type=float, default=1.0e-5)
    parser.add_argument('--fanout-penalty', type=float, default=0.035)
    parser.add_argument('--query-fanout-penalty', type=float, default=0.01)
    parser.add_argument('--positive-coverage-weight', type=float, default=0.07)
    parser.add_argument('--negative-overlap-weight', type=float, default=0.02)
    parser.add_argument('--background-docs-per-dataset', type=int, default=512)
    parser.add_argument('--background-per-batch', type=int, default=32)
    parser.add_argument('--background-overlap-weight', type=float, default=0.05)
    parser.add_argument('--reuse-min-df', type=float, default=0.04)
    parser.add_argument('--reuse-max-df', type=float, default=0.28)
    parser.add_argument('--reuse-band-weight', type=float, default=0.10)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=300)
    parser.add_argument('--max-pairs-per-dataset', type=int, default=2400)
    parser.add_argument('--positives-per-query', type=int, default=4)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def key(dataset: str, row_id: str) -> str:
    return f'{dataset}::{row_id}'


def average(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def train_reusable_posting(
    sae: TopKTokenSAE,
    *,
    pairs: Sequence[tuple[str, str, str]],
    query_hidden: Mapping[str, torch.Tensor],
    doc_hidden: Mapping[str, torch.Tensor],
    background_hidden: Sequence[torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    optimizer = torch.optim.AdamW(sae.parameters(), lr=args.learning_rate)
    history: dict[str, float] = {}
    for epoch in range(args.rank_epochs):
        rng = random.Random(args.seed + epoch)
        random_pairs = list(pairs)
        rng.shuffle(random_pairs)
        losses: list[float] = []
        rank_losses: list[float] = []
        reuse_losses: list[float] = []
        fanout_losses: list[float] = []
        coverage_losses: list[float] = []
        background_losses: list[float] = []
        for start in range(0, len(random_pairs), args.rank_batch_size):
            batch = random_pairs[start:start + args.rank_batch_size]
            q_rows = [query_hidden[query_id] for query_id, _pos, _neg in batch]
            p_rows = [doc_hidden[pos_id] for _query, pos_id, _neg in batch]
            n_rows = [doc_hidden[neg_id] for _query, _pos, neg_id in batch]
            q_vec = batch_vectors(sae, q_rows, device=device)
            p_vec = batch_vectors(sae, p_rows, device=device)
            n_vec = batch_vectors(sae, n_rows, device=device)
            bg_vec = None
            if background_hidden and args.background_per_batch > 0:
                count = min(args.background_per_batch, len(background_hidden))
                bg_rows = rng.sample(list(background_hidden), count)
                bg_vec = batch_vectors(sae, bg_rows, device=device)
                doc_vec = torch.cat([p_vec, n_vec, bg_vec], dim=0)
            else:
                doc_vec = torch.cat([p_vec, n_vec], dim=0)
            idf = batch_idf(doc_vec)
            pos_scores = posting_scores(q_vec, p_vec, idf)
            neg_scores = posting_scores(q_vec, n_vec, idf)
            rank_loss = F.softplus(
                args.margin - pos_scores + neg_scores,
            ).mean()

            q_tf = normalize_tf(q_vec)
            p_tf = normalize_tf(p_vec)
            n_tf = normalize_tf(n_vec)
            positive_mass = (torch.minimum(q_tf, p_tf) * idf).sum(dim=1)
            query_mass = (q_tf * idf).sum(dim=1).clamp_min(1.0e-6)
            coverage_loss = (1.0 - positive_mass / query_mass).mean()
            negative_loss = (torch.minimum(q_tf, n_tf) * idf).sum(dim=1).mean()
            if bg_vec is not None:
                bg_tf = normalize_tf(bg_vec)
                background_loss = (
                    q_tf.unsqueeze(1)
                    * bg_tf.unsqueeze(0)
                    * idf.view(1, 1, -1)
                ).sum(dim=2).mean()
            else:
                background_loss = torch.zeros((), device=device)

            doc_prob = (doc_vec > 0.0).float().mean(dim=0)
            query_prob = (q_vec > 0.0).float().mean(dim=0)
            fanout_loss = (doc_prob.square() * (query_prob + 0.25)).sum()
            query_fanout = query_prob.square().sum()

            # Penalize atoms selected by queries if they are too narrow or too
            # broad in the document/background batch. This targets reusable
            # posting terms, not memorized query-specific atoms.
            low = F.relu(args.reuse_min_df - doc_prob).square()
            high = F.relu(doc_prob - args.reuse_max_df).square()
            reuse_loss = (query_prob * (low + high)).sum()

            l1_loss = (
                q_vec.mean() + p_vec.mean() + n_vec.mean()
            ) * args.activation_l1
            loss = (
                rank_loss
                + args.positive_coverage_weight * coverage_loss
                + args.negative_overlap_weight * negative_loss
                + args.background_overlap_weight * background_loss
                + args.fanout_penalty * fanout_loss
                + args.query_fanout_penalty * query_fanout
                + args.reuse_band_weight * reuse_loss
                + l1_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            rank_losses.append(float(rank_loss.detach().cpu()))
            reuse_losses.append(float(reuse_loss.detach().cpu()))
            fanout_losses.append(float(fanout_loss.detach().cpu()))
            coverage_losses.append(float(coverage_loss.detach().cpu()))
            background_losses.append(float(background_loss.detach().cpu()))
        history = {
            'loss': average(losses),
            'rank_loss': average(rank_losses),
            'reuse_loss': average(reuse_losses),
            'fanout_loss': average(fanout_losses),
            'coverage_loss': average(coverage_losses),
            'background_loss': average(background_losses),
        }
        log(
            'reuse epoch '
            f'{epoch + 1}/{args.rank_epochs} '
            f"loss={history['loss']:.6f} "
            f"rank={history['rank_loss']:.6f} "
            f"reuse={history['reuse_loss']:.6f} "
            f"fanout={history['fanout_loss']:.6f}",
        )
    return history


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    datasets = [
        prepare_dataset(dataset, args=args)
        for dataset in args.dataset
    ]
    eval_datasets = set(args.eval_dataset or args.dataset)
    tokenizer, hf_model = load_hf_model(args, device)
    seed_tokens = collect_seed_tokens(
        datasets,
        tokenizer=tokenizer,
        model=hf_model,
        device=device,
        args=args,
    )
    init_args = argparse.Namespace(**vars(args))
    init_args.epochs = args.pretrain_epochs
    init_args.train_batch_size = 1024
    init_args.max_train_tokens = int(seed_tokens.shape[0])
    init_args.usage_entropy_bonus = 0.0
    init_args.head_usage_penalty = 0.02
    sae = train_sae(seed_tokens, args=init_args, device=device, task=None)

    all_pairs: list[tuple[str, str, str]] = []
    query_hidden: dict[str, torch.Tensor] = {}
    doc_hidden: dict[str, torch.Tensor] = {}
    background_hidden: list[torch.Tensor] = []
    for dataset_info in datasets:
        dataset = str(dataset_info['dataset'])
        all_pairs.extend(dataset_info['pairs'])
        q_map = hidden_map(
            dataset_info['train_query_rows'],
            tokenizer=tokenizer,
            model=hf_model,
            device=device,
            batch_size=args.hidden_batch_size,
            max_length=args.max_length,
        )
        for row_id, states in q_map.items():
            query_hidden[key(dataset, row_id)] = states
        d_map = hidden_map(
            dataset_info['needed_doc_rows'],
            tokenizer=tokenizer,
            model=hf_model,
            device=device,
            batch_size=args.hidden_batch_size,
            max_length=args.max_length,
        )
        for row_id, states in d_map.items():
            doc_hidden[key(dataset, row_id)] = states
        bg_map = hidden_map(
            dataset_info['background_rows'],
            tokenizer=tokenizer,
            model=hf_model,
            device=device,
            batch_size=args.hidden_batch_size,
            max_length=args.max_length,
        )
        background_hidden.extend(bg_map.values())
    random.Random(args.seed).shuffle(all_pairs)
    log(
        f'reusable training pairs={len(all_pairs)} '
        f'query_hidden={len(query_hidden)} doc_hidden={len(doc_hidden)} '
        f'background_hidden={len(background_hidden)}',
    )
    train_history = train_reusable_posting(
        sae,
        pairs=all_pairs,
        query_hidden=query_hidden,
        doc_hidden=doc_hidden,
        background_hidden=background_hidden,
        args=args,
        device=device,
    )
    if args.checkpoint_path is not None:
        args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                'state_dict': sae.state_dict(),
                'input_dim': sae.input_dim,
                'latent_dims': sae.latent_dims,
                'active_k': sae.active_k,
                'config': jsonable_config(args),
                'train_history': train_history,
            },
            args.checkpoint_path,
        )
        log(f'wrote checkpoint {args.checkpoint_path}')
    dataset_results: dict[str, Any] = {}
    for dataset_info in datasets:
        dataset = str(dataset_info['dataset'])
        if dataset not in eval_datasets:
            continue
        log(f'evaluating {dataset}')
        result = evaluate_rows(
            args=args,
            sae=sae,
            tokenizer=tokenizer,
            hf_model=hf_model,
            device=device,
            doc_rows=dataset_info['doc_rows'],
            query_rows=dataset_info['query_rows'],
            qrels=dataset_info['qrels'],
            train_ids=dataset_info['train_ids'],
            heldout_ids=dataset_info['heldout_ids'],
        )
        result.update({
            'docs': len(dataset_info['doc_rows']),
            'queries': len(dataset_info['query_rows']),
            'train_queries': len(dataset_info['train_ids']),
            'heldout_queries': len(dataset_info['heldout_ids']),
            'training_pairs': sum(
                1 for query_id, _pos, _neg in dataset_info['pairs']
                if query_id.startswith(f'{dataset}::')
            ),
        })
        dataset_results[dataset] = result
        partial_path = args.output_json.with_name(
            f'{args.output_json.stem}_{dataset}.partial.json',
        )
        write_json(
            partial_path,
            {
                'config': jsonable_config(args),
                'train_history': train_history,
                'dataset': dataset,
                'result': result,
            },
        )
        log(f'wrote partial {partial_path}')
    payload = {
        'config': jsonable_config(args),
        'datasets': list(args.dataset),
        'eval_datasets': sorted(eval_datasets),
        'train_history': train_history,
        'dataset_results': dataset_results,
        'aggregate_rows': aggregate_rows(dataset_results),
    }
    write_json(args.output_json, payload)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

