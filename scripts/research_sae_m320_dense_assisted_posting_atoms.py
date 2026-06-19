#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    TopKTokenSAE,
    init_clearml,
    jsonable_config,
    load_hf_model,
    log,
    normalize_rows,
    resolve_device,
    train_sae,
)
from research_sae_m1030_direct_posting_objective import hidden_map
from research_sae_m1040_atom_posting_utility import (
    batch_idf,
    evaluate_rows,
    normalize_tf,
    posting_scores,
)
from research_sae_m1050_broad_atom_posting_terms import (
    aggregate_rows,
    collect_seed_tokens,
    key,
    prepare_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M320: train posting-native atoms with qrel/BM25 retrieval loss '
            'and dense teacher retention as auxiliary supervision.'
        ),
    )
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--checkpoint-path', type=Path)
    parser.add_argument(
        '--model-id',
        default='perplexity-ai/pplx-embed-v1-0.6B',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=320)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--hidden-batch-size', type=int, default=16)
    parser.add_argument('--latent-dims', type=int, default=4096)
    parser.add_argument('--token-active-k', type=int, default=8)
    parser.add_argument('--doc-post-active-k', type=int, default=96)
    parser.add_argument('--query-post-active-k', type=int, default=80)
    parser.add_argument('--pretrain-max-tokens', type=int, default=4096)
    parser.add_argument('--pretrain-epochs', type=int, default=0)
    parser.add_argument('--rank-epochs', type=int, default=6)
    parser.add_argument('--rank-batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=7.0e-4)
    parser.add_argument('--margin', type=float, default=0.08)
    parser.add_argument('--posting-rank-weight', type=float, default=1.0)
    parser.add_argument(
        '--dense-teacher-mode',
        choices=('pairwise', 'admission'),
        default='pairwise',
        help=(
            'pairwise keeps the M320.0 dense score-margin teacher. '
            'admission uses dense only to weight positive atom coverage.'
        ),
    )
    parser.add_argument('--dense-teacher-weight', type=float, default=0.35)
    parser.add_argument('--dense-teacher-margin-scale', type=float, default=0.35)
    parser.add_argument('--dense-teacher-min-gap', type=float, default=0.02)
    parser.add_argument(
        '--bm25-hard-negative-prior',
        type=float,
        default=0.0,
        help=(
            'Extra score margin assigned to BM25 hard negatives. A positive '
            'value makes atom score learn to overcome lexical false positives.'
        ),
    )
    parser.add_argument('--activation-l1', type=float, default=1.0e-5)
    parser.add_argument('--fanout-penalty', type=float, default=0.04)
    parser.add_argument('--query-fanout-penalty', type=float, default=0.01)
    parser.add_argument(
        '--max-batch-df-ratio',
        type=float,
        default=1.0,
        help=(
            'Soft batch-level document-frequency cap for active atoms. Values '
            'below 1.0 penalize atoms that appear in too many positive, '
            'negative, and background documents in a training batch.'
        ),
    )
    parser.add_argument(
        '--df-overflow-weight',
        type=float,
        default=0.0,
        help='Loss weight for the soft batch document-frequency cap.',
    )
    parser.add_argument('--positive-coverage-weight', type=float, default=0.06)
    parser.add_argument('--negative-overlap-weight', type=float, default=0.015)
    parser.add_argument('--bm25-complement-weight', type=float, default=0.05)
    parser.add_argument('--background-docs-per-dataset', type=int, default=512)
    parser.add_argument('--background-per-batch', type=int, default=32)
    parser.add_argument('--background-overlap-weight', type=float, default=0.05)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=300)
    parser.add_argument('--max-pairs-per-dataset', type=int, default=2000)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--clearml-project', default='')
    parser.add_argument(
        '--clearml-task-name',
        default='m320-dense-assisted-posting-atoms',
    )
    return parser.parse_args()


def average(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def dense_embedding(states: torch.Tensor) -> torch.Tensor:
    return F.normalize(states.float().mean(dim=0), p=2, dim=0)


def dense_scores(
    query_rows: Sequence[torch.Tensor],
    positive_rows: Sequence[torch.Tensor],
    negative_rows: Sequence[torch.Tensor],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query = torch.stack([dense_embedding(row) for row in query_rows]).to(device)
    positive = torch.stack([
        dense_embedding(row) for row in positive_rows
    ]).to(device)
    negative = torch.stack([
        dense_embedding(row) for row in negative_rows
    ]).to(device)
    pos_scores = (query * positive).sum(dim=1)
    neg_scores = (query * negative).sum(dim=1)
    return pos_scores, neg_scores, pos_scores - neg_scores


def teacher_margin(
    dense_gap: torch.Tensor,
    *,
    min_gap: float,
    margin_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    active = (dense_gap.detach() > min_gap).float()
    margin = dense_gap.detach().clamp_min(0.0) * margin_scale
    return margin, active


def active_average(values: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    return (values * active).sum() / active.sum().clamp_min(1.0)


def clip_dense_vector(vector: torch.Tensor, *, active_k: int) -> torch.Tensor:
    if active_k <= 0 or active_k >= int(vector.numel()):
        return vector
    values, indices = torch.topk(vector, k=active_k)
    clipped = vector.new_zeros(vector.shape)
    return clipped.scatter(0, indices, values)


def pooled_posting_vector(
    sae: TopKTokenSAE,
    states: torch.Tensor,
    *,
    device: torch.device,
    active_k: int,
) -> torch.Tensor:
    # Match export/evaluation semantics during training. Without this, the
    # ranking loss sees all token atoms while the actual posting payload is
    # clipped later, which encourages broad high-DF atoms and unstable fusion.
    sparse = sae.encode_topk(states.to(device))
    return clip_dense_vector(sparse.sum(dim=0), active_k=active_k)


def batch_posting_vectors(
    sae: TopKTokenSAE,
    rows: Sequence[torch.Tensor],
    *,
    device: torch.device,
    active_k: int,
) -> torch.Tensor:
    return torch.stack([
        pooled_posting_vector(
            sae,
            states,
            device=device,
            active_k=active_k,
        )
        for states in rows
    ])


def train_dense_assisted_posting_atoms(
    sae: TopKTokenSAE,
    *,
    pairs: Sequence[tuple[str, str, str]],
    query_hidden: Mapping[str, torch.Tensor],
    doc_hidden: Mapping[str, torch.Tensor],
    background_hidden: Sequence[torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    task: Any | None,
) -> dict[str, float]:
    optimizer = torch.optim.AdamW(sae.parameters(), lr=args.learning_rate)
    history: dict[str, float] = {}
    for epoch in range(args.rank_epochs):
        losses: list[float] = []
        rank_losses: list[float] = []
        dense_losses: list[float] = []
        dense_active_rates: list[float] = []
        dense_gaps: list[float] = []
        fanout_losses: list[float] = []
        coverage_losses: list[float] = []
        complement_losses: list[float] = []
        background_losses: list[float] = []
        df_overflow_losses: list[float] = []
        random_pairs = list(pairs)
        rng = random.Random(args.seed + epoch)
        rng.shuffle(random_pairs)
        for start in range(0, len(random_pairs), args.rank_batch_size):
            batch = random_pairs[start:start + args.rank_batch_size]
            q_rows = [query_hidden[query_id] for query_id, _pos, _neg in batch]
            p_rows = [doc_hidden[pos_id] for _query, pos_id, _neg in batch]
            n_rows = [doc_hidden[neg_id] for _query, _pos, neg_id in batch]
            q_vec = batch_posting_vectors(
                sae,
                q_rows,
                device=device,
                active_k=args.query_post_active_k,
            )
            p_vec = batch_posting_vectors(
                sae,
                p_rows,
                device=device,
                active_k=args.doc_post_active_k,
            )
            n_vec = batch_posting_vectors(
                sae,
                n_rows,
                device=device,
                active_k=args.doc_post_active_k,
            )
            if background_hidden and args.background_per_batch > 0:
                count = min(args.background_per_batch, len(background_hidden))
                bg_rows = rng.sample(list(background_hidden), count)
                bg_vec = batch_posting_vectors(
                    sae,
                    bg_rows,
                    device=device,
                    active_k=args.doc_post_active_k,
                )
                doc_vec = torch.cat([p_vec, n_vec, bg_vec], dim=0)
            else:
                bg_vec = None
                doc_vec = torch.cat([p_vec, n_vec], dim=0)

            idf = batch_idf(doc_vec)
            pos_scores = posting_scores(q_vec, p_vec, idf)
            neg_scores = posting_scores(q_vec, n_vec, idf)
            atom_gap = pos_scores - neg_scores
            final_gap = atom_gap - args.bm25_hard_negative_prior
            rank_loss = F.softplus(args.margin - final_gap).mean()

            dense_pos, dense_neg, dense_gap = dense_scores(
                q_rows,
                p_rows,
                n_rows,
                device=device,
            )
            _ = dense_pos, dense_neg
            target_margin, teacher_active = teacher_margin(
                dense_gap,
                min_gap=args.dense_teacher_min_gap,
                margin_scale=args.dense_teacher_margin_scale,
            )

            q_tf = normalize_tf(q_vec)
            p_tf = normalize_tf(p_vec)
            n_tf = normalize_tf(n_vec)
            positive_mass = (torch.minimum(q_tf, p_tf) * idf).sum(dim=1)
            query_mass = (q_tf * idf).sum(dim=1).clamp_min(1.0e-6)
            coverage_terms = 1.0 - positive_mass / query_mass
            coverage_loss = coverage_terms.mean()
            negative_overlap = (torch.minimum(q_tf, n_tf) * idf).sum(dim=1)
            complement_loss = (
                negative_overlap * teacher_active
            ).sum() / teacher_active.sum().clamp_min(1.0)
            negative_loss = negative_overlap.mean()
            if args.dense_teacher_mode == 'pairwise':
                teacher_terms = F.softplus(target_margin - atom_gap)
                dense_loss = active_average(teacher_terms, teacher_active)
            else:
                # Dense is a semantic admission teacher here: it strengthens
                # positive atom coverage only when dense clearly prefers the
                # qrel-positive over the BM25 hard negative. It does not impose
                # dense score order directly on final posting scores.
                dense_loss = active_average(coverage_terms, teacher_active)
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
            if args.max_batch_df_ratio < 1.0:
                df_overflow_loss = (
                    F.relu(doc_prob - args.max_batch_df_ratio).square().sum()
                )
            else:
                df_overflow_loss = torch.zeros((), device=device)
            l1_loss = (
                q_vec.mean() + p_vec.mean() + n_vec.mean()
            ) * args.activation_l1
            loss = (
                args.posting_rank_weight * rank_loss
                + args.dense_teacher_weight * dense_loss
                + args.positive_coverage_weight * coverage_loss
                + args.negative_overlap_weight * negative_loss
                + args.bm25_complement_weight * complement_loss
                + args.background_overlap_weight * background_loss
                + args.fanout_penalty * fanout_loss
                + args.query_fanout_penalty * query_fanout
                + args.df_overflow_weight * df_overflow_loss
                + l1_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            rank_losses.append(float(rank_loss.detach().cpu()))
            dense_losses.append(float(dense_loss.detach().cpu()))
            dense_active_rates.append(float(teacher_active.mean().cpu()))
            dense_gaps.append(float(dense_gap.mean().detach().cpu()))
            fanout_losses.append(float(fanout_loss.detach().cpu()))
            coverage_losses.append(float(coverage_loss.detach().cpu()))
            complement_losses.append(float(complement_loss.detach().cpu()))
            background_losses.append(float(background_loss.detach().cpu()))
            df_overflow_losses.append(float(df_overflow_loss.detach().cpu()))
        history = {
            'loss': average(losses),
            'rank_loss': average(rank_losses),
            'dense_teacher_loss': average(dense_losses),
            'dense_teacher_active_rate': average(dense_active_rates),
            'dense_teacher_gap': average(dense_gaps),
            'fanout_loss': average(fanout_losses),
            'coverage_loss': average(coverage_losses),
            'bm25_complement_loss': average(complement_losses),
            'background_loss': average(background_losses),
            'df_overflow_loss': average(df_overflow_losses),
        }
        log(
            'm320 epoch '
            f'{epoch + 1}/{args.rank_epochs} '
            f"loss={history['loss']:.6f} "
            f"rank={history['rank_loss']:.6f} "
            f"dense={history['dense_teacher_loss']:.6f} "
            f"fanout={history['fanout_loss']:.6f} "
            f"coverage={history['coverage_loss']:.6f} "
            f"df_overflow={history['df_overflow_loss']:.6f}",
        )
        if task is not None:
            logger = task.get_logger()
            for key_name, value in history.items():
                logger.report_scalar(
                    'm320_train',
                    key_name,
                    value=value,
                    iteration=epoch + 1,
                )
    return history


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    task = init_clearml(args)
    device = resolve_device(args.device)
    datasets = [
        prepare_dataset(dataset, args=args)
        for dataset in args.dataset
    ]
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
    sae = train_sae(seed_tokens, args=init_args, device=device, task=task)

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
        f'm320 pairs={len(all_pairs)} query_hidden={len(query_hidden)} '
        f'doc_hidden={len(doc_hidden)} background_hidden={len(background_hidden)}',
    )
    train_history = train_dense_assisted_posting_atoms(
        sae,
        pairs=all_pairs,
        query_hidden=query_hidden,
        doc_hidden=doc_hidden,
        background_hidden=background_hidden,
        args=args,
        device=device,
        task=task,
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
        'train_history': train_history,
        'dataset_results': dataset_results,
        'aggregate_rows': aggregate_rows(dataset_results),
    }
    write_json(args.output_json, payload)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
