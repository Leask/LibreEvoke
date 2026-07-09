#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    TopKTokenSAE,
    atom_bm25_rankings,
    build_atom_index,
    build_lexical_index,
    df_diagnostics,
    evaluate,
    hidden_state_batches,
    jsonable_config,
    lexical_rankings,
    load_hf_model,
    load_qrels,
    load_rows,
    log,
    normalize_rows,
    pool_text_atoms,
    resolve_device,
    text_of,
    train_sae,
    unified_rankings,
)
from research_sae_m1030_direct_posting_objective import (
    build_pair_rows,
    hidden_map,
    row_by_id,
    split_query_ids,
    subset_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1040 smoke: train token-hidden SAE atoms as posting terms with '
            'batch IDF, fanout penalties, and BM25 hard negatives.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument(
        '--model-id',
        default='perplexity-ai/pplx-embed-v1-0.6B',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1040)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--hidden-batch-size', type=int, default=16)
    parser.add_argument('--latent-dims', type=int, default=4096)
    parser.add_argument('--token-active-k', type=int, default=8)
    parser.add_argument('--doc-post-active-k', type=int, default=96)
    parser.add_argument('--query-post-active-k', type=int, default=80)
    parser.add_argument('--pretrain-max-docs', type=int, default=1000)
    parser.add_argument('--pretrain-max-queries', type=int, default=256)
    parser.add_argument('--pretrain-max-tokens', type=int, default=120000)
    parser.add_argument('--pretrain-epochs', type=int, default=2)
    parser.add_argument('--rank-epochs', type=int, default=3)
    parser.add_argument('--rank-batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--margin', type=float, default=0.08)
    parser.add_argument('--posting-score-gamma', type=float, default=1.0)
    parser.add_argument('--listwise-score-gamma', type=float)
    parser.add_argument('--listwise-rank-weight', type=float, default=0.0)
    parser.add_argument('--listwise-temperature', type=float, default=0.07)
    parser.add_argument('--top-rank-preserve-weight', type=float, default=0.0)
    parser.add_argument('--top-rank-preserve-margin', type=float, default=0.02)
    parser.add_argument('--top-rank-preserve-k', type=int, default=4)
    parser.add_argument('--activation-l1', type=float, default=1.0e-5)
    parser.add_argument('--fanout-penalty', type=float, default=0.04)
    parser.add_argument('--query-fanout-penalty', type=float, default=0.01)
    parser.add_argument('--positive-coverage-weight', type=float, default=0.05)
    parser.add_argument('--negative-overlap-weight', type=float, default=0.02)
    parser.add_argument('--background-docs', type=int, default=0)
    parser.add_argument('--background-per-batch', type=int, default=0)
    parser.add_argument('--background-overlap-weight', type=float, default=0.0)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--ranking-export-dir', type=Path)
    parser.add_argument('--ranking-export-k', type=int, default=1000)
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def pooled_dense(
    sae: TopKTokenSAE,
    states: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    sparse = sae.encode_topk(states.to(device))
    return sparse.sum(dim=0)


def normalize_tf(values: torch.Tensor) -> torch.Tensor:
    values = torch.log1p(F.relu(values))
    norm = values.max(dim=-1, keepdim=True).values.clamp_min(1.0e-6)
    return values / norm


def batch_idf(doc_vectors: torch.Tensor) -> torch.Tensor:
    active = (doc_vectors.detach() > 0.0).float()
    doc_count = float(max(1, doc_vectors.shape[0]))
    df = active.sum(dim=0)
    return torch.log1p((doc_count - df + 0.5) / (df + 0.5))


def posting_scores(
    query_vectors: torch.Tensor,
    doc_vectors: torch.Tensor,
    idf: torch.Tensor,
    *,
    score_gamma: float = 1.0,
) -> torch.Tensor:
    query_tf = normalize_tf(query_vectors)
    doc_tf = normalize_tf(doc_vectors)
    raw = (query_tf * doc_tf * idf.unsqueeze(0)).sum(dim=1)
    query_len = query_tf.sum(dim=1).clamp_min(1.0)
    doc_len = doc_tf.sum(dim=1).clamp_min(1.0)
    scores = raw / torch.sqrt(query_len * doc_len)
    if abs(score_gamma - 1.0) < 1.0e-12:
        return scores
    safe_abs = torch.abs(scores).clamp_min(1.0e-12)
    return torch.sign(scores) * safe_abs.pow(score_gamma)


def posting_score_matrix(
    query_vectors: torch.Tensor,
    doc_vectors: torch.Tensor,
    idf: torch.Tensor,
    *,
    score_gamma: float = 1.0,
) -> torch.Tensor:
    query_tf = normalize_tf(query_vectors)
    doc_tf = normalize_tf(doc_vectors)
    raw = (
        query_tf.unsqueeze(1)
        * doc_tf.unsqueeze(0)
        * idf.view(1, 1, -1)
    ).sum(dim=2)
    query_len = query_tf.sum(dim=1).clamp_min(1.0)
    doc_len = doc_tf.sum(dim=1).clamp_min(1.0)
    scores = raw / torch.sqrt(query_len.unsqueeze(1) * doc_len.unsqueeze(0))
    if abs(score_gamma - 1.0) < 1.0e-12:
        return scores
    safe_abs = torch.abs(scores).clamp_min(1.0e-12)
    return torch.sign(scores) * safe_abs.pow(score_gamma)


def batch_vectors(
    sae: TopKTokenSAE,
    rows: Sequence[torch.Tensor],
    *,
    device: torch.device,
) -> torch.Tensor:
    return torch.stack([
        pooled_dense(sae, states, device=device)
        for states in rows
    ])


def train_posting_utility(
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
        losses: list[float] = []
        rank_losses: list[float] = []
        fanout_losses: list[float] = []
        coverage_losses: list[float] = []
        background_losses: list[float] = []
        listwise_losses: list[float] = []
        top_rank_losses: list[float] = []
        random_pairs = list(pairs)
        rng = random.Random(args.seed + epoch)
        rng.shuffle(random_pairs)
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
            score_gamma = float(getattr(args, 'posting_score_gamma', 1.0))
            pos_scores = posting_scores(
                q_vec,
                p_vec,
                idf,
                score_gamma=score_gamma,
            )
            neg_scores = posting_scores(
                q_vec,
                n_vec,
                idf,
                score_gamma=score_gamma,
            )
            rank_loss = F.softplus(
                args.margin - pos_scores + neg_scores,
            ).mean()
            listwise_weight = float(getattr(args, 'listwise_rank_weight', 0.0))
            top_rank_weight = float(
                getattr(args, 'top_rank_preserve_weight', 0.0),
            )
            if top_rank_weight > 0.0:
                score_matrix = posting_score_matrix(
                    q_vec,
                    doc_vec,
                    idf,
                    score_gamma=score_gamma,
                )
            else:
                score_matrix = None
            if listwise_weight > 0.0:
                listwise_gamma = getattr(args, 'listwise_score_gamma', None)
                if listwise_gamma is None:
                    listwise_score_matrix = score_matrix
                    if listwise_score_matrix is None:
                        listwise_score_matrix = posting_score_matrix(
                            q_vec,
                            doc_vec,
                            idf,
                            score_gamma=score_gamma,
                        )
                else:
                    listwise_score_matrix = posting_score_matrix(
                        q_vec,
                        doc_vec,
                        idf,
                        score_gamma=float(listwise_gamma),
                    )
                temperature = max(
                    1.0e-6,
                    float(getattr(args, 'listwise_temperature', 0.07)),
                )
                targets = torch.arange(q_vec.shape[0], device=device)
                listwise_loss = F.cross_entropy(
                    listwise_score_matrix / temperature,
                    targets,
                )
            else:
                listwise_loss = torch.zeros((), device=device)
            if top_rank_weight > 0.0:
                assert score_matrix is not None
                batch_size = q_vec.shape[0]
                preserve_k = max(1, int(getattr(args, 'top_rank_preserve_k', 4)))
                diagonal = torch.arange(batch_size, device=device)
                non_positive_scores = score_matrix.clone()
                non_positive_scores[diagonal, diagonal] = -torch.inf
                top_count = min(preserve_k, non_positive_scores.shape[1] - 1)
                if top_count > 0:
                    hardest_non_positive = torch.topk(
                        non_positive_scores,
                        k=top_count,
                        dim=1,
                    ).values
                    positive_scores = (
                        score_matrix[diagonal, diagonal].unsqueeze(1)
                    )
                    preserve_margin = float(
                        getattr(args, 'top_rank_preserve_margin', 0.02),
                    )
                    top_rank_loss = F.softplus(
                        preserve_margin
                        - positive_scores
                        + hardest_non_positive,
                    ).mean()
                else:
                    top_rank_loss = torch.zeros((), device=device)
            else:
                top_rank_loss = torch.zeros((), device=device)

            q_tf = normalize_tf(q_vec)
            p_tf = normalize_tf(p_vec)
            n_tf = normalize_tf(n_vec)
            positive_mass = (torch.minimum(q_tf, p_tf) * idf).sum(dim=1)
            query_mass = (q_tf * idf).sum(dim=1).clamp_min(1.0e-6)
            coverage_loss = (1.0 - positive_mass / query_mass).mean()
            negative_overlap = (torch.minimum(q_tf, n_tf) * idf).sum(dim=1)
            negative_loss = negative_overlap.mean()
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
            l1_loss = (
                q_vec.mean() + p_vec.mean() + n_vec.mean()
            ) * args.activation_l1
            loss = (
                rank_loss
                + args.positive_coverage_weight * coverage_loss
                + args.negative_overlap_weight * negative_loss
                + listwise_weight * listwise_loss
                + top_rank_weight * top_rank_loss
                + args.background_overlap_weight * background_loss
                + args.fanout_penalty * fanout_loss
                + args.query_fanout_penalty * query_fanout
                + l1_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            rank_losses.append(float(rank_loss.detach().cpu()))
            fanout_losses.append(float(fanout_loss.detach().cpu()))
            coverage_losses.append(float(coverage_loss.detach().cpu()))
            background_losses.append(float(background_loss.detach().cpu()))
            listwise_losses.append(float(listwise_loss.detach().cpu()))
            top_rank_losses.append(float(top_rank_loss.detach().cpu()))
        history = {
            'loss': average(losses),
            'rank_loss': average(rank_losses),
            'listwise_loss': average(listwise_losses),
            'top_rank_loss': average(top_rank_losses),
            'fanout_loss': average(fanout_losses),
            'coverage_loss': average(coverage_losses),
            'background_loss': average(background_losses),
        }
        log(
            'posting epoch '
            f'{epoch + 1}/{args.rank_epochs} '
            f"loss={history['loss']:.6f} "
            f"rank={history['rank_loss']:.6f} "
            f"listwise={history['listwise_loss']:.6f} "
            f"top_rank={history['top_rank_loss']:.6f} "
            f"fanout={history['fanout_loss']:.6f} "
            f"background={history['background_loss']:.6f}",
        )
    return history


def average(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def top_score_items(
    scores: Mapping[int, float],
    *,
    limit: int,
) -> list[tuple[int, float]]:
    items = sorted(
        scores.items(),
        key=lambda item: (float(item[1]), -int(item[0])),
        reverse=True,
    )
    if limit > 0:
        return [(int(index), float(score)) for index, score in items[:limit]]
    return [(int(index), float(score)) for index, score in items]


def rank_map(rankings: Sequence[tuple[str, float]]) -> dict[str, int]:
    return {
        str(doc_id): rank
        for rank, (doc_id, _score) in enumerate(rankings, start=1)
    }


def export_candidate_scores(
    *,
    output_path: Path,
    dataset: str,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, set[str]],
    train_ids: Sequence[str],
    heldout_ids: Sequence[str],
    lexical_rankings_rows: Sequence[Sequence[tuple[str, float]]],
    atom_rankings_rows: Sequence[Sequence[tuple[str, float]]],
    lexical_scores: Sequence[Mapping[int, float]],
    atom_scores: Sequence[Mapping[int, float]],
    limit: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    query_path = output_path.with_name(
        output_path.name.replace('_candidate_scores.jsonl', '_queries.jsonl'),
    )
    with query_path.open('w', encoding='utf-8') as handle:
        for query_id in query_ids:
            if query_id in set(train_ids):
                split = 'train'
            elif query_id in set(heldout_ids):
                split = 'heldout'
            else:
                split = 'other'
            row = {
                'dataset': dataset,
                'query_id': query_id,
                'split': split,
                'relevant_count': len(qrels.get(query_id, set())),
            }
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    train_set = set(train_ids)
    heldout_set = set(heldout_ids)
    with output_path.open('w', encoding='utf-8') as handle:
        for query_index, query_id in enumerate(query_ids):
            lex_items = top_score_items(lexical_scores[query_index], limit=limit)
            atom_items = top_score_items(atom_scores[query_index], limit=limit)
            candidate_indexes = {
                index for index, _score in [*lex_items, *atom_items]
            }
            lex_rank = rank_map(lexical_rankings_rows[query_index])
            atom_rank = rank_map(atom_rankings_rows[query_index])
            lex_score = {
                int(index): float(score)
                for index, score in lexical_scores[query_index].items()
            }
            atom_score = {
                int(index): float(score)
                for index, score in atom_scores[query_index].items()
            }
            if query_id in train_set:
                split = 'train'
            elif query_id in heldout_set:
                split = 'heldout'
            else:
                split = 'other'
            relevant = qrels.get(query_id, set())
            for doc_index in sorted(candidate_indexes):
                doc_id = str(doc_ids[doc_index])
                row = {
                    'dataset': dataset,
                    'query_id': query_id,
                    'doc_id': doc_id,
                    'split': split,
                    'label': 1 if doc_id in relevant else 0,
                    'lexical_score': lex_score.get(doc_index, 0.0),
                    'atom_score': atom_score.get(doc_index, 0.0),
                    'lexical_rank': lex_rank.get(doc_id),
                    'atom_rank': atom_rank.get(doc_id),
                }
                handle.write(json.dumps(row, sort_keys=True) + '\n')


def evaluate_rows(
    *,
    args: argparse.Namespace,
    sae: TopKTokenSAE,
    tokenizer: Any,
    hf_model: Any,
    device: torch.device,
    doc_rows: Sequence[dict[str, Any]],
    query_rows: Sequence[dict[str, Any]],
    qrels: Mapping[str, set[str]],
    train_ids: Sequence[str],
    heldout_ids: Sequence[str],
    dataset_name: str | None = None,
) -> dict[str, Any]:
    doc_texts = [text_of(row) for row in doc_rows]
    query_texts = [text_of(row) for row in query_rows]
    doc_vectors = pool_text_atoms(
        doc_texts,
        tokenizer=tokenizer,
        hf_model=hf_model,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        max_length=args.max_length,
        post_active_k=args.doc_post_active_k,
    )
    query_vectors = pool_text_atoms(
        query_texts,
        tokenizer=tokenizer,
        hf_model=hf_model,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        max_length=args.max_length,
        post_active_k=args.query_post_active_k,
    )
    doc_ids = [str(row.get('id')) for row in doc_rows]
    query_ids = [str(row.get('id')) for row in query_rows]
    atom_index = build_atom_index(doc_ids, doc_vectors)
    atom_rankings, atom_scores, atom_cost = atom_bm25_rankings(
        query_vectors,
        atom_index,
        top_k=args.top_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    lexical_index = build_lexical_index(doc_rows)
    lex_rankings, lex_scores, lex_cost = lexical_rankings(
        query_rows,
        lexical_index,
        top_k=args.top_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    rows: dict[str, Any] = {
        'lexical_bm25': {
            'all': evaluate(query_ids, lex_rankings, qrels, top_k=args.top_k),
            'train': subset_metrics(
                query_ids=query_ids,
                rankings=lex_rankings,
                qrels=qrels,
                wanted=set(train_ids),
                top_k=args.top_k,
            ),
            'heldout': subset_metrics(
                query_ids=query_ids,
                rankings=lex_rankings,
                qrels=qrels,
                wanted=set(heldout_ids),
                top_k=args.top_k,
            ),
            'cost': lex_cost,
        },
        'posting_utility_atom_bm25': {
            'all': evaluate(query_ids, atom_rankings, qrels, top_k=args.top_k),
            'train': subset_metrics(
                query_ids=query_ids,
                rankings=atom_rankings,
                qrels=qrels,
                wanted=set(train_ids),
                top_k=args.top_k,
            ),
            'heldout': subset_metrics(
                query_ids=query_ids,
                rankings=atom_rankings,
                qrels=qrels,
                wanted=set(heldout_ids),
                top_k=args.top_k,
            ),
            'cost': atom_cost,
        },
    }
    for scale in args.sae_scale or [0.5, 1.0, 2.0]:
        unified, cost = unified_rankings(
            doc_ids=doc_ids,
            lexical_scores=lex_scores,
            atom_scores=atom_scores,
            scale=scale,
            top_k=args.top_k,
        )
        rows[f'unified_scale_{scale:g}'] = {
            'all': evaluate(query_ids, unified, qrels, top_k=args.top_k),
            'train': subset_metrics(
                query_ids=query_ids,
                rankings=unified,
                qrels=qrels,
                wanted=set(train_ids),
                top_k=args.top_k,
            ),
            'heldout': subset_metrics(
                query_ids=query_ids,
                rankings=unified,
                qrels=qrels,
                wanted=set(heldout_ids),
                top_k=args.top_k,
            ),
            'cost': cost,
        }
    export_dir = getattr(args, 'ranking_export_dir', None)
    if export_dir is not None:
        dataset = dataset_name
        if dataset is None:
            raw_dataset = getattr(args, 'dataset', 'unknown')
            if isinstance(raw_dataset, list):
                dataset = str(raw_dataset[0]) if raw_dataset else 'unknown'
            else:
                dataset = str(raw_dataset)
        export_candidate_scores(
            output_path=Path(export_dir) / f'{dataset}_candidate_scores.jsonl',
            dataset=str(dataset),
            doc_ids=doc_ids,
            query_ids=query_ids,
            qrels=qrels,
            train_ids=train_ids,
            heldout_ids=heldout_ids,
            lexical_rankings_rows=lex_rankings,
            atom_rankings_rows=atom_rankings,
            lexical_scores=lex_scores,
            atom_scores=atom_scores,
            limit=int(getattr(args, 'ranking_export_k', 1000)),
        )
    return {
        'rows': rows,
        'atom_df': df_diagnostics(atom_index),
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    qrels = load_qrels(args.qrels_path)
    doc_rows = load_rows(args.dataset_root / 'documents.input.jsonl')
    query_rows_all = load_rows(args.dataset_root / 'queries.input.jsonl')
    query_rows = [
        row for row in query_rows_all
        if str(row.get('id')) in set(qrels)
    ]
    query_ids = [str(row.get('id')) for row in query_rows]
    train_ids, heldout_ids = split_query_ids(
        query_ids,
        fraction=args.train_query_fraction,
        seed=args.seed,
    )
    log(
        f'docs={len(doc_rows)} queries={len(query_rows)} '
        f'train_queries={len(train_ids)} heldout_queries={len(heldout_ids)}',
    )
    tokenizer, hf_model = load_hf_model(args, device)
    pretrain_tokens = []
    texts = [
        text_of(row) for row in doc_rows[:args.pretrain_max_docs]
    ] + [
        text_of(row) for row in query_rows[:args.pretrain_max_queries]
    ]
    for batch in hidden_state_batches(
        texts,
        tokenizer=tokenizer,
        model=hf_model,
        device=device,
        batch_size=args.hidden_batch_size,
        max_length=args.max_length,
    ):
        pretrain_tokens.extend(batch)
        token_count = sum(len(row) for row in pretrain_tokens)
        if token_count >= args.pretrain_max_tokens:
            break
    token_matrix = torch.cat(pretrain_tokens, dim=0)[:args.pretrain_max_tokens]
    pretrain_args = argparse.Namespace(**vars(args))
    pretrain_args.max_train_tokens = args.pretrain_max_tokens
    pretrain_args.epochs = args.pretrain_epochs
    pretrain_args.train_batch_size = 1024
    pretrain_args.usage_entropy_bonus = 0.0
    pretrain_args.head_usage_penalty = 0.02
    sae = train_sae(token_matrix, args=pretrain_args, device=device, task=None)
    pairs = build_pair_rows(
        query_rows=query_rows,
        doc_rows=doc_rows,
        qrels=qrels,
        train_query_ids=set(train_ids),
        hard_negatives_per_query=args.hard_negatives_per_query,
        positives_per_query=args.positives_per_query,
        top_k=args.top_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
        seed=args.seed,
    )
    needed_doc_ids = {
        doc_id for _query_id, positive_id, negative_id in pairs
        for doc_id in (positive_id, negative_id)
    }
    doc_rows_by_id = row_by_id(doc_rows)
    needed_doc_rows = [doc_rows_by_id[doc_id] for doc_id in sorted(needed_doc_ids)]
    log(f'training pairs={len(pairs)} needed_docs={len(needed_doc_rows)}')
    query_hidden = hidden_map(
        [row for row in query_rows if str(row.get('id')) in set(train_ids)],
        tokenizer=tokenizer,
        model=hf_model,
        device=device,
        batch_size=args.hidden_batch_size,
        max_length=args.max_length,
    )
    doc_hidden = hidden_map(
        needed_doc_rows,
        tokenizer=tokenizer,
        model=hf_model,
        device=device,
        batch_size=args.hidden_batch_size,
        max_length=args.max_length,
    )
    rng = random.Random(args.seed)
    background_rows = list(doc_rows)
    rng.shuffle(background_rows)
    background_rows = background_rows[:max(0, args.background_docs)]
    if background_rows:
        log(f'background_docs={len(background_rows)}')
        background_map = hidden_map(
            background_rows,
            tokenizer=tokenizer,
            model=hf_model,
            device=device,
            batch_size=args.hidden_batch_size,
            max_length=args.max_length,
        )
        background_hidden = list(background_map.values())
    else:
        background_hidden = []
    train_history = train_posting_utility(
        sae,
        pairs=pairs,
        query_hidden=query_hidden,
        doc_hidden=doc_hidden,
        background_hidden=background_hidden,
        args=args,
        device=device,
    )
    evaluation = evaluate_rows(
        args=args,
        sae=sae,
        tokenizer=tokenizer,
        hf_model=hf_model,
        device=device,
        doc_rows=doc_rows,
        query_rows=query_rows,
        qrels=qrels,
        train_ids=train_ids,
        heldout_ids=heldout_ids,
    )
    payload = {
        'config': jsonable_config(args),
        'dataset': args.dataset,
        'docs': len(doc_rows),
        'queries': len(query_rows),
        'train_queries': len(train_ids),
        'heldout_queries': len(heldout_ids),
        'training_pairs': len(pairs),
        'train_history': train_history,
        'atom_df': evaluation['atom_df'],
        'rows': evaluation['rows'],
    }
    write_json(args.output_json, payload)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
