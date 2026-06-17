#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1030 smoke: train token-hidden SAE atoms directly against '
            'qrel positives and BM25 hard negatives, then evaluate atoms as '
            'BM25 posting terms.'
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
    parser.add_argument('--seed', type=int, default=1030)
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
    parser.add_argument('--learning-rate', type=float, default=7.0e-4)
    parser.add_argument('--margin', type=float, default=0.1)
    parser.add_argument('--activation-l1', type=float, default=1.0e-5)
    parser.add_argument('--head-usage-penalty', type=float, default=0.02)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def row_by_id(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get('id')): row for row in rows}


def split_query_ids(
    query_ids: Sequence[str],
    *,
    fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    ids = list(query_ids)
    rng.shuffle(ids)
    train_size = max(1, int(round(len(ids) * fraction)))
    train = sorted(ids[:train_size])
    heldout = sorted(ids[train_size:])
    return train, heldout


def build_pair_rows(
    *,
    query_rows: Sequence[dict[str, Any]],
    doc_rows: Sequence[dict[str, Any]],
    qrels: Mapping[str, set[str]],
    train_query_ids: set[str],
    hard_negatives_per_query: int,
    positives_per_query: int,
    top_k: int,
    k1: float,
    b: float,
    seed: int,
) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    doc_ids = [str(row.get('id')) for row in doc_rows]
    lexical_index = build_lexical_index(doc_rows)
    lex_rankings, _score_maps, _cost = lexical_rankings(
        query_rows,
        lexical_index,
        top_k=max(top_k, hard_negatives_per_query * 20),
        k1=k1,
        b=b,
    )
    pairs: list[tuple[str, str, str]] = []
    for query_row, ranking in zip(query_rows, lex_rankings):
        query_id = str(query_row.get('id'))
        if query_id not in train_query_ids:
            continue
        relevant = sorted(qrels.get(query_id, set()))
        if not relevant:
            continue
        positives = relevant[:]
        rng.shuffle(positives)
        positives = positives[:positives_per_query]
        negatives = [
            doc_id for doc_id, _score in ranking
            if doc_id not in set(relevant)
        ][:hard_negatives_per_query]
        if len(negatives) < hard_negatives_per_query:
            random_docs = doc_ids[:]
            rng.shuffle(random_docs)
            for doc_id in random_docs:
                if doc_id not in set(relevant) and doc_id not in negatives:
                    negatives.append(doc_id)
                if len(negatives) >= hard_negatives_per_query:
                    break
        for positive in positives:
            for negative in negatives:
                pairs.append((query_id, positive, negative))
    rng.shuffle(pairs)
    if not pairs:
        raise ValueError('no training pairs were built')
    return pairs


@torch.no_grad()
def hidden_map(
    rows: Sequence[dict[str, Any]],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> dict[str, torch.Tensor]:
    texts = [text_of(row) for row in rows]
    ids = [str(row.get('id')) for row in rows]
    values: dict[str, torch.Tensor] = {}
    offset = 0
    for batch in hidden_state_batches(
        texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    ):
        for states in batch:
            values[ids[offset]] = normalize_rows(states.cpu())
            offset += 1
    return values


def pooled_dense(
    sae: TopKTokenSAE,
    states: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    sparse = sae.encode_topk(states.to(device))
    return sparse.sum(dim=0)


def score_pair(
    sae: TopKTokenSAE,
    query_states: torch.Tensor,
    doc_states: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_vec = pooled_dense(sae, query_states, device=device)
    doc_vec = pooled_dense(sae, doc_states, device=device)
    query_norm = F.normalize(query_vec.unsqueeze(0), p=2, dim=1).squeeze(0)
    doc_norm = F.normalize(doc_vec.unsqueeze(0), p=2, dim=1).squeeze(0)
    score = (query_norm * doc_norm).sum()
    return score, query_vec, doc_vec


def train_direct(
    sae: TopKTokenSAE,
    *,
    pairs: Sequence[tuple[str, str, str]],
    query_hidden: Mapping[str, torch.Tensor],
    doc_hidden: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    optimizer = torch.optim.AdamW(sae.parameters(), lr=args.learning_rate)
    history: dict[str, float] = {}
    for epoch in range(args.rank_epochs):
        losses: list[float] = []
        rank_losses: list[float] = []
        usage_losses: list[float] = []
        random_pairs = list(pairs)
        random.Random(args.seed + epoch).shuffle(random_pairs)
        for start in range(0, len(random_pairs), args.rank_batch_size):
            batch = random_pairs[start:start + args.rank_batch_size]
            batch_losses: list[torch.Tensor] = []
            active_vectors: list[torch.Tensor] = []
            for query_id, positive_id, negative_id in batch:
                pos_score, q_vec, pos_vec = score_pair(
                    sae,
                    query_hidden[query_id],
                    doc_hidden[positive_id],
                    device=device,
                )
                neg_score, _q_vec, neg_vec = score_pair(
                    sae,
                    query_hidden[query_id],
                    doc_hidden[negative_id],
                    device=device,
                )
                batch_losses.append(
                    F.softplus(args.margin - pos_score + neg_score),
                )
                active_vectors.extend([q_vec, pos_vec, neg_vec])
            rank_loss = torch.stack(batch_losses).mean()
            active = torch.stack(active_vectors)
            l1_loss = active.mean() * args.activation_l1
            prob = (active > 0.0).float().mean(dim=0)
            usage_loss = (prob * prob).sum() * args.head_usage_penalty
            loss = rank_loss + l1_loss + usage_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            rank_losses.append(float(rank_loss.detach().cpu()))
            usage_losses.append(float(usage_loss.detach().cpu()))
        history = {
            'loss': sum(losses) / max(1, len(losses)),
            'rank_loss': sum(rank_losses) / max(1, len(rank_losses)),
            'usage_loss': sum(usage_losses) / max(1, len(usage_losses)),
        }
        log(
            'rank epoch '
            f'{epoch + 1}/{args.rank_epochs} '
            f"loss={history['loss']:.6f} "
            f"rank={history['rank_loss']:.6f}",
        )
    return history


def subset_metrics(
    *,
    query_ids: Sequence[str],
    rankings: Sequence[Sequence[tuple[str, float]]],
    qrels: Mapping[str, set[str]],
    wanted: set[str],
    top_k: int,
) -> dict[str, float]:
    filtered_ids: list[str] = []
    filtered_rankings: list[Sequence[tuple[str, float]]] = []
    for query_id, ranking in zip(query_ids, rankings):
        if query_id in wanted:
            filtered_ids.append(query_id)
            filtered_rankings.append(ranking)
    return evaluate(filtered_ids, filtered_rankings, qrels, top_k=top_k)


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
    train_history = train_direct(
        sae,
        pairs=pairs,
        query_hidden=query_hidden,
        doc_hidden=doc_hidden,
        args=args,
        device=device,
    )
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
        'direct_token_sae_bm25': {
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
    payload = {
        'config': jsonable_config(args),
        'dataset': args.dataset,
        'docs': len(doc_rows),
        'queries': len(query_rows),
        'train_queries': len(train_ids),
        'heldout_queries': len(heldout_ids),
        'training_pairs': len(pairs),
        'train_history': train_history,
        'atom_df': df_diagnostics(atom_index),
        'rows': rows,
    }
    write_json(args.output_json, payload)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
