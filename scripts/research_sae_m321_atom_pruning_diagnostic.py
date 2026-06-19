#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    TopKTokenSAE,
    atom_bm25_rankings,
    build_atom_index,
    build_lexical_index,
    df_diagnostics,
    evaluate,
    jsonable_config,
    lexical_rankings,
    load_hf_model,
    log,
    pool_text_atoms,
    resolve_device,
    text_of,
    unified_rankings,
)
from research_sae_m1030_direct_posting_objective import subset_metrics
from research_sae_m1050_broad_atom_posting_terms import (
    aggregate_rows,
    prepare_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M321: evaluate post-hoc atom DF pruning from an M320 checkpoint.'
        ),
    )
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--checkpoint-path', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument(
        '--model-id',
        default='perplexity-ai/pplx-embed-v1-0.6B',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1050)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--hidden-batch-size', type=int, default=16)
    parser.add_argument('--doc-post-active-k', type=int, default=96)
    parser.add_argument('--query-post-active-k', type=int, default=80)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=64)
    parser.add_argument('--max-pairs-per-dataset', type=int, default=512)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--background-docs-per-dataset', type=int, default=0)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--max-atom-df-ratio', type=float, action='append')
    parser.add_argument('--utility-keep-ratio', type=float, action='append')
    parser.add_argument('--utility-cost-alpha', type=float, default=0.5)
    parser.add_argument('--utility-false-positive-weight', type=float, default=0.25)
    parser.add_argument('--utility-false-positive-top-k', type=int, default=20)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def load_sae(path: Path, *, device: torch.device) -> TopKTokenSAE:
    checkpoint = torch.load(path, map_location=device)
    model = TopKTokenSAE(
        input_dim=int(checkpoint['input_dim']),
        latent_dims=int(checkpoint['latent_dims']),
        active_k=int(checkpoint['active_k']),
    ).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model


def atom_df_counts(
    vectors: Sequence[Sequence[tuple[int, float]]],
) -> Counter[int]:
    counts: Counter[int] = Counter()
    for vector in vectors:
        counts.update({int(atom) for atom, _weight in vector})
    return counts


def prune_vectors(
    vectors: Sequence[Sequence[tuple[int, float]]],
    *,
    df: Mapping[int, int],
    doc_count: int,
    max_df_ratio: float,
) -> list[list[tuple[int, float]]]:
    if max_df_ratio >= 1.0:
        return [list(vector) for vector in vectors]
    max_df = max(1.0, float(doc_count) * max_df_ratio)
    return [
        [
            (int(atom), float(weight))
            for atom, weight in vector
            if float(df.get(int(atom), 0)) <= max_df
        ]
        for vector in vectors
    ]


def filter_vectors(
    vectors: Sequence[Sequence[tuple[int, float]]],
    *,
    allowed_atoms: set[int],
) -> list[list[tuple[int, float]]]:
    return [
        [
            (int(atom), float(weight))
            for atom, weight in vector
            if int(atom) in allowed_atoms
        ]
        for vector in vectors
    ]


def vector_maps(
    ids: Sequence[str],
    vectors: Sequence[Sequence[tuple[int, float]]],
) -> dict[str, dict[int, float]]:
    return {
        row_id: {int(atom): float(weight) for atom, weight in vector}
        for row_id, vector in zip(ids, vectors)
    }


def overlap_mass(
    left: Mapping[int, float],
    right: Mapping[int, float],
) -> dict[int, float]:
    if len(left) > len(right):
        left, right = right, left
    return {
        atom: min(abs(float(weight)), abs(float(right[atom])))
        for atom, weight in left.items()
        if atom in right
    }


def atom_utility_scores(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_vectors: Sequence[Sequence[tuple[int, float]]],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    qrels: Mapping[str, set[str]],
    train_ids: Sequence[str],
    lexical_rankings: Sequence[Sequence[tuple[str, float]]],
    df: Mapping[int, int],
    args: argparse.Namespace,
) -> dict[int, float]:
    doc_by_id = vector_maps(doc_ids, doc_vectors)
    query_by_id = vector_maps(query_ids, query_vectors)
    query_index = {query_id: index for index, query_id in enumerate(query_ids)}
    positive: Counter[int] = Counter()
    false_positive: Counter[int] = Counter()
    train_id_set = set(train_ids)
    for query_id in train_id_set:
        query_vec = query_by_id.get(query_id)
        if not query_vec:
            continue
        for doc_id in qrels.get(query_id, set()):
            doc_vec = doc_by_id.get(doc_id)
            if not doc_vec:
                continue
            for atom, value in overlap_mass(query_vec, doc_vec).items():
                positive[atom] += value
        query_pos = query_index.get(query_id)
        if query_pos is None:
            continue
        relevant = qrels.get(query_id, set())
        for doc_id, _score in lexical_rankings[query_pos][
            :args.utility_false_positive_top_k
        ]:
            if doc_id in relevant:
                continue
            doc_vec = doc_by_id.get(doc_id)
            if not doc_vec:
                continue
            for atom, value in overlap_mass(query_vec, doc_vec).items():
                false_positive[atom] += value
    atoms = set(df) | set(positive) | set(false_positive)
    scores: dict[int, float] = {}
    for atom in atoms:
        cost = float(df.get(atom, 0) + 1) ** args.utility_cost_alpha
        score = (
            float(positive.get(atom, 0.0))
            - args.utility_false_positive_weight
            * float(false_positive.get(atom, 0.0))
        ) / max(1.0e-8, cost)
        scores[int(atom)] = score
    return scores


def top_utility_atoms(
    scores: Mapping[int, float],
    *,
    keep_ratio: float,
) -> set[int]:
    positive_items = [
        (int(atom), float(score))
        for atom, score in scores.items()
        if float(score) > 0.0
    ]
    if not positive_items:
        return set()
    if keep_ratio >= 1.0:
        return {atom for atom, _score in positive_items}
    wanted = max(1, int(round(len(positive_items) * keep_ratio)))
    ranked = sorted(
        positive_items,
        key=lambda item: (float(item[1]), -int(item[0])),
        reverse=True,
    )
    return {
        int(atom)
        for atom, _score in ranked[:wanted]
    }


def evaluate_variant(
    *,
    variant_name: str,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_vectors: Sequence[Sequence[tuple[int, float]]],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    lexical_scores: Sequence[Mapping[int, float]],
    qrels: Mapping[str, set[str]],
    train_ids: Sequence[str],
    heldout_ids: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    atom_index = build_atom_index(doc_ids, doc_vectors)
    atom_rankings, atom_scores, atom_cost = atom_bm25_rankings(
        query_vectors,
        atom_index,
        top_k=args.top_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    rows: dict[str, Any] = {
        f'{variant_name}_atom_bm25': {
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
            lexical_scores=lexical_scores,
            atom_scores=atom_scores,
            scale=scale,
            top_k=args.top_k,
        )
        rows[f'{variant_name}_unified_scale_{scale:g}'] = {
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
    return {
        'rows': rows,
        'atom_df': df_diagnostics(atom_index),
    }


def evaluate_dataset(
    dataset_info: Mapping[str, Any],
    *,
    sae: TopKTokenSAE,
    tokenizer: Any,
    hf_model: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_rows = dataset_info['doc_rows']
    query_rows = dataset_info['query_rows']
    doc_ids = [str(row.get('id')) for row in doc_rows]
    query_ids = [str(row.get('id')) for row in query_rows]
    log(f'm321 pooling docs dataset={dataset_info["dataset"]}')
    doc_vectors = pool_text_atoms(
        [text_of(row) for row in doc_rows],
        tokenizer=tokenizer,
        hf_model=hf_model,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        max_length=args.max_length,
        post_active_k=args.doc_post_active_k,
    )
    log(f'm321 pooling queries dataset={dataset_info["dataset"]}')
    query_vectors = pool_text_atoms(
        [text_of(row) for row in query_rows],
        tokenizer=tokenizer,
        hf_model=hf_model,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        max_length=args.max_length,
        post_active_k=args.query_post_active_k,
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
            'all': evaluate(
                query_ids,
                lex_rankings,
                dataset_info['qrels'],
                top_k=args.top_k,
            ),
            'train': subset_metrics(
                query_ids=query_ids,
                rankings=lex_rankings,
                qrels=dataset_info['qrels'],
                wanted=set(dataset_info['train_ids']),
                top_k=args.top_k,
            ),
            'heldout': subset_metrics(
                query_ids=query_ids,
                rankings=lex_rankings,
                qrels=dataset_info['qrels'],
                wanted=set(dataset_info['heldout_ids']),
                top_k=args.top_k,
            ),
            'cost': lex_cost,
        },
    }
    base_df = atom_df_counts(doc_vectors)
    variants: dict[str, Any] = {}
    for ratio in args.max_atom_df_ratio or [1.0, 0.75, 0.5, 0.25, 0.1]:
        variant_name = f'df_le_{ratio:g}'.replace('.', 'p')
        pruned_docs = prune_vectors(
            doc_vectors,
            df=base_df,
            doc_count=len(doc_vectors),
            max_df_ratio=ratio,
        )
        pruned_queries = prune_vectors(
            query_vectors,
            df=base_df,
            doc_count=len(doc_vectors),
            max_df_ratio=ratio,
        )
        result = evaluate_variant(
            variant_name=variant_name,
            doc_ids=doc_ids,
            query_ids=query_ids,
            doc_vectors=pruned_docs,
            query_vectors=pruned_queries,
            lexical_scores=lex_scores,
            qrels=dataset_info['qrels'],
            train_ids=dataset_info['train_ids'],
            heldout_ids=dataset_info['heldout_ids'],
            args=args,
        )
        rows.update(result['rows'])
        variants[variant_name] = {
            'max_atom_df_ratio': ratio,
            'atom_df': result['atom_df'],
        }
    utility_scores = atom_utility_scores(
        doc_ids=doc_ids,
        query_ids=query_ids,
        doc_vectors=doc_vectors,
        query_vectors=query_vectors,
        qrels=dataset_info['qrels'],
        train_ids=dataset_info['train_ids'],
        lexical_rankings=lex_rankings,
        df=base_df,
        args=args,
    )
    for ratio in args.utility_keep_ratio or [0.75, 0.5, 0.35, 0.25, 0.15]:
        variant_name = f'utility_top_{ratio:g}'.replace('.', 'p')
        allowed_atoms = top_utility_atoms(utility_scores, keep_ratio=ratio)
        pruned_docs = filter_vectors(doc_vectors, allowed_atoms=allowed_atoms)
        pruned_queries = filter_vectors(query_vectors, allowed_atoms=allowed_atoms)
        result = evaluate_variant(
            variant_name=variant_name,
            doc_ids=doc_ids,
            query_ids=query_ids,
            doc_vectors=pruned_docs,
            query_vectors=pruned_queries,
            lexical_scores=lex_scores,
            qrels=dataset_info['qrels'],
            train_ids=dataset_info['train_ids'],
            heldout_ids=dataset_info['heldout_ids'],
            args=args,
        )
        rows.update(result['rows'])
        variants[variant_name] = {
            'utility_keep_ratio': ratio,
            'allowed_atoms': len(allowed_atoms),
            'atom_df': result['atom_df'],
        }
    return {
        'rows': rows,
        'variants': variants,
        'docs': len(doc_rows),
        'queries': len(query_rows),
        'train_queries': len(dataset_info['train_ids']),
        'heldout_queries': len(dataset_info['heldout_ids']),
    }


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    datasets = [
        prepare_dataset(dataset, args=args)
        for dataset in args.dataset
    ]
    tokenizer, hf_model = load_hf_model(args, device)
    sae = load_sae(args.checkpoint_path, device=device)
    dataset_results = {
        str(dataset_info['dataset']): evaluate_dataset(
            dataset_info,
            sae=sae,
            tokenizer=tokenizer,
            hf_model=hf_model,
            device=device,
            args=args,
        )
        for dataset_info in datasets
    }
    payload = {
        'config': jsonable_config(args),
        'datasets': list(args.dataset),
        'dataset_results': dataset_results,
        'aggregate_rows': aggregate_rows(dataset_results),
    }
    write_json(args.output_json, payload)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
