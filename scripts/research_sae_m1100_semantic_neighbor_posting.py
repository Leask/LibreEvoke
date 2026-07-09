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
    jsonable_config,
    load_hf_model,
    log,
    resolve_device,
    train_sae,
)
from research_sae_m1030_direct_posting_objective import hidden_map, row_by_id
from research_sae_m1040_atom_posting_utility import (
    evaluate_rows,
    train_posting_utility,
)
from research_sae_m1050_broad_atom_posting_terms import (
    aggregate_rows,
    collect_seed_tokens,
    key,
    prepare_dataset,
    sample_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1100: M1050-style broad atom posting utility with frozen '
            'semantic-neighborhood qrel-positive selection and semantic hard '
            'negatives.'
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
    parser.add_argument('--seed', type=int, default=1100)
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
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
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
    parser.add_argument('--background-docs-per-dataset', type=int, default=512)
    parser.add_argument('--background-per-batch', type=int, default=32)
    parser.add_argument('--background-overlap-weight', type=float, default=0.05)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=300)
    parser.add_argument('--max-pairs-per-dataset', type=int, default=2000)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument(
        '--semantic-candidate-docs-per-dataset',
        type=int,
        default=2048,
    )
    parser.add_argument('--disable-semantic-pairs', action='store_true')
    parser.add_argument('--semantic-positives-per-query', type=int, default=2)
    parser.add_argument('--semantic-hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--semantic-max-pairs-per-dataset', type=int, default=2000)
    parser.add_argument('--semantic-pair-repeat', type=int, default=1)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--ranking-export-dir', type=Path)
    parser.add_argument('--ranking-export-k', type=int, default=1000)
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def row_id(row: Mapping[str, Any]) -> str:
    return str(row.get('id'))


def mean_embedding(states: torch.Tensor) -> torch.Tensor:
    return F.normalize(states.float().mean(dim=0), p=2, dim=0)


def unique_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {}
    for row in rows:
        values[row_id(row)] = row
    return list(values.values())


def semantic_candidate_rows(
    dataset_info: Mapping[str, Any],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    if args.disable_semantic_pairs:
        return unique_rows(dataset_info['needed_doc_rows'])
    qrels: Mapping[str, set[str]] = dataset_info['qrels']
    train_ids = set(dataset_info['train_ids'])
    doc_by_id = row_by_id(dataset_info['doc_rows'])
    positive_ids = {
        doc_id
        for query_id in train_ids
        for doc_id in qrels.get(query_id, set())
        if doc_id in doc_by_id
    }
    positive_rows = [doc_by_id[doc_id] for doc_id in sorted(positive_ids)]
    sampled_rows = sample_rows(
        dataset_info['doc_rows'],
        limit=args.semantic_candidate_docs_per_dataset,
        seed=args.seed + 1009 + len(str(dataset_info['dataset'])),
    )
    return unique_rows([
        *dataset_info['needed_doc_rows'],
        *positive_rows,
        *sampled_rows,
    ])


def build_semantic_pairs(
    *,
    dataset: str,
    dataset_info: Mapping[str, Any],
    query_hidden: Mapping[str, torch.Tensor],
    doc_hidden: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
) -> list[tuple[str, str, str]]:
    if args.disable_semantic_pairs:
        return []
    qrels: Mapping[str, set[str]] = dataset_info['qrels']
    train_rows = dataset_info['train_query_rows']
    doc_ids = sorted(doc_hidden)
    if not doc_ids:
        return []
    doc_matrix = torch.stack([
        mean_embedding(doc_hidden[doc_id])
        for doc_id in doc_ids
    ])
    pairs: list[tuple[str, str, str]] = []
    for query_row in train_rows:
        query_id = row_id(query_row)
        if query_id not in query_hidden:
            continue
        relevant = qrels.get(query_id, set())
        available_positive = sorted(relevant & set(doc_hidden))
        if not available_positive:
            continue
        query_vec = mean_embedding(query_hidden[query_id])
        scores = torch.mv(doc_matrix, query_vec).tolist()
        scored = sorted(
            zip(doc_ids, scores, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
        positives = [
            doc_id for doc_id, _score in scored
            if doc_id in set(available_positive)
        ][:args.semantic_positives_per_query]
        negatives = [
            doc_id for doc_id, _score in scored
            if doc_id not in relevant
        ][:args.semantic_hard_negatives_per_query]
        for positive in positives:
            for negative in negatives:
                for _repeat in range(max(1, args.semantic_pair_repeat)):
                    pairs.append((
                        key(dataset, query_id),
                        key(dataset, positive),
                        key(dataset, negative),
                    ))
    rng = random.Random(args.seed + 401 + len(dataset))
    rng.shuffle(pairs)
    if args.semantic_max_pairs_per_dataset > 0:
        pairs = pairs[:args.semantic_max_pairs_per_dataset]
    return pairs


def evaluate_datasets(
    *,
    args: argparse.Namespace,
    sae: Any,
    tokenizer: Any,
    hf_model: Any,
    device: torch.device,
    datasets: Sequence[Mapping[str, Any]],
    train_history: Mapping[str, float],
) -> dict[str, Any]:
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
            dataset_name=dataset,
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
    return dataset_results


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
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
    sae = train_sae(seed_tokens, args=init_args, device=device, task=None)

    all_pairs: list[tuple[str, str, str]] = []
    all_semantic_pairs: list[tuple[str, str, str]] = []
    query_hidden: dict[str, torch.Tensor] = {}
    doc_hidden: dict[str, torch.Tensor] = {}
    background_hidden: list[torch.Tensor] = []
    semantic_pair_counts: dict[str, int] = {}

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
        for local_id, states in q_map.items():
            query_hidden[key(dataset, local_id)] = states

        candidate_rows = semantic_candidate_rows(dataset_info, args=args)
        d_map = hidden_map(
            candidate_rows,
            tokenizer=tokenizer,
            model=hf_model,
            device=device,
            batch_size=args.hidden_batch_size,
            max_length=args.max_length,
        )
        for local_id, states in d_map.items():
            doc_hidden[key(dataset, local_id)] = states

        local_semantic_pairs = build_semantic_pairs(
            dataset=dataset,
            dataset_info=dataset_info,
            query_hidden=q_map,
            doc_hidden=d_map,
            args=args,
        )
        semantic_pair_counts[dataset] = len(local_semantic_pairs)
        all_semantic_pairs.extend(local_semantic_pairs)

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
    random.Random(args.seed + 1).shuffle(all_semantic_pairs)
    train_pairs = [*all_pairs, *all_semantic_pairs]
    random.Random(args.seed + 2).shuffle(train_pairs)
    log(
        f'base_pairs={len(all_pairs)} semantic_pairs={len(all_semantic_pairs)} '
        f'query_hidden={len(query_hidden)} doc_hidden={len(doc_hidden)} '
        f'background_hidden={len(background_hidden)}',
    )
    train_history = train_posting_utility(
        sae,
        pairs=train_pairs,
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
                'semantic_pair_counts': semantic_pair_counts,
            },
            args.checkpoint_path,
        )
        log(f'wrote checkpoint {args.checkpoint_path}')

    dataset_results = evaluate_datasets(
        args=args,
        sae=sae,
        tokenizer=tokenizer,
        hf_model=hf_model,
        device=device,
        datasets=datasets,
        train_history=train_history,
    )
    payload = {
        'config': jsonable_config(args),
        'datasets': list(args.dataset),
        'train_history': train_history,
        'semantic_pair_counts': semantic_pair_counts,
        'dataset_results': dataset_results,
        'aggregate_rows': aggregate_rows(dataset_results),
    }
    write_json(args.output_json, payload)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
