#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    TopKTokenSAE,
    hidden_state_batches,
    jsonable_config,
    load_hf_model,
    load_qrels,
    load_rows,
    log,
    normalize_rows,
    resolve_device,
    text_of,
    train_sae,
)
from research_sae_m1030_direct_posting_objective import (
    build_pair_rows,
    hidden_map,
    row_by_id,
    split_query_ids,
)
from research_sae_m1040_atom_posting_utility import (
    evaluate_rows,
    train_posting_utility,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1050: train one SAE atom vocabulary as reusable posting terms '
            'across multiple BEIR-style datasets.'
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
    parser.add_argument('--seed', type=int, default=1050)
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
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--ranking-export-dir', type=Path)
    parser.add_argument('--ranking-export-k', type=int, default=1000)
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def key(dataset: str, row_id: str) -> str:
    return f'{dataset}::{row_id}'


def average(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def sample_rows(
    rows: Sequence[dict[str, Any]],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    values = list(rows)
    rng = random.Random(seed)
    rng.shuffle(values)
    if limit > 0:
        return values[:limit]
    return values


def collect_seed_tokens(
    datasets: Sequence[dict[str, Any]],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> torch.Tensor:
    texts: list[str] = []
    for dataset in datasets:
        texts.extend(text_of(row) for row in dataset['doc_rows'][:4])
        texts.extend(text_of(row) for row in dataset['query_rows'][:4])
    if not texts:
        raise ValueError('no seed texts for SAE initialization')
    tokens: list[torch.Tensor] = []
    for batch in hidden_state_batches(
        texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.hidden_batch_size,
        max_length=args.max_length,
    ):
        tokens.extend(batch)
    matrix = torch.cat(tokens, dim=0)
    return normalize_rows(matrix[:args.pretrain_max_tokens])


def metric_weighted_average(
    dataset_results: Mapping[str, Any],
    *,
    row_name: str,
    split: str,
    metric: str,
) -> float:
    total = 0.0
    weighted = 0.0
    for result in dataset_results.values():
        if row_name not in result['rows']:
            continue
        query_count = float(result['queries'])
        value = float(result['rows'][row_name][split][metric])
        total += query_count
        weighted += query_count * value
    return weighted / max(1.0, total)


def aggregate_rows(dataset_results: Mapping[str, Any]) -> dict[str, Any]:
    row_names = sorted({
        row_name
        for result in dataset_results.values()
        for row_name in result['rows']
    })
    metrics = ('recall_at_100', 'mrr_at_20', 'ndcg_at_10', 'map_at_100')
    aggregate: dict[str, Any] = {}
    for row_name in row_names:
        aggregate[row_name] = {}
        for split in ('all', 'train', 'heldout'):
            aggregate[row_name][split] = {
                metric: metric_weighted_average(
                    dataset_results,
                    row_name=row_name,
                    split=split,
                    metric=metric,
                )
                for metric in metrics
            }
    return aggregate


def prepare_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    root = args.datasets_root / dataset
    doc_rows = load_rows(first_existing(
        root / 'documents.input.jsonl',
        root / 'documents.jsonl',
    ))
    qrels = normalize_qrel_doc_ids(load_qrels(root / 'quality_qrels.json'), doc_rows)
    query_rows_all = load_rows(first_existing(
        root / 'queries.input.jsonl',
        root / 'queries.jsonl',
    ))
    query_rows = [
        row for row in query_rows_all
        if str(row.get('id')) in set(qrels)
    ]
    query_ids = [str(row.get('id')) for row in query_rows]
    train_ids, heldout_ids = split_query_ids(
        query_ids,
        fraction=args.train_query_fraction,
        seed=args.seed + len(dataset),
    )
    train_id_set = set(train_ids)
    train_query_rows = [
        row for row in query_rows
        if str(row.get('id')) in train_id_set
    ]
    train_query_rows = sample_rows(
        train_query_rows,
        limit=args.max_train_queries_per_dataset,
        seed=args.seed + 17 + len(dataset),
    )
    pairs = build_pair_rows(
        query_rows=train_query_rows,
        doc_rows=doc_rows,
        qrels=qrels,
        train_query_ids={str(row.get('id')) for row in train_query_rows},
        hard_negatives_per_query=args.hard_negatives_per_query,
        positives_per_query=args.positives_per_query,
        top_k=args.top_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
        seed=args.seed + 31 + len(dataset),
    )
    if args.max_pairs_per_dataset > 0 and len(pairs) > args.max_pairs_per_dataset:
        random.Random(args.seed + 43 + len(dataset)).shuffle(pairs)
        pairs = pairs[:args.max_pairs_per_dataset]
    prefixed_pairs = [
        (key(dataset, query_id), key(dataset, pos_id), key(dataset, neg_id))
        for query_id, pos_id, neg_id in pairs
    ]
    needed_doc_ids = {
        doc_id
        for _query_id, positive_id, negative_id in pairs
        for doc_id in (positive_id, negative_id)
    }
    doc_rows_by_id = row_by_id(doc_rows)
    needed_doc_rows = [
        doc_rows_by_id[doc_id]
        for doc_id in sorted(needed_doc_ids)
    ]
    background_rows = sample_rows(
        doc_rows,
        limit=args.background_docs_per_dataset,
        seed=args.seed + 59 + len(dataset),
    )
    log(
        f'{dataset}: docs={len(doc_rows)} queries={len(query_rows)} '
        f'train_queries={len(train_ids)} heldout_queries={len(heldout_ids)} '
        f'used_train_queries={len(train_query_rows)} pairs={len(pairs)} '
        f'needed_docs={len(needed_doc_rows)} background={len(background_rows)}',
    )
    return {
        'dataset': dataset,
        'root': root,
        'qrels': qrels,
        'doc_rows': doc_rows,
        'query_rows': query_rows,
        'train_ids': train_ids,
        'heldout_ids': heldout_ids,
        'train_query_rows': train_query_rows,
        'needed_doc_rows': needed_doc_rows,
        'background_rows': background_rows,
        'pairs': prefixed_pairs,
    }


def first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    names = ', '.join(str(path) for path in paths)
    raise FileNotFoundError(names)


def normalize_qrel_doc_ids(
    qrels: Mapping[str, set[str]],
    doc_rows: Sequence[dict[str, Any]],
) -> dict[str, set[str]]:
    doc_ids = {str(row.get('id')) for row in doc_rows}
    normalized: dict[str, set[str]] = {}
    missing = 0
    for query_id, values in qrels.items():
        docs: set[str] = set()
        for doc_id in values:
            candidate = str(doc_id)
            if candidate not in doc_ids and ':d:' in candidate:
                candidate = candidate.rsplit(':d:', 1)[1]
            if candidate in doc_ids:
                docs.add(candidate)
            else:
                missing += 1
        if docs:
            normalized[str(query_id)] = docs
    if missing:
        log(f'warning: dropped {missing} qrel doc ids missing from corpus')
    if not normalized:
        raise ValueError('no qrels left after doc-id normalization')
    return normalized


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
        f'broad training pairs={len(all_pairs)} '
        f'query_hidden={len(query_hidden)} doc_hidden={len(doc_hidden)} '
        f'background_hidden={len(background_hidden)}',
    )
    train_history = train_posting_utility(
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
