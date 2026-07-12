#!/usr/bin/env python3
"""Audit ColBERTv2 token routing in a single payload posting index."""

from __future__ import annotations

import argparse
import json
import string
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from torch import nn

from audit_m1800_token_routed_payload import (
    TokenRoutes,
    build_posting_index,
    candidate_upper_ranking,
    exact_maxsim_scores,
    fixed_overlap,
    load_positive_indices,
    positive_metrics,
    project_states,
    quantize_dequantize,
    rankings_from_scores,
    routed_query,
    source_signature,
)
from train_m1600_balanced_discrete_posting import load_text_pool


SCHEMA = 'm1810_colbert_token_routing_v1'


@dataclass(frozen=True)
class ColBERTPool:
    query_states: np.ndarray
    query_mask: np.ndarray
    document_states: np.ndarray
    document_mask: np.ndarray


class ColBERTEncoder(nn.Module):
    """Minimal audited loader for the official ColBERTv2 HF checkpoint."""

    def __init__(self, model_path: Path) -> None:
        super().__init__()
        from transformers import BertConfig, BertModel

        config = BertConfig.from_pretrained(model_path)
        self.bert = BertModel(config)
        state = load_file(model_path / 'model.safetensors')
        bert_state = {
            key.removeprefix('bert.'): value
            for key, value in state.items()
            if key.startswith('bert.')
            and key != 'bert.embeddings.position_ids'
        }
        missing, unexpected = self.bert.load_state_dict(
            bert_state,
            strict=False,
        )
        allowed_missing = {
            'embeddings.position_ids',
        }
        if set(missing) - allowed_missing or unexpected:
            raise ValueError(
                f'ColBERT BERT state mismatch missing={missing} '
                f'unexpected={unexpected}'
            )
        weight = state['linear.weight']
        self.linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.linear.weight.data.copy_(weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        return functional.normalize(self.linear(hidden), dim=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1810)
    parser.add_argument('--train-limit', type=int, default=1000)
    parser.add_argument('--validation-limit', type=int, default=250)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--query-max-length', type=int, default=32)
    parser.add_argument('--document-max-length', type=int, default=64)
    parser.add_argument('--encode-batch-size', type=int, default=32)
    parser.add_argument('--keys', type=int, default=4096)
    parser.add_argument('--kmeans-samples', type=int, default=50000)
    parser.add_argument('--kmeans-steps', type=int, default=5)
    parser.add_argument('--route-batch-size', type=int, default=256)
    parser.add_argument('--query-route-topk', default='1,2,4,8,16')
    parser.add_argument('--document-route-topk', default='1,2')
    parser.add_argument('--read-budgets', default='1,2,4,8')
    parser.add_argument('--projection-dims', default='128,64')
    parser.add_argument('--maxsim-document-batch-size', type=int, default=128)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1810] {message}', flush=True)


def parse_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(value.strip()) for value in raw.split(',') if value.strip())
    if not values or any(value <= 0 for value in values):
        raise ValueError('expected positive integer list')
    return tuple(dict.fromkeys(values))


def parse_floats(raw: str) -> tuple[float, ...]:
    values = tuple(
        float(value.strip()) for value in raw.split(',') if value.strip()
    )
    if not values or any(value <= 0.0 for value in values):
        raise ValueError('expected positive float list')
    return tuple(dict.fromkeys(values))


def cache_manifest(
    source: Path,
    model_path: Path,
    *,
    limit: int,
    documents_per_row: int,
    query_max_length: int,
    document_max_length: int,
) -> dict[str, Any]:
    return {
        'schema': f'{SCHEMA}_cache_v1',
        'source': source_signature(source),
        'model_config': source_signature(model_path / 'config.json'),
        'model_weights': source_signature(model_path / 'model.safetensors'),
        'limit': limit,
        'documents_per_row': documents_per_row,
        'query_max_length': query_max_length,
        'document_max_length': document_max_length,
    }


def punctuation_ids(tokenizer: Any) -> set[int]:
    output = set()
    punctuation = set(string.punctuation)
    for token_id in range(tokenizer.vocab_size):
        token = tokenizer.convert_ids_to_tokens(token_id)
        stripped = token.replace('##', '')
        if stripped and all(character in punctuation for character in stripped):
            output.add(token_id)
    return output


@torch.no_grad()
def encode_texts(
    texts: Sequence[str],
    *,
    kind: str,
    tokenizer: Any,
    model: ColBERTEncoder,
    device: torch.device,
    max_length: int,
    batch_size: int,
    punctuation: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    states = np.zeros(
        (len(texts), max_length, model.linear.out_features),
        dtype=np.float16,
    )
    mask = np.zeros((len(texts), max_length), dtype=np.bool_)
    marker = tokenizer.convert_tokens_to_ids(
        '[unused0]' if kind == 'query' else '[unused1]'
    )
    if marker in (None, tokenizer.unk_token_id):
        raise ValueError(f'{kind} marker token unavailable')
    for start in range(0, len(texts), batch_size):
        stop = min(start + batch_size, len(texts))
        batch = [f'. {text}' for text in texts[start:stop]]
        encoded = tokenizer(
            batch,
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
        )
        encoded['input_ids'][:, 1] = marker
        if kind == 'query':
            padding = encoded['input_ids'] == tokenizer.pad_token_id
            encoded['input_ids'][padding] = tokenizer.mask_token_id
            encoded['attention_mask'].fill_(1)
            valid = torch.ones_like(encoded['attention_mask'], dtype=torch.bool)
        else:
            valid = encoded['attention_mask'].bool()
            for token_id in punctuation:
                valid &= encoded['input_ids'] != token_id
        values = model(
            encoded['input_ids'].to(device),
            encoded['attention_mask'].to(device),
        )
        states[start:stop] = values.cpu().numpy().astype(np.float16)
        mask[start:stop] = valid.numpy()
        log(f'encoded {kind} {stop}/{len(texts)}')
    return states, mask


def prepare_pool(
    cache_path: Path,
    *,
    source: Path,
    model_path: Path,
    tokenizer: Any,
    model: ColBERTEncoder,
    device: torch.device,
    limit: int,
    documents_per_row: int,
    query_max_length: int,
    document_max_length: int,
    batch_size: int,
    punctuation: set[int],
) -> ColBERTPool:
    manifest = cache_manifest(
        source,
        model_path,
        limit=limit,
        documents_per_row=documents_per_row,
        query_max_length=query_max_length,
        document_max_length=document_max_length,
    )
    manifest_path = cache_path.with_suffix('.manifest.json')
    if cache_path.is_file() and manifest_path.is_file():
        actual = json.loads(manifest_path.read_text(encoding='utf-8'))
        if actual == manifest:
            payload = np.load(cache_path, allow_pickle=False)
            log(f'validated cache {cache_path}')
            return ColBERTPool(
                query_states=payload['query_states'],
                query_mask=payload['query_mask'],
                document_states=payload['document_states'],
                document_mask=payload['document_mask'],
            )
    queries, documents = load_text_pool(
        source,
        limit=limit,
        documents_per_row=documents_per_row,
    )
    query_states, query_mask = encode_texts(
        queries,
        kind='query',
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=query_max_length,
        batch_size=batch_size,
        punctuation=punctuation,
    )
    document_states, document_mask = encode_texts(
        documents,
        kind='document',
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=document_max_length,
        batch_size=batch_size,
        punctuation=punctuation,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez(
        temporary,
        query_states=query_states,
        query_mask=query_mask,
        document_states=document_states,
        document_mask=document_mask,
    )
    temporary.replace(cache_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return ColBERTPool(
        query_states=query_states,
        query_mask=query_mask,
        document_states=document_states,
        document_mask=document_mask,
    )


@torch.no_grad()
def spherical_kmeans(
    states: np.ndarray,
    mask: np.ndarray,
    *,
    keys: int,
    samples: int,
    steps: int,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    values = states[mask].astype(np.float32, copy=False)
    generator = np.random.default_rng(seed)
    if len(values) > samples:
        values = values[generator.choice(len(values), samples, replace=False)]
    if len(values) < keys:
        raise ValueError('fewer k-means samples than keys')
    tensor = torch.from_numpy(values).to(device)
    tensor = functional.normalize(tensor, dim=-1)
    initial = generator.choice(len(values), keys, replace=False)
    centers = tensor[torch.from_numpy(initial).to(device)].clone()
    for step in range(steps):
        totals = torch.zeros_like(centers)
        counts = torch.zeros(keys, device=device)
        for start in range(0, len(tensor), 1024):
            batch = tensor[start:start + 1024]
            assignment = (batch @ centers.T).argmax(dim=-1)
            totals.index_add_(0, assignment, batch)
            counts.index_add_(
                0,
                assignment,
                torch.ones_like(assignment, dtype=torch.float32),
            )
        nonempty = counts > 0
        centers[nonempty] = totals[nonempty] / counts[nonempty, None]
        centers = functional.normalize(centers, dim=-1)
        log(
            f'kmeans step={step + 1}/{steps} '
            f'empty={int((~nonempty).sum())}'
        )
    return centers.cpu().numpy().astype(np.float32)


@torch.no_grad()
def route_states(
    states: np.ndarray,
    mask: np.ndarray,
    centers: np.ndarray,
    *,
    topk: int,
    device: torch.device,
    batch_size: int,
) -> TokenRoutes:
    keys = np.full((*mask.shape, topk), -1, dtype=np.int32)
    weights = np.zeros((*mask.shape, topk), dtype=np.float32)
    center_tensor = torch.from_numpy(centers).to(device)
    flattened = states.reshape(-1, states.shape[-1])
    flat_mask = mask.reshape(-1)
    valid_indices = np.flatnonzero(flat_mask)
    for start in range(0, len(valid_indices), batch_size):
        stop = min(start + batch_size, len(valid_indices))
        indices = valid_indices[start:stop]
        values = torch.from_numpy(flattened[indices]).to(device).float()
        similarity = values @ center_tensor.T
        top_weights, top_keys = similarity.topk(topk, dim=-1)
        rows, tokens = np.unravel_index(indices, mask.shape)
        keys[rows, tokens] = top_keys.cpu().numpy().astype(np.int32)
        weights[rows, tokens] = top_weights.cpu().numpy().astype(np.float32)
    return TokenRoutes(keys=keys, weights=weights, mask=mask)


def overlap_metrics(
    rankings: Sequence[Sequence[int]],
    target: Sequence[Sequence[int]],
) -> dict[str, float]:
    return {
        f'overlap_at_{depth}': statistics.fmean(
            fixed_overlap(ranking, expected, depth)
            for ranking, expected in zip(rankings, target)
        )
        for depth in (10, 100, 256)
    }


def select_best_compact(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the strongest compact policy inside the hard cost envelope."""
    compact = [row for row in rows if row['payload'] == 'rp-int8-64']
    if not compact:
        raise ValueError('no compact routing policies were evaluated')
    feasible = [
        row
        for row in compact
        if row['decoded_payload_bytes_mean'] <= 1024 * 1024
        and row['index_bytes_per_document'] <= 10 * 1024
    ]
    candidates = feasible or compact
    return max(
        candidates,
        key=lambda row: (
            row['maxsim_candidate_upper']['overlap_at_100'],
            row['direct_vs_maxsim']['overlap_at_100'],
            row['score_retention_at_100'],
            -row['decoded_payload_bytes_mean'],
        ),
    )


def evaluate_frontier(
    pool: ColBERTPool,
    positives: tuple[int, ...],
    query_routes: TokenRoutes,
    document_routes: TokenRoutes,
    maxsim_scores: np.ndarray,
    maxsim_rankings: list[list[int]],
    *,
    query_topks: tuple[int, ...],
    document_topks: tuple[int, ...],
    read_budgets: tuple[float, ...],
    projection_dims: tuple[int, ...],
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    for dimension in projection_dims:
        query_payload = project_states(
            pool.query_states,
            output_dimension=dimension,
            seed=seed,
        )
        document_payload = project_states(
            pool.document_states,
            output_dimension=dimension,
            seed=seed,
        )
        if dimension == pool.query_states.shape[-1]:
            payload_name = f'fp16-{dimension}'
            bytes_per_vector = 2 * dimension
        else:
            query_payload, _query_bytes = quantize_dequantize(query_payload)
            document_payload, bytes_per_vector = quantize_dequantize(
                document_payload
            )
            payload_name = f'rp-int8-{dimension}'
        for document_topk in document_topks:
            index = build_posting_index(
                document_payload,
                document_routes,
                route_topk=document_topk,
            )
            bytes_per_posting = bytes_per_vector + 8
            index_bytes_per_document = (
                len(index.token_states) * bytes_per_posting
                / len(pool.document_states)
            )
            for query_topk in query_topks:
                for read_ratio in read_budgets:
                    read_budget = max(
                        1,
                        int(read_ratio * len(pool.document_states)),
                    )
                    direct = []
                    upper = []
                    reads = []
                    candidates = []
                    for query_index in range(len(pool.query_states)):
                        ranking, candidate_set, read_count, _opened = (
                            routed_query(
                                query_payload,
                                pool.query_mask,
                                query_routes,
                                query_index,
                                index,
                                index.token_states,
                                query_route_topk=query_topk,
                                read_budget=read_budget,
                                weighted=True,
                            )
                        )
                        direct.append(ranking)
                        upper.append(
                            candidate_upper_ranking(
                                maxsim_scores,
                                query_index,
                                candidate_set,
                            )
                        )
                        reads.append(read_count)
                        candidates.append(len(candidate_set))
                    direct_metrics = overlap_metrics(direct, maxsim_rankings)
                    upper_metrics = overlap_metrics(upper, maxsim_rankings)
                    upper_o100 = upper_metrics['overlap_at_100']
                    direct_o100 = direct_metrics['overlap_at_100']
                    rows.append(
                        {
                            'payload': payload_name,
                            'payload_dimension': dimension,
                            'document_route_topk': document_topk,
                            'query_route_topk': query_topk,
                            'read_budget_ratio': read_ratio,
                            'direct_vs_maxsim': direct_metrics,
                            'maxsim_candidate_upper': upper_metrics,
                            'score_retention_at_100': (
                                direct_o100 / upper_o100
                                if upper_o100 > 0.0 else 0.0
                            ),
                            'positive': positive_metrics(direct, positives),
                            'document_equivalent_reads': (
                                statistics.fmean(reads)
                                / len(pool.document_states)
                            ),
                            'decoded_entries_mean': statistics.fmean(reads),
                            'decoded_payload_bytes_mean': (
                                statistics.fmean(reads) * bytes_per_posting
                            ),
                            'candidates_mean': statistics.fmean(candidates),
                            'index_bytes_per_document': index_bytes_per_document,
                        }
                    )
    return rows


def render(summary: dict[str, Any]) -> str:
    control = summary['control']
    lines = [
        '# M1810 ColBERT Token-Routing Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '## Exact MaxSim',
        '',
        f"- positive top1: `{control['positive_top1']:.6f}`",
        f"- positive MRR@100: `{control['positive_mrr_at_100']:.6f}`",
        f"- positive Recall@100: `{control['positive_recall_at_100']:.6f}`",
        '',
        '## Best Compact Route',
        '',
        '| qTopK | dTopK | Cap | Upper O@100 | Direct O@100 | Retention | '
        'Positive MRR | Reads | KB/query | KB/doc |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    row = summary['best_compact']
    lines.append(
        f"| {row['query_route_topk']} | {row['document_route_topk']} | "
        f"{row['read_budget_ratio']:.1f}x | "
        f"{row['maxsim_candidate_upper']['overlap_at_100']:.6f} | "
        f"{row['direct_vs_maxsim']['overlap_at_100']:.6f} | "
        f"{row['score_retention_at_100']:.6f} | "
        f"{row['positive']['positive_mrr_at_100']:.6f} | "
        f"{row['document_equivalent_reads']:.6f}x | "
        f"{row['decoded_payload_bytes_mean'] / 1024.0:.2f} | "
        f"{row['index_bytes_per_document'] / 1024.0:.2f} |"
    )
    lines.extend(
        [
            '',
            '## Gate',
            '',
            *[
                f'- {name}: `{value}`'
                for name, value in summary['gate'].items()
            ],
            '',
            'No qrels or dataset-specific selection was used.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    device = torch.device(
        args.device if args.device != 'cuda' or torch.cuda.is_available()
        else 'cpu'
    )
    query_topks = parse_ints(args.query_route_topk)
    document_topks = parse_ints(args.document_route_topk)
    read_budgets = parse_floats(args.read_budgets)
    projection_dims = parse_ints(args.projection_dims)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = ColBERTEncoder(args.model_path).to(device).eval()
    punctuation = punctuation_ids(tokenizer)
    train = prepare_pool(
        args.cache_dir / 'train.npz',
        source=args.train_data,
        model_path=args.model_path,
        tokenizer=tokenizer,
        model=model,
        device=device,
        limit=args.train_limit,
        documents_per_row=args.documents_per_row,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.encode_batch_size,
        punctuation=punctuation,
    )
    validation = prepare_pool(
        args.cache_dir / 'validation.npz',
        source=args.validation_data,
        model_path=args.model_path,
        tokenizer=tokenizer,
        model=model,
        device=device,
        limit=args.validation_limit,
        documents_per_row=args.documents_per_row,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.encode_batch_size,
        punctuation=punctuation,
    )
    positives = load_positive_indices(
        args.validation_data,
        limit=len(validation.query_states),
        documents_per_row=args.documents_per_row,
        expected_documents=len(validation.document_states),
    )
    maxsim_scores = exact_maxsim_scores(
        validation.query_states,
        validation.query_mask,
        validation.document_states,
        validation.document_mask,
        device=device,
        document_batch_size=args.maxsim_document_batch_size,
    )
    maxsim_rankings = rankings_from_scores(maxsim_scores)
    control = positive_metrics(maxsim_rankings, positives)
    centers = spherical_kmeans(
        train.document_states,
        train.document_mask,
        keys=args.keys,
        samples=args.kmeans_samples,
        steps=args.kmeans_steps,
        seed=args.seed,
        device=device,
    )
    query_routes = route_states(
        validation.query_states,
        validation.query_mask,
        centers,
        topk=max(query_topks),
        device=device,
        batch_size=args.route_batch_size,
    )
    document_routes = route_states(
        validation.document_states,
        validation.document_mask,
        centers,
        topk=max(document_topks),
        device=device,
        batch_size=args.route_batch_size,
    )
    rows = evaluate_frontier(
        validation,
        positives,
        query_routes,
        document_routes,
        maxsim_scores,
        maxsim_rankings,
        query_topks=query_topks,
        document_topks=document_topks,
        read_budgets=read_budgets,
        projection_dims=projection_dims,
        seed=args.seed,
    )
    best = select_best_compact(rows)
    gate = {
        'maxsim_positive': control['positive_mrr_at_100'] >= 0.85,
        'candidate_capacity': (
            best['maxsim_candidate_upper']['overlap_at_100'] >= 0.90
        ),
        'score_retention': best['score_retention_at_100'] >= 0.80,
        'positive_floor': (
            best['positive']['positive_mrr_at_100']
            >= control['positive_mrr_at_100'] - 0.03
        ),
        'query_payload_cost': (
            best['decoded_payload_bytes_mean'] <= 1024 * 1024
        ),
        'index_payload_cost': best['index_bytes_per_document'] <= 10 * 1024,
    }
    decision = (
        'authorize_native_colbert_token_route'
        if all(gate.values())
        else 'stop_static_colbert_token_route'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'seed': args.seed,
            'keys': args.keys,
            'kmeans_samples': args.kmeans_samples,
            'kmeans_steps': args.kmeans_steps,
            'query_route_topk': query_topks,
            'document_route_topk': document_topks,
            'read_budgets': read_budgets,
            'projection_dims': projection_dims,
        },
        'inputs': {
            'model_config': source_signature(args.model_path / 'config.json'),
            'model_weights': source_signature(
                args.model_path / 'model.safetensors'
            ),
            'train_data': source_signature(args.train_data),
            'validation_data': source_signature(args.validation_data),
        },
        'counts': {
            'train_documents': len(train.document_states),
            'validation_queries': len(validation.query_states),
            'validation_documents': len(validation.document_states),
            'validation_document_tokens': int(validation.document_mask.sum()),
        },
        'control': control,
        'best_compact': best,
        'gate': gate,
        'rows': rows,
        'elapsed_seconds': time.monotonic() - started,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.save(args.output_dir / 'centers.npy', centers)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(f'decision={decision} output={args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
