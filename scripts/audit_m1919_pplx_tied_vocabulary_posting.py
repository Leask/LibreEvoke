#!/usr/bin/env python3
"""Audit a no-training PPLX tied-vocabulary posting surface."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional

from train_m1918_parent_response_canary import label_metrics, load_rows


SCHEMA = 'm1919_pplx_tied_vocabulary_posting_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--teacher-data', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--row-limit', type=int, default=128)
    parser.add_argument('--candidate-count', type=int, default=8)
    parser.add_argument('--query-top-k', default='16,32,64')
    parser.add_argument('--document-top-k', default='64,128,256')
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def parse_top_k(value: str) -> tuple[int, ...]:
    values = tuple(sorted({int(item) for item in value.split(',') if item}))
    if not values or values[0] <= 0:
        raise ValueError('top-k values must be positive')
    return values


def document_text(candidate: Mapping[str, Any]) -> str:
    text = str(candidate['text'])
    title = str(candidate.get('title') or '')
    return text if not title else f'{title}\n{text}'


def stratified_rows(
    rows: Sequence[Mapping[str, Any]],
    limit: int,
) -> list[Mapping[str, Any]]:
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    by_subset: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_subset.setdefault(str(row['subset']), []).append(row)
    selected = []
    offsets = {subset: 0 for subset in by_subset}
    subsets = sorted(by_subset)
    while len(selected) < limit:
        made_progress = False
        for subset in subsets:
            offset = offsets[subset]
            values = by_subset[subset]
            if offset >= len(values):
                continue
            selected.append(values[offset])
            offsets[subset] += 1
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break
    return selected


def mean_pool(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


@torch.no_grad()
def encode(
    model: Any,
    tokenizer: Any,
    items: Sequence[tuple[str, str]],
    *,
    max_length: int,
    top_k: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    embedding = model.get_input_embeddings().weight
    special_ids = set(int(value) for value in tokenizer.all_special_ids)
    result: dict[str, dict[str, Any]] = {}
    for offset in range(0, len(items), batch_size):
        batch = items[offset:offset + batch_size]
        encoded = tokenizer(
            [text for _key, text in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        context = (
            torch.autocast(device_type='cuda', dtype=torch.bfloat16)
            if device.type == 'cuda'
            else torch.autocast(device_type='cpu', enabled=False)
        )
        with context:
            output = model(**encoded)
            pooled = mean_pool(output.last_hidden_state, encoded['attention_mask'])
            dense = functional.normalize(pooled.float(), dim=1)
            logits = pooled @ embedding.transpose(0, 1)
            impacts = logits.float().relu().log1p()
        impacts[:, list(special_ids)] = 0.0
        values, indices = torch.topk(impacts, top_k, dim=1)
        for row_index, (key, _text) in enumerate(batch):
            mask = encoded['attention_mask'][row_index].bool()
            input_ids = {
                int(value)
                for value in encoded['input_ids'][row_index][mask].tolist()
                if int(value) not in special_ids
            }
            positive = values[row_index] > 0.0
            row_ids = indices[row_index][positive].cpu().numpy()
            row_values = values[row_index][positive].cpu().numpy()
            result[key] = {
                'dense': dense[row_index].cpu().numpy().astype(np.float32),
                'ids': row_ids.astype(np.int32, copy=False),
                'input_ids': input_ids,
                'values': row_values.astype(np.float32, copy=False),
            }
    return result


def sparse_dot(
    query_ids: np.ndarray,
    query_values: np.ndarray,
    document_ids: np.ndarray,
    document_values: np.ndarray,
) -> float:
    document = {
        int(key): float(value)
        for key, value in zip(document_ids, document_values, strict=True)
    }
    return float(sum(
        float(value) * document.get(int(key), 0.0)
        for key, value in zip(query_ids, query_values, strict=True)
    ))


def standardize(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=1, keepdims=True)
    return centered / np.maximum(values.std(axis=1, keepdims=True), 1.0e-6)


def score_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_values = standardize(left).reshape(-1)
    right_values = standardize(right).reshape(-1)
    if np.std(left_values) == 0.0 or np.std(right_values) == 0.0:
        return 0.0
    return float(np.corrcoef(left_values, right_values)[0, 1])


def top1_agreement(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(np.argmax(left, axis=1) == np.argmax(right, axis=1)))


def posting_cost(
    rows: Sequence[Mapping[str, Any]],
    top_k: int,
) -> dict[str, float]:
    counts: Counter[int] = Counter()
    overlaps = []
    nonzero = []
    for row in rows:
        ids = row['ids'][:top_k]
        nonzero.append(len(ids))
        counts.update(int(value) for value in ids)
        input_ids = row['input_ids']
        overlaps.append(
            sum(int(value) in input_ids for value in ids) / max(len(ids), 1)
        )
    return {
        'mean_nonzero': float(np.mean(nonzero)),
        'max_df_ratio': max(counts.values(), default=0) / max(len(rows), 1),
        'mean_input_token_fraction': float(np.mean(overlaps)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModel, AutoTokenizer

    query_top_k = parse_top_k(args.query_top_k)
    document_top_k = parse_top_k(args.document_top_k)
    rows = stratified_rows(
        load_rows(
            args.teacher_data,
            parent='opensearch',
            candidate_count=args.candidate_count,
        ),
        args.row_limit,
    )
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16 if device.type == 'cuda' else torch.float32,
    ).to(device).eval()

    query_items = [(str(row['query_id']), str(row['query'])) for row in rows]
    document_items_by_key = {}
    for row in rows:
        for candidate in row['candidates']:
            document_items_by_key.setdefault(
                str(candidate['key']),
                document_text(candidate),
            )
    queries = encode(
        model,
        tokenizer,
        query_items,
        max_length=args.query_max_length,
        top_k=max(query_top_k),
        batch_size=args.batch_size,
        device=device,
    )
    documents = encode(
        model,
        tokenizer,
        sorted(document_items_by_key.items()),
        max_length=args.document_max_length,
        top_k=max(document_top_k),
        batch_size=args.batch_size,
        device=device,
    )

    labels = np.asarray([row['labels'] for row in rows], dtype=np.int64)
    cached_pplx = np.asarray([row['pplx_scores'] for row in rows], dtype=np.float32)
    parent_scores = np.asarray(
        [row['parent_scores'] for row in rows],
        dtype=np.float32,
    )
    dense_scores = []
    for row in rows:
        query = queries[str(row['query_id'])]['dense']
        dense_scores.append([
            float(query @ documents[str(candidate['key'])]['dense'])
            for candidate in row['candidates']
        ])
    dense_scores_array = np.asarray(dense_scores, dtype=np.float32)
    dense_metrics = label_metrics(dense_scores_array, labels)
    cached_metrics = label_metrics(cached_pplx, labels)
    root_parity = {
        'candidate_score_correlation': score_correlation(
            dense_scores_array,
            cached_pplx,
        ),
        'candidate_top1_agreement': top1_agreement(
            dense_scores_array,
            cached_pplx,
        ),
        'computed_label': dense_metrics,
        'cached_label': cached_metrics,
    }

    settings = []
    for query_k in query_top_k:
        for document_k in document_top_k:
            sparse_scores = []
            for row in rows:
                query = queries[str(row['query_id'])]
                sparse_scores.append([
                    sparse_dot(
                        query['ids'][:query_k],
                        query['values'][:query_k],
                        documents[str(candidate['key'])]['ids'][:document_k],
                        documents[str(candidate['key'])]['values'][:document_k],
                    )
                    for candidate in row['candidates']
                ])
            sparse_scores_array = np.asarray(sparse_scores, dtype=np.float32)
            settings.append({
                'query_top_k': query_k,
                'document_top_k': document_k,
                'label': label_metrics(sparse_scores_array, labels),
                'dense_score_correlation': score_correlation(
                    sparse_scores_array,
                    dense_scores_array,
                ),
                'dense_top1_agreement': top1_agreement(
                    sparse_scores_array,
                    dense_scores_array,
                ),
                'parent_top1_agreement': top1_agreement(
                    sparse_scores_array,
                    parent_scores,
                ),
                'query_cost': posting_cost(list(queries.values()), query_k),
                'document_cost': posting_cost(
                    list(documents.values()),
                    document_k,
                ),
            })

    eligible = [
        setting
        for setting in settings
        if setting['label']['pairwise_accuracy'] >= 0.85
        and setting['label']['positive_top1'] >= 0.70
        and setting['document_cost']['max_df_ratio'] <= 0.50
    ]
    best = max(
        settings,
        key=lambda row: (
            row['label']['pairwise_accuracy'],
            row['label']['positive_top1'],
            -row['document_cost']['max_df_ratio'],
        ),
    )
    root_pass = (
        root_parity['candidate_score_correlation'] >= 0.95
        and root_parity['candidate_top1_agreement'] >= 0.95
        and abs(
            dense_metrics['pairwise_accuracy']
            - cached_metrics['pairwise_accuracy']
        ) <= 0.01
    )
    payload = {
        'schema': SCHEMA,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'rows': len(rows),
            'queries': len(queries),
            'unique_documents': len(documents),
            'subsets': dict(Counter(str(row['subset']) for row in rows)),
        },
        'root_parity': root_parity,
        'settings': settings,
        'best_setting': best,
        'gate': {
            'root_parity_pass': root_pass,
            'posting_shape_pass': bool(eligible),
            'authorize_pplx_lora_canary': root_pass and bool(eligible),
        },
        'decision': (
            'authorize_pplx_lora_canary'
            if root_pass and eligible
            else 'reject_pplx_tied_vocabulary_posting_surface'
        ),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
