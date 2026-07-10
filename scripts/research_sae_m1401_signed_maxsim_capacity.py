#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class TextRow:
    row_id: str
    text: str
    embedding: np.ndarray
    relevant_ids: frozenset[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1401 zero-training capacity audit for single-vector sparse dot, '
            'sparse MaxSim, and magnitude-routed signed MaxSim.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-markdown', type=Path)
    parser.add_argument(
        '--model-id',
        default='perplexity-ai/pplx-embed-v1-0.6B',
    )
    parser.add_argument('--model-revision')
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=1401)
    parser.add_argument('--query-limit', type=int, default=8)
    parser.add_argument(
        '--document-limit',
        type=int,
        default=0,
        help=(
            'Wiring-smoke document cap; relevant documents are retained. '
            'Zero uses the complete input surface.'
        ),
    )
    parser.add_argument('--candidate-k', type=int, default=128)
    parser.add_argument('--ranking-k', type=int, default=100)
    parser.add_argument(
        '--max-length',
        type=int,
        default=0,
        help='SentenceTransformer max sequence override; 0 keeps the default.',
    )
    parser.add_argument('--max-text-chars', type=int, default=6000)
    parser.add_argument('--max-query-tokens', type=int, default=32)
    parser.add_argument('--max-document-tokens', type=int, default=64)
    parser.add_argument('--hidden-batch-size', type=int, default=4)
    parser.add_argument('--progress-every', type=int, default=100)
    parser.add_argument(
        '--global-active-k',
        type=int,
        action='append',
        default=[],
    )
    parser.add_argument(
        '--token-active-k',
        type=int,
        action='append',
        default=[],
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1401_capacity] {message}', flush=True)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def row_text(payload: Mapping[str, Any]) -> str:
    title = str(payload.get('title') or '').strip()
    text = str(payload.get('text') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return title or text


def load_rows(path: Path) -> list[TextRow]:
    rows: list[TextRow] = []
    for payload in read_jsonl(path):
        embedding = np.asarray(payload.get('embedding') or [], dtype=np.float32)
        if embedding.ndim != 1 or embedding.size == 0:
            raise ValueError(f'missing embedding in {path}: {payload.get("id")}')
        rows.append(
            TextRow(
                row_id=str(payload['id']),
                text=row_text(payload),
                embedding=embedding,
                relevant_ids=frozenset(
                    str(value) for value in payload.get('relevant_ids') or []
                ),
            ),
        )
    if not rows:
        raise ValueError(f'no rows in {path}')
    return rows


def normalize_numpy_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1.0e-12)


def signed_topk(values: torch.Tensor, active_k: int) -> torch.Tensor:
    if values.ndim == 1:
        values = values.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    k = min(active_k, values.shape[-1])
    _magnitudes, indices = torch.topk(values.abs(), k=k, dim=-1)
    output = torch.zeros_like(values)
    output.scatter_(-1, indices, values.gather(-1, indices))
    return output.squeeze(0) if squeeze else output


def positive_topk(values: torch.Tensor, active_k: int) -> torch.Tensor:
    positive = values.clamp_min(0.0)
    if positive.ndim == 1:
        positive = positive.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    k = min(active_k, positive.shape[-1])
    selected, indices = torch.topk(positive, k=k, dim=-1)
    output = torch.zeros_like(positive)
    output.scatter_(-1, indices, selected)
    return output.squeeze(0) if squeeze else output


def normalize_torch_rows(values: torch.Tensor) -> torch.Tensor:
    return F.normalize(values.float(), p=2, dim=-1)


def align_pooled_root(
    pooled: torch.Tensor,
    root_dimension: int,
) -> torch.Tensor:
    if pooled.ndim != 1:
        raise ValueError('pooled root must be a vector')
    if root_dimension > pooled.shape[0]:
        raise ValueError(
            f'root dimension {root_dimension} exceeds pooled dimension '
            f'{pooled.shape[0]}'
        )
    return normalize_torch_rows(pooled[:root_dimension])


def sparse_single_vector(values: torch.Tensor, active_k: int) -> torch.Tensor:
    sparse = signed_topk(values, active_k)
    return normalize_torch_rows(sparse)


def pooled_token_sparse_vector(
    token_states: torch.Tensor,
    *,
    token_active_k: int,
    global_active_k: int,
) -> torch.Tensor:
    token_codes = signed_topk(
        normalize_torch_rows(token_states),
        token_active_k,
    )
    pooled = token_codes.mean(dim=0)
    return sparse_single_vector(pooled, global_active_k)


def standard_maxsim(
    query_codes: torch.Tensor,
    document_codes: torch.Tensor,
) -> float:
    similarity = query_codes @ document_codes.T
    return float(similarity.max(dim=1).values.sum())


def magnitude_routed_signed_maxsim(
    query_codes: torch.Tensor,
    document_codes: torch.Tensor,
) -> float:
    magnitude_similarity = query_codes.abs() @ document_codes.abs().T
    selected = magnitude_similarity.argmax(dim=1)
    signed_similarity = query_codes @ document_codes.T
    query_indices = torch.arange(query_codes.shape[0])
    return float(signed_similarity[query_indices, selected].sum())


def exact_signed_maxsim_sparse_dot(
    query: torch.Tensor,
    document: torch.Tensor,
) -> float:
    if query.ndim != 1 or document.ndim != 1:
        raise ValueError('exact parity control expects vectors')
    if query.shape != document.shape:
        raise ValueError('query and document dimensions differ')
    query_indices = torch.nonzero(query, as_tuple=False).flatten()
    score = 0.0
    for index in query_indices.tolist():
        query_magnitude = abs(float(query[index]))
        query_sign = math.copysign(1.0, float(query[index]))
        document_value = float(document[index])
        if document_value == 0.0:
            continue
        document_magnitude = abs(document_value)
        document_sign = math.copysign(1.0, document_value)
        score += (
            query_magnitude
            * document_magnitude
            * query_sign
            * document_sign
        )
    return score


def resolve_device(name: str) -> torch.device:
    if name == 'cuda':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'mps':
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(name)


def load_model(
    model_id: str,
    revision: str | None,
    device: torch.device,
) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        model_id,
        revision=revision,
        trust_remote_code=True,
        device=str(device),
    )


@torch.no_grad()
def encode_token_states(
    rows: Sequence[TextRow],
    *,
    model: Any,
    batch_size: int,
    max_length: int,
    max_text_chars: int,
    max_tokens: int,
    progress_every: int,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
]:
    token_states: dict[str, torch.Tensor] = {}
    root_states: dict[str, torch.Tensor] = {}
    pooled_states: dict[str, torch.Tensor] = {}
    if max_length > 0:
        model.max_seq_length = max_length
    special_ids = set(int(value) for value in model.tokenizer.all_special_ids)
    for start in range(0, len(rows), batch_size):
        batch = list(rows[start:start + batch_size])
        texts = [
            row.text[:max_text_chars] if max_text_chars > 0 else row.text
            for row in batch
        ]
        encoded_rows = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=False,
            normalize_embeddings=False,
            output_value=None,
            show_progress_bar=False,
        )
        for row, encoded in zip(batch, encoded_rows, strict=True):
            hidden = encoded['token_embeddings'].detach().float().cpu()
            attention = encoded['attention_mask'].detach().cpu().bool()
            input_ids = encoded['input_ids'].detach().cpu()
            root = encoded['sentence_embedding'].detach().float().cpu()
            root_states[row.row_id] = normalize_torch_rows(root)
            pooled_states[row.row_id] = normalize_torch_rows(
                hidden[attention].mean(dim=0),
            )
            token_mask = attention.clone()
            if special_ids:
                special = torch.zeros_like(token_mask)
                for token_id in special_ids:
                    special |= input_ids == token_id
                token_mask &= ~special
            values = hidden[token_mask]
            if values.numel() == 0:
                values = hidden[attention][:1]
            token_states[row.row_id] = values[:max_tokens]
        completed = min(start + len(batch), len(rows))
        if completed == len(rows) or completed % max(1, progress_every) < len(batch):
            log(f'encoded token states {completed}/{len(rows)}')
    return token_states, root_states, pooled_states


def choose_queries(
    rows: Sequence[TextRow],
    *,
    limit: int,
    seed: int,
) -> list[TextRow]:
    eligible = [row for row in rows if row.relevant_ids]
    if not eligible:
        raise ValueError('no evaluable queries with relevant_ids')
    rng = random.Random(seed)
    rng.shuffle(eligible)
    return eligible[:min(limit, len(eligible))]


def dense_candidate_indices(
    query_embedding: np.ndarray,
    document_matrix: np.ndarray,
    candidate_k: int,
) -> list[int]:
    scores = document_matrix @ query_embedding
    k = min(candidate_k, len(scores))
    if k == len(scores):
        indices = np.arange(len(scores))
    else:
        indices = np.argpartition(scores, -k)[-k:]
    return sorted(indices.tolist(), key=lambda index: -float(scores[index]))


def rank_documents(
    document_ids: Sequence[str],
    scores: Sequence[float],
) -> list[str]:
    return [
        document_ids[index]
        for index in sorted(
            range(len(document_ids)),
            key=lambda index: (-float(scores[index]), document_ids[index]),
        )
    ]


def average(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def query_metrics(
    ranking: Sequence[str],
    relevant_ids: frozenset[str],
    candidate_ids: frozenset[str],
) -> dict[str, float]:
    relevant_count = max(1, len(relevant_ids))
    top100 = ranking[:100]
    hits = sum(doc_id in relevant_ids for doc_id in top100)
    recall = hits / relevant_count
    reciprocal = 0.0
    for rank, doc_id in enumerate(ranking[:20], start=1):
        if doc_id in relevant_ids:
            reciprocal = 1.0 / rank
            break
    dcg = sum(
        (1.0 / math.log2(rank + 1.0))
        for rank, doc_id in enumerate(ranking[:10], start=1)
        if doc_id in relevant_ids
    )
    ideal_hits = min(10, len(relevant_ids))
    ideal = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    precision_sum = 0.0
    running_hits = 0
    for rank, doc_id in enumerate(top100, start=1):
        if doc_id in relevant_ids:
            running_hits += 1
            precision_sum += running_hits / rank
    return {
        'recall_at_100': recall,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': dcg / max(ideal, 1.0e-12),
        'map_at_100': precision_sum / relevant_count,
        'candidate_upper_bound': (
            len(relevant_ids & candidate_ids) / relevant_count
        ),
    }


def overlap_at(
    ranking: Sequence[str],
    reference: Sequence[str],
    k: int,
) -> float:
    denominator = min(k, len(ranking), len(reference))
    if denominator == 0:
        return 0.0
    return len(set(ranking[:k]) & set(reference[:k])) / denominator


def pearson(values: Sequence[float], reference: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    left = np.asarray(values, dtype=np.float64)
    right = np.asarray(reference, dtype=np.float64)
    if float(left.std()) <= 1.0e-12 or float(right.std()) <= 1.0e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def summarize_method(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {key: average([float(row[key]) for row in rows]) for key in keys}


def code_cost(
    query_codes: Mapping[str, torch.Tensor],
    document_codes: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    query_occurrences = [int((value != 0.0).sum()) for value in query_codes.values()]
    doc_occurrences = [int((value != 0.0).sum()) for value in document_codes.values()]
    query_unique = [active_dimension_count(value) for value in query_codes.values()]
    doc_unique = [active_dimension_count(value) for value in document_codes.values()]
    return {
        'mean_query_atom_occurrences': average(query_occurrences),
        'mean_document_atom_occurrences': average(doc_occurrences),
        'mean_query_unique_atoms': average(query_unique),
        'mean_document_unique_atoms': average(doc_unique),
    }


def active_dimension_count(value: torch.Tensor) -> int:
    mask = value != 0.0
    if mask.ndim == 1:
        return int(mask.sum())
    return int(mask.any(dim=0).sum())


def candidate_local_cost(
    query_code: torch.Tensor,
    document_codes: Sequence[torch.Tensor],
) -> dict[str, float]:
    query_mask = query_code != 0.0
    if query_mask.ndim == 1:
        query_mask = query_mask.unsqueeze(0)
    query_dimensions = query_mask.any(dim=0)
    query_unique = int(query_dimensions.sum())
    posting_touches = 0
    touched_documents = 0
    dimension_doc_frequency = torch.zeros(
        query_dimensions.shape[0],
        dtype=torch.float32,
    )
    for document_code in document_codes:
        document_mask = document_code != 0.0
        if document_mask.ndim == 1:
            document_mask = document_mask.unsqueeze(0)
        document_occurrences = document_mask.sum(dim=0)
        document_dimensions = document_occurrences > 0
        shared = query_dimensions & document_dimensions
        posting_touches += int(document_occurrences[query_dimensions].sum())
        touched_documents += int(shared.any())
        dimension_doc_frequency += document_dimensions.float()
    candidate_count = len(document_codes)
    if query_unique:
        mean_df = float(dimension_doc_frequency[query_dimensions].mean())
    else:
        mean_df = 0.0
    return {
        'candidate_local_mean_atom_df': mean_df,
        'candidate_local_posting_touches': float(posting_touches),
        'candidate_local_touched_doc_fraction': (
            touched_documents / max(1, candidate_count)
        ),
        'candidate_local_touched_documents': float(touched_documents),
    }


def json_config(args: argparse.Namespace) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            output[key] = str(value)
        else:
            output[key] = value
    return output


def write_markdown(path: Path, payload: Mapping[str, Any]) -> None:
    lines = [
        '# M1401 Signed MaxSim Capacity Audit',
        '',
        f"Dataset: `{payload['dataset']}`",
        '',
        f"Queries: `{payload['query_count']}`",
        '',
        f"Candidate K: `{payload['config']['candidate_k']}`",
        '',
        '## Root And Parity Checks',
        '',
        '- capacity root: frozen PPLX SentenceTransformer sentence embedding',
        '- external P1.3 anchor: separate Snowflake native surface',
        (
            '- mean sentence-root/token-pooling cosine: '
            f"`{payload['root_parity']['mean_cosine']:.8f}`"
        ),
        (
            '- minimum sentence-root/token-pooling cosine: '
            f"`{payload['root_parity']['min_cosine']:.8f}`"
        ),
        (
            '- exact Signed-MaxSim parity max error: '
            f"`{payload['exact_signed_maxsim_parity']['max_abs_error']:.3e}`"
        ),
        '',
    ]
    for surface_name, surface in payload['surfaces'].items():
        lines.extend([
            f'## Surface: {surface_name}',
            '',
            '| Method | R@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | O@100 | Pearson | Touches | Touched docs |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for method_name, metrics in surface['methods'].items():
            lines.append(
                f"| `{method_name}` | {metrics['recall_at_100']:.6f} | "
                f"{metrics['map_at_100']:.6f} | {metrics['ndcg_at_10']:.6f} | "
                f"{metrics['mrr_at_20']:.6f} | "
                f"{metrics['candidate_upper_bound']:.6f} | "
                f"{metrics['dense_overlap_at_100']:.6f} | "
                f"{metrics['dense_score_pearson']:.6f} | "
                f"{metrics['candidate_local_posting_touches']:.1f} | "
                f"{metrics['candidate_local_touched_doc_fraction']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    global_active_values = sorted(set(args.global_active_k or [128]))
    token_active_values = sorted(set(args.token_active_k or [4, 8]))
    document_rows = load_rows(args.dataset_root / 'documents.jsonl')
    query_rows = choose_queries(
        load_rows(args.dataset_root / 'queries.jsonl'),
        limit=args.query_limit,
        seed=args.seed,
    )
    if args.document_limit > 0 and len(document_rows) > args.document_limit:
        retained_ids = {
            row.row_id for row in document_rows[:args.document_limit]
        }
        for query in query_rows:
            retained_ids.update(query.relevant_ids)
        document_rows = [
            row for row in document_rows if row.row_id in retained_ids
        ]
    document_ids = [row.row_id for row in document_rows]
    doc_id_to_index = {doc_id: index for index, doc_id in enumerate(document_ids)}
    source_dimensions = sorted({int(row.embedding.size) for row in document_rows})
    device = resolve_device(args.device)
    log(
        f'dataset={args.dataset} docs={len(document_rows)} '
        f'queries={len(query_rows)} device={device}'
    )
    model = load_model(args.model_id, args.model_revision, device)
    doc_tokens_all, doc_roots, doc_pooled = encode_token_states(
        document_rows,
        model=model,
        batch_size=args.hidden_batch_size,
        max_length=args.max_length,
        max_text_chars=args.max_text_chars,
        max_tokens=args.max_document_tokens,
        progress_every=args.progress_every,
    )
    query_tokens, query_roots, query_pooled = encode_token_states(
        query_rows,
        model=model,
        batch_size=args.hidden_batch_size,
        max_length=args.max_length,
        max_text_chars=args.max_text_chars,
        max_tokens=args.max_query_tokens,
        progress_every=args.progress_every,
    )
    document_matrix = np.stack([
        doc_roots[row.row_id].numpy() for row in document_rows
    ])
    query_matrix = np.stack([
        query_roots[row.row_id].numpy() for row in query_rows
    ])
    candidate_indices: dict[str, list[int]] = {}
    augmented_indices: dict[str, list[int]] = {}
    unique_doc_indices: set[int] = set()
    for query, embedding in zip(query_rows, query_matrix):
        dense_indices = dense_candidate_indices(
            embedding,
            document_matrix,
            args.candidate_k,
        )
        candidate_indices[query.row_id] = dense_indices
        augmented = list(dense_indices)
        for doc_id in sorted(query.relevant_ids):
            doc_index = doc_id_to_index.get(doc_id)
            if doc_index is not None and doc_index not in augmented:
                augmented.append(doc_index)
        augmented_indices[query.row_id] = augmented
        unique_doc_indices.update(augmented)
    candidate_docs = [document_rows[index] for index in sorted(unique_doc_indices)]
    doc_tokens = {
        row.row_id: doc_tokens_all[row.row_id] for row in candidate_docs
    }
    del doc_tokens_all
    log(f'candidate token documents={len(candidate_docs)}')
    parity_cosines: list[float] = []
    for row in query_rows:
        parity_cosines.append(float(torch.dot(
            query_pooled[row.row_id],
            query_roots[row.row_id],
        )))
    for row in candidate_docs:
        parity_cosines.append(float(torch.dot(
            doc_pooled[row.row_id],
            doc_roots[row.row_id],
        )))
    root_parity = {
        'mean_cosine': average(parity_cosines),
        'min_cosine': min(parity_cosines),
        'row_count': len(parity_cosines),
        'root_dimension': int(query_matrix.shape[1]),
        'token_hidden_dimension': int(
            next(iter(query_tokens.values())).shape[1]
        ),
    }
    query_global = {row.row_id: query_roots[row.row_id] for row in query_rows}
    document_global = {
        row.row_id: doc_roots[row.row_id]
        for row in candidate_docs
    }
    dense_query_tokens = {
        row_id: normalize_torch_rows(values)
        for row_id, values in query_tokens.items()
    }
    dense_doc_tokens = {
        row_id: normalize_torch_rows(values)
        for row_id, values in doc_tokens.items()
    }
    method_costs: dict[str, dict[str, float]] = {
        'exact_dense': code_cost(query_global, document_global),
        'dense_token_maxsim': code_cost(dense_query_tokens, dense_doc_tokens),
    }
    global_sparse: dict[int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
    for active_k in global_active_values:
        query_codes = {
            row_id: sparse_single_vector(value, active_k)
            for row_id, value in query_global.items()
        }
        doc_codes = {
            row_id: sparse_single_vector(value, active_k)
            for row_id, value in document_global.items()
        }
        global_sparse[active_k] = (query_codes, doc_codes)
        method_costs[f'p1_style_single_sparse_dot_k{active_k}'] = code_cost(
            query_codes,
            doc_codes,
        )
    signed_tokens: dict[int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
    positive_tokens: dict[int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
    pooled_tokens: dict[
        tuple[int, int],
        tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
    ] = {}
    for token_k in token_active_values:
        query_signed = {
            row_id: normalize_torch_rows(
                signed_topk(normalize_torch_rows(values), token_k),
            )
            for row_id, values in query_tokens.items()
        }
        doc_signed = {
            row_id: normalize_torch_rows(
                signed_topk(normalize_torch_rows(values), token_k),
            )
            for row_id, values in doc_tokens.items()
        }
        query_positive = {
            row_id: normalize_torch_rows(
                positive_topk(normalize_torch_rows(values), token_k),
            )
            for row_id, values in query_tokens.items()
        }
        doc_positive = {
            row_id: normalize_torch_rows(
                positive_topk(normalize_torch_rows(values), token_k),
            )
            for row_id, values in doc_tokens.items()
        }
        signed_tokens[token_k] = (query_signed, doc_signed)
        positive_tokens[token_k] = (query_positive, doc_positive)
        method_costs[f'sparse_maxsim_k{token_k}'] = code_cost(
            query_positive,
            doc_positive,
        )
        method_costs[f'signed_maxsim_k{token_k}'] = code_cost(
            query_signed,
            doc_signed,
        )
        for global_k in global_active_values:
            query_pooled_codes = {
                row_id: pooled_token_sparse_vector(
                    values,
                    token_active_k=token_k,
                    global_active_k=global_k,
                )
                for row_id, values in query_tokens.items()
            }
            doc_pooled_codes = {
                row_id: pooled_token_sparse_vector(
                    values,
                    token_active_k=token_k,
                    global_active_k=global_k,
                )
                for row_id, values in doc_tokens.items()
            }
            pooled_tokens[(token_k, global_k)] = (
                query_pooled_codes,
                doc_pooled_codes,
            )
            method_costs[
                f'joint_token_pool_dot_t{token_k}_k{global_k}'
            ] = {
                'mean_query_unique_atoms': float(global_k),
                'mean_document_unique_atoms': float(global_k),
                'mean_query_atom_occurrences': float(global_k),
                'mean_document_atom_occurrences': float(global_k),
            }
    parity_errors: list[float] = []
    for query in query_rows:
        query_code = global_sparse[global_active_values[0]][0][query.row_id]
        for doc_index in candidate_indices[query.row_id][:8]:
            doc_id = document_ids[doc_index]
            doc_code = global_sparse[global_active_values[0]][1][doc_id]
            exact = float(torch.dot(query_code, doc_code))
            reconstructed = exact_signed_maxsim_sparse_dot(query_code, doc_code)
            parity_errors.append(abs(exact - reconstructed))
    surfaces: dict[str, Any] = {}
    for surface_name, index_map in (
        ('dense_candidates', candidate_indices),
        ('qrels_augmented', augmented_indices),
    ):
        method_rows: dict[str, list[dict[str, float]]] = {}
        for query, query_root in zip(query_rows, query_matrix):
            indices = index_map[query.row_id]
            candidate_doc_ids = [document_ids[index] for index in indices]
            dense_scores = [
                float(document_matrix[index] @ query_root) for index in indices
            ]
            dense_ranking = rank_documents(candidate_doc_ids, dense_scores)
            score_rows: dict[str, list[float]] = {'exact_dense': dense_scores}
            cost_query_codes: dict[str, torch.Tensor] = {
                'exact_dense': query_global[query.row_id],
            }
            cost_doc_codes: dict[str, Mapping[str, torch.Tensor]] = {
                'exact_dense': document_global,
            }
            for active_k, (query_codes, doc_codes) in global_sparse.items():
                query_code = query_codes[query.row_id]
                method_name = f'p1_style_single_sparse_dot_k{active_k}'
                score_rows[method_name] = [
                    float(torch.dot(query_code, doc_codes[doc_id]))
                    for doc_id in candidate_doc_ids
                ]
                cost_query_codes[method_name] = query_code
                cost_doc_codes[method_name] = doc_codes
            for (token_k, global_k), (query_codes, doc_codes) in pooled_tokens.items():
                query_code = query_codes[query.row_id]
                method_name = f'joint_token_pool_dot_t{token_k}_k{global_k}'
                score_rows[method_name] = [
                    float(torch.dot(query_code, doc_codes[doc_id]))
                    for doc_id in candidate_doc_ids
                ]
                cost_query_codes[method_name] = query_code
                cost_doc_codes[method_name] = doc_codes
            query_dense = dense_query_tokens[query.row_id]
            score_rows['dense_token_maxsim'] = [
                standard_maxsim(
                    query_dense,
                    dense_doc_tokens[doc_id],
                )
                for doc_id in candidate_doc_ids
            ]
            cost_query_codes['dense_token_maxsim'] = query_dense
            cost_doc_codes['dense_token_maxsim'] = dense_doc_tokens
            for token_k, (query_codes, doc_codes) in positive_tokens.items():
                query_code = query_codes[query.row_id]
                method_name = f'sparse_maxsim_k{token_k}'
                score_rows[method_name] = [
                    standard_maxsim(query_code, doc_codes[doc_id])
                    for doc_id in candidate_doc_ids
                ]
                cost_query_codes[method_name] = query_code
                cost_doc_codes[method_name] = doc_codes
            for token_k, (query_codes, doc_codes) in signed_tokens.items():
                query_code = query_codes[query.row_id]
                method_name = f'signed_maxsim_k{token_k}'
                score_rows[method_name] = [
                    magnitude_routed_signed_maxsim(
                        query_code,
                        doc_codes[doc_id],
                    )
                    for doc_id in candidate_doc_ids
                ]
                cost_query_codes[method_name] = query_code
                cost_doc_codes[method_name] = doc_codes
            candidate_set = frozenset(candidate_doc_ids)
            for method_name, scores in score_rows.items():
                ranking = rank_documents(candidate_doc_ids, scores)
                metrics = query_metrics(
                    ranking[:args.ranking_k],
                    query.relevant_ids,
                    candidate_set,
                )
                metrics.update({
                    'dense_overlap_at_10': overlap_at(
                        ranking,
                        dense_ranking,
                        10,
                    ),
                    'dense_overlap_at_50': overlap_at(
                        ranking,
                        dense_ranking,
                        50,
                    ),
                    'dense_overlap_at_100': overlap_at(
                        ranking,
                        dense_ranking,
                        100,
                    ),
                    'dense_score_pearson': pearson(scores, dense_scores),
                })
                metrics.update(candidate_local_cost(
                    cost_query_codes[method_name],
                    [
                        cost_doc_codes[method_name][doc_id]
                        for doc_id in candidate_doc_ids
                    ],
                ))
                method_rows.setdefault(method_name, []).append(metrics)
        surfaces[surface_name] = {
            'methods': {
                name: summarize_method(rows)
                for name, rows in sorted(method_rows.items())
            },
        }
    interpretation = (
        'This run is a wiring smoke only; M1400 forbids capacity promotion '
        'from fewer than 25 held-out queries.'
        if len(query_rows) < 25
        else (
            'This is a capacity audit, not a trained-model result. Promotion '
            'requires an equal-cost Pareto improvement and a separate '
            'non-test frozen-root training gate.'
        )
    )
    payload = {
        'schema': 'ii42.m1401.signed_maxsim_capacity.v2',
        'config': json_config(args),
        'capacity_root': {
            'dimension': int(query_matrix.shape[1]),
            'model_id': args.model_id,
            'model_revision': args.model_revision,
            'source': 'recomputed_sentence_transformer',
        },
        'dataset': args.dataset,
        'document_count': len(document_rows),
        'query_count': len(query_rows),
        'source_root': {
            'dimensions': source_dimensions,
            'role': 'text_and_qrels_only_not_capacity_scores',
        },
        'token_document_count': len(candidate_docs),
        'root_parity': root_parity,
        'exact_signed_maxsim_parity': {
            'pair_count': len(parity_errors),
            'max_abs_error': max(parity_errors, default=0.0),
            'mean_abs_error': average(parity_errors),
        },
        'method_costs': method_costs,
        'surfaces': surfaces,
        'interpretation': interpretation,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    markdown_path = args.output_markdown or args.output_json.with_suffix('.md')
    write_markdown(markdown_path, payload)
    log(f'wrote {args.output_json}')
    log(f'wrote {markdown_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
