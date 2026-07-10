#!/usr/bin/env python3
"""Run the bounded M1540A Latent Terms mechanism reproduction.

This is not a full reproduction of the 30B-token paper training run. It keeps
the M1520C backbone, training-token budget, and three canary corpora fixed, but
changes the representation and scoring mechanisms to the paper-aligned shape:
Top-K SAE reconstruction, tied initialization, sum pooling, square-root impact
transformation, and BM25 over latent features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from audit_m1520_ursi_posting_surface import (
    file_signature,
    load_qrels,
    load_rankings,
    mean_fields,
    percentile,
    positive_docs,
    quality_metrics,
    residual_metrics,
)
from build_m1520_ursi_codebook import (
    TextRow,
    batched,
    iter_text_rows,
    select_rows_by_hash,
)


SCHEMA = 'm1540a_latent_terms_mechanism_v1'
DEFAULT_QUERY_PREFIX = (
    'Represent this sentence for searching relevant passages: '
)


@dataclass(frozen=True)
class TrainConfig:
    latent_dims: int
    active_k: int
    max_tokens: int
    max_documents: int
    max_length: int
    hidden_batch_size: int
    train_batch_size: int
    epochs: int
    learning_rate: float
    seed: int


@dataclass(frozen=True)
class LatentRow:
    row_id: str
    values: dict[int, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-corpus', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--m1520-baseline', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,fiqa',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--latent-dims', type=int, default=32768)
    parser.add_argument('--active-k', type=int, default=16)
    parser.add_argument('--max-tokens', type=int, default=262144)
    parser.add_argument('--max-documents', type=int, default=4096)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--hidden-batch-size', type=int, default=16)
    parser.add_argument('--train-batch-size', type=int, default=2048)
    parser.add_argument('--encode-token-batch-size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--document-k', type=int, default=96)
    parser.add_argument('--query-k', type=int, default=24)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-k1', type=float, default=8.0)
    parser.add_argument('--bm25-b', type=float, default=0.7)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1540)
    parser.add_argument('--clearml-project', default='II42/M1540')
    parser.add_argument('--clearml-task', default='m1540a-latent-terms-smoke')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1540a] {message}', flush=True)


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def load_encoder(model_path: Path, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    model = AutoModel.from_pretrained(
        str(model_path),
        local_files_only=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def non_special_states(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    max_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_special_tokens_mask=True,
        return_tensors='pt',
    )
    special = encoded.pop('special_tokens_mask').bool()
    model_inputs = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        hidden = model(**model_inputs).last_hidden_state.float()
    attention = encoded['attention_mask'].bool().to(device)
    valid = attention & ~special.to(device)
    dense = functional.normalize(hidden[:, 0], dim=-1)
    return hidden, valid, dense


def collect_training_states(
    rows: Sequence[TextRow],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    config: TrainConfig,
) -> torch.Tensor:
    states: list[torch.Tensor] = []
    count = 0
    for batch in batched(rows, config.hidden_batch_size):
        hidden, valid, _dense = non_special_states(
            [row.text for row in batch],
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_length=config.max_length,
        )
        values = hidden[valid].to(dtype=torch.bfloat16, device='cpu')
        remaining = config.max_tokens - count
        if remaining <= 0:
            break
        values = values[:remaining]
        if values.numel():
            states.append(values.contiguous())
            count += len(values)
        if count >= config.max_tokens:
            break
    if not states:
        raise ValueError('no token states collected')
    result = torch.cat(states, dim=0)
    log(f'collected token states={len(result)} dim={result.shape[1]}')
    return result


class LatentTermsSAE(nn.Module):
    """Top-K SAE with transposed decoder initialization."""

    def __init__(
        self,
        input_dim: int,
        latent_dims: int,
        active_k: int,
        decoder_bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if not 0 < active_k <= latent_dims:
            raise ValueError('active_k must be in [1, latent_dims]')
        self.input_dim = input_dim
        self.latent_dims = latent_dims
        self.active_k = active_k
        self.encoder = nn.Linear(input_dim, latent_dims)
        self.decoder = nn.Linear(latent_dims, input_dim)
        nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5.0))
        with torch.no_grad():
            self.decoder.weight.copy_(
                functional.normalize(self.decoder.weight, dim=0)
            )
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()
            if decoder_bias is None:
                self.decoder.bias.zero_()
            else:
                self.decoder.bias.copy_(decoder_bias.float())

    def encode_topk(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        centered = inputs - self.decoder.bias
        dense = functional.relu(self.encoder(centered))
        values, indices = torch.topk(dense, self.active_k, dim=-1)
        return values, indices

    def sparse_code(self, inputs: torch.Tensor) -> torch.Tensor:
        values, indices = self.encode_topk(inputs)
        sparse = torch.zeros(
            (len(inputs), self.latent_dims),
            dtype=values.dtype,
            device=values.device,
        )
        return sparse.scatter(1, indices, values)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sparse = self.sparse_code(inputs)
        return self.decoder(sparse), sparse

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.decoder.weight.copy_(
            functional.normalize(self.decoder.weight, dim=0)
        )


def train_sae(
    states: torch.Tensor,
    *,
    config: TrainConfig,
    device: torch.device,
    task: Any | None,
) -> tuple[LatentTermsSAE, list[dict[str, float]]]:
    mean = states.float().mean(dim=0)
    model = LatentTermsSAE(
        input_dim=int(states.shape[1]),
        latent_dims=config.latent_dims,
        active_k=config.active_k,
        decoder_bias=mean,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=0.0,
    )
    generator = torch.Generator().manual_seed(config.seed)
    history: list[dict[str, float]] = []
    target_variance = states.float().var(dim=0).mean().clamp_min(1.0e-8)
    for epoch in range(config.epochs):
        order = torch.randperm(len(states), generator=generator)
        losses: list[float] = []
        cosines: list[float] = []
        usage = torch.zeros(config.latent_dims, dtype=torch.long)
        for offset in range(0, len(states), config.train_batch_size):
            indices = order[offset : offset + config.train_batch_size]
            batch = states[indices].float().to(device)
            reconstruction, sparse = model(batch)
            mse = functional.mse_loss(reconstruction, batch)
            loss = mse / target_variance.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.normalize_decoder()
            losses.append(float(loss.detach().cpu()))
            cosines.append(
                float(
                    functional.cosine_similarity(
                        reconstruction.detach(),
                        batch,
                        dim=-1,
                    ).mean().cpu()
                )
            )
            usage += (sparse.detach().cpu() > 0).sum(dim=0)
        metrics = {
            'epoch': float(epoch + 1),
            'normalized_mse': statistics.fmean(losses),
            'reconstruction_cosine': statistics.fmean(cosines),
            'active_feature_ratio': float((usage > 0).float().mean()),
            'dead_feature_ratio': float((usage == 0).float().mean()),
        }
        history.append(metrics)
        log(
            f"epoch={epoch + 1} nmse={metrics['normalized_mse']:.6f} "
            f"cos={metrics['reconstruction_cosine']:.6f} "
            f"active={metrics['active_feature_ratio']:.6f}"
        )
        if task is not None:
            logger = task.get_logger()
            for name, value in metrics.items():
                if name != 'epoch':
                    logger.report_scalar(
                        'train',
                        name,
                        value=value,
                        iteration=epoch + 1,
                    )
    return model, history


def clip_values(values: Mapping[int, float], active_k: int) -> dict[int, float]:
    positive = [(key, value) for key, value in values.items() if value > 0.0]
    if active_k > 0 and len(positive) > active_k:
        positive = sorted(positive, key=lambda item: (-item[1], item[0]))[
            :active_k
        ]
    return {key: value for key, value in positive}


@torch.no_grad()
def encode_rows(
    rows: Sequence[TextRow],
    *,
    kind: str,
    tokenizer: Any,
    encoder: Any,
    sae: LatentTermsSAE,
    device: torch.device,
    hidden_batch_size: int,
    token_batch_size: int,
    max_length: int,
    query_prefix: str,
) -> tuple[list[LatentRow], torch.Tensor]:
    if kind not in {'document', 'query'}:
        raise ValueError(f'unsupported kind: {kind}')
    latent_rows: list[LatentRow] = []
    dense_rows: list[torch.Tensor] = []
    for batch in batched(rows, hidden_batch_size):
        texts = [row.text for row in batch]
        if kind == 'query':
            texts = [f'{query_prefix}{text}' for text in texts]
        hidden, valid, dense = non_special_states(
            texts,
            tokenizer=tokenizer,
            model=encoder,
            device=device,
            max_length=max_length,
        )
        dense_rows.extend(dense.cpu())
        for row_index, row in enumerate(batch):
            states = hidden[row_index][valid[row_index]]
            pooled: dict[int, float] = defaultdict(float)
            for offset in range(0, len(states), token_batch_size):
                values, indices = sae.encode_topk(
                    states[offset : offset + token_batch_size].float()
                )
                for atom_values, atom_indices in zip(
                    values.cpu().tolist(),
                    indices.cpu().tolist(),
                    strict=True,
                ):
                    for atom, value in zip(
                        atom_indices,
                        atom_values,
                        strict=True,
                    ):
                        pooled[int(atom)] += float(value)
            transformed = {
                atom: math.sqrt(value)
                for atom, value in pooled.items()
                if value > 0.0
            }
            latent_rows.append(LatentRow(row.row_id, transformed))
    return latent_rows, torch.stack(dense_rows)


def build_postings(
    rows: Sequence[LatentRow],
    *,
    document_k: int,
) -> dict[str, Any]:
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    doc_lengths: list[float] = []
    active_counts: list[int] = []
    for ordinal, row in enumerate(rows):
        values = clip_values(row.values, document_k)
        doc_lengths.append(sum(values.values()))
        active_counts.append(len(values))
        for atom, value in values.items():
            postings[atom].append((ordinal, value))
    return {
        'doc_ids': [row.row_id for row in rows],
        'postings': postings,
        'doc_lengths': doc_lengths,
        'active_counts': active_counts,
        'avgdl': statistics.fmean(doc_lengths),
    }


def bm25_idf(document_frequency: int, document_count: int) -> float:
    return math.log(
        1.0
        + (document_count - document_frequency + 0.5)
        / (document_frequency + 0.5)
    )


def rank_latent_bm25(
    index: Mapping[str, Any],
    query: LatentRow,
    *,
    query_k: int,
    candidate_k: int,
    k1: float,
    b: float,
) -> dict[str, Any]:
    query_values = clip_values(query.values, query_k)
    document_count = len(index['doc_ids'])
    scores: dict[int, float] = defaultdict(float)
    touched_postings = 0
    for atom, query_weight in query_values.items():
        posting = index['postings'].get(atom, ())
        touched_postings += len(posting)
        idf = bm25_idf(len(posting), document_count)
        for ordinal, term_frequency in posting:
            length_norm = 1.0 - b + b * (
                index['doc_lengths'][ordinal] / max(index['avgdl'], 1.0e-8)
            )
            saturation = (
                term_frequency * (k1 + 1.0)
                / (term_frequency + k1 * length_norm)
            )
            scores[ordinal] += query_weight * idf * saturation
    ranking = sorted(
        scores,
        key=lambda ordinal: (-scores[ordinal], index['doc_ids'][ordinal]),
    )[:candidate_k]
    return {
        'ranking': [index['doc_ids'][ordinal] for ordinal in ranking],
        'touched': {index['doc_ids'][ordinal] for ordinal in scores},
        'touched_postings': touched_postings,
        'query_active': len(query_values),
    }


def rank_dense(
    documents: torch.Tensor,
    queries: torch.Tensor,
    doc_ids: Sequence[str],
    candidate_k: int,
) -> list[list[str]]:
    scores = queries @ documents.T
    rankings: list[list[str]] = []
    for row in scores:
        order = torch.argsort(row, descending=True, stable=True)[:candidate_k]
        rankings.append([doc_ids[int(index)] for index in order])
    return rankings


def aggregate_ranking_metrics(
    query_ids: Sequence[str],
    rankings: Sequence[Sequence[str]],
    qrels: Mapping[str, dict[str, float]],
    *,
    touched: Sequence[set[str]] | None = None,
) -> dict[str, float]:
    rows: list[dict[str, float]] = []
    for index, (query_id, ranking) in enumerate(
        zip(query_ids, rankings, strict=True)
    ):
        qrel = qrels.get(query_id)
        if not qrel:
            continue
        touched_docs = touched[index] if touched is not None else set(ranking)
        rows.append(quality_metrics(ranking, touched_docs, qrel))
    if not rows:
        raise ValueError('no evaluable query rankings')
    return mean_fields(rows)


def zipf_slope(index: Mapping[str, Any]) -> float:
    dfs = sorted(
        (len(posting) for posting in index['postings'].values()),
        reverse=True,
    )
    points = [(rank, df) for rank, df in enumerate(dfs, start=1) if df > 0]
    if len(points) < 2:
        return 0.0
    x_values = [math.log(rank) for rank, _df in points]
    y_values = [math.log(df) for _rank, df in points]
    x_mean = statistics.fmean(x_values)
    y_mean = statistics.fmean(y_values)
    denominator = sum((value - x_mean) ** 2 for value in x_values)
    if denominator <= 0.0:
        return 0.0
    return sum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(x_values, y_values, strict=True)
    ) / denominator


def index_metrics(index: Mapping[str, Any]) -> dict[str, float]:
    dfs = sorted(
        (len(posting) for posting in index['postings'].values()),
        reverse=True,
    )
    total = sum(dfs)
    head_count = max(1, math.ceil(32768 * 0.01))
    return {
        'active_features': float(len(dfs)),
        'postings_per_document_mean': statistics.fmean(
            index['active_counts']
        ),
        'postings_per_document_p95': percentile(
            index['active_counts'],
            0.95,
        ),
        'max_df_ratio': dfs[0] / len(index['doc_ids']) if dfs else 0.0,
        'head_1pct_posting_share': sum(dfs[:head_count]) / max(total, 1),
        'zipf_loglog_slope': zipf_slope(index),
    }


def evaluate_latent_surface(
    documents: Sequence[LatentRow],
    queries: Sequence[LatentRow],
    *,
    qrels: Mapping[str, dict[str, float]],
    bm25_rankings: Mapping[str, list[str]],
    dense_rankings: Mapping[str, list[str]],
    document_k: int,
    query_k: int,
    candidate_k: int,
    k1: float,
    b: float,
) -> dict[str, Any]:
    index = build_postings(documents, document_k=document_k)
    ranking_rows: list[list[str]] = []
    touched_rows: list[set[str]] = []
    touch_ratios: list[float] = []
    touched_postings: list[int] = []
    query_active: list[int] = []
    residual_rows: list[dict[str, int | float]] = []
    for query in queries:
        result = rank_latent_bm25(
            index,
            query,
            query_k=query_k,
            candidate_k=candidate_k,
            k1=k1,
            b=b,
        )
        ranking_rows.append(result['ranking'])
        touched_rows.append(result['touched'])
        touch_ratios.append(len(result['touched']) / len(documents))
        touched_postings.append(result['touched_postings'])
        query_active.append(result['query_active'])
        qrel = qrels.get(query.row_id)
        if (
            qrel
            and query.row_id in bm25_rankings
            and query.row_id in dense_rankings
        ):
            residual_rows.append(
                residual_metrics(
                    positive_docs(qrel),
                    set(result['ranking']),
                    bm25_rankings[query.row_id],
                    dense_rankings[query.row_id],
                    candidate_k,
                )
            )
    quality = aggregate_ranking_metrics(
        [query.row_id for query in queries],
        ranking_rows,
        qrels,
        touched=touched_rows,
    )
    recoverable = sum(
        int(row['dense_recoverable_bm25_miss']) for row in residual_rows
    )
    recovered = sum(
        int(row['semantic_recovered_bm25_miss']) for row in residual_rows
    )
    return {
        'config': {
            'document_k': document_k,
            'query_k': query_k,
            'candidate_k': candidate_k,
            'bm25_k1': k1,
            'bm25_b': b,
        },
        'index': index_metrics(index),
        'summary': {
            'quality': quality,
            'query_active_mean': statistics.fmean(query_active),
            'query_active_p95': percentile(query_active, 0.95),
            'touch_ratio_mean': statistics.fmean(touch_ratios),
            'touch_ratio_p95': percentile(touch_ratios, 0.95),
            'touched_postings_mean': statistics.fmean(touched_postings),
            'residual': {
                'dense_recoverable_bm25_miss': recoverable,
                'semantic_recovered_bm25_miss': recovered,
                'residual_recovery_micro': (
                    recovered / recoverable if recoverable else 0.0
                ),
            },
        },
    }


def baseline_dataset_map(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {str(row['dataset']): row for row in payload['datasets']}


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    encoder: Any,
    sae: LatentTermsSAE,
    device: torch.device,
    m1520: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    dataset_root = args.data_root / dataset
    references = args.reference_root / dataset
    documents = list(
        iter_text_rows(dataset_root / 'documents.jsonl', allow_empty=True)
    )
    queries_all = list(iter_text_rows(dataset_root / 'queries.jsonl'))
    qrels = load_qrels(references / 'quality_qrels.json', dataset)
    queries = [row for row in queries_all if row.row_id in qrels]
    bm25_rankings = load_rankings(references / 'bm25_rankings.jsonl', dataset)
    dense_rankings = load_rankings(references / 'dense_rankings.jsonl', dataset)
    log(f'encoding dataset={dataset} docs={len(documents)} queries={len(queries)}')
    latent_documents, dense_documents = encode_rows(
        documents,
        kind='document',
        tokenizer=tokenizer,
        encoder=encoder,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        token_batch_size=args.encode_token_batch_size,
        max_length=args.max_length,
        query_prefix=args.query_prefix,
    )
    latent_queries, dense_queries = encode_rows(
        queries,
        kind='query',
        tokenizer=tokenizer,
        encoder=encoder,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        token_batch_size=args.encode_token_batch_size,
        max_length=args.query_max_length,
        query_prefix=args.query_prefix,
    )
    exact_dense = rank_dense(
        dense_documents,
        dense_queries,
        [row.row_id for row in documents],
        args.candidate_k,
    )
    exact_dense_metrics = aggregate_ranking_metrics(
        [row.row_id for row in queries],
        exact_dense,
        qrels,
    )
    reference_dense_metrics = aggregate_ranking_metrics(
        [row.row_id for row in queries],
        [dense_rankings[row.row_id] for row in queries],
        qrels,
    )
    reference_bm25_metrics = aggregate_ranking_metrics(
        [row.row_id for row in queries],
        [bm25_rankings[row.row_id] for row in queries],
        qrels,
    )
    full = evaluate_latent_surface(
        latent_documents,
        latent_queries,
        qrels=qrels,
        bm25_rankings=bm25_rankings,
        dense_rankings=dense_rankings,
        document_k=0,
        query_k=0,
        candidate_k=args.candidate_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    bounded = evaluate_latent_surface(
        latent_documents,
        latent_queries,
        qrels=qrels,
        bm25_rankings=bm25_rankings,
        dense_rankings=dense_rankings,
        document_k=args.document_k,
        query_k=args.query_k,
        candidate_k=args.candidate_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(queries),
        'reference_bm25': reference_bm25_metrics,
        'reference_dense': reference_dense_metrics,
        'exact_bge_dense': exact_dense_metrics,
        'latent_full': full,
        'latent_bounded': bounded,
        'm1520c': m1520[dataset],
    }


def gate_results(
    datasets: Sequence[dict[str, Any]],
    training: Sequence[dict[str, float]],
) -> dict[str, Any]:
    source_passes = 0
    cost_passes = 0
    rows: list[dict[str, Any]] = []
    for row in datasets:
        name = row['dataset']
        full_quality = row['latent_full']['summary']['quality']
        bounded = row['latent_bounded']['summary']
        old_metrics = row['m1520c']['metrics']
        old_recovery = float(old_metrics['residual_recovery'])
        recovery = float(bounded['residual']['residual_recovery_micro'])
        source_floor = (
            full_quality['candidate_upper_bound']
            >= 0.80 * row['exact_bge_dense']['candidate_upper_bound']
        )
        source_improves = recovery >= old_recovery + 0.05
        source_pass = source_floor and source_improves
        cost_pass = (
            bounded['touch_ratio_mean'] <= 0.30
            and recovery >= 0.50
        )
        source_passes += int(source_pass)
        cost_passes += int(cost_pass)
        rows.append(
            {
                'dataset': name,
                'source_floor': source_floor,
                'residual_improvement': source_improves,
                'source_pass': source_pass,
                'cost_pass': cost_pass,
            }
        )
    final_train = training[-1]
    train_healthy = (
        final_train['reconstruction_cosine'] >= 0.75
        and final_train['active_feature_ratio'] >= 0.25
    )
    source_gate = source_passes >= 2 and train_healthy
    cost_gate = cost_passes >= 2
    return {
        'training_healthy': train_healthy,
        'source_dataset_passes': source_passes,
        'cost_dataset_passes': cost_passes,
        'source_gate': source_gate,
        'cost_gate': cost_gate,
        'scale_authorized': source_gate and cost_gate,
        'datasets': rows,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1540A Latent Terms Mechanism Smoke',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Training',
        '',
        '| Epoch | nMSE | Recon cosine | Active features | Dead features |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['training']['history']:
        lines.append(
            f"| {int(row['epoch'])} | {row['normalized_mse']:.6f} | "
            f"{row['reconstruction_cosine']:.6f} | "
            f"{row['active_feature_ratio']:.6f} | "
            f"{row['dead_feature_ratio']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## Canary Matrix',
            '',
            '| Dataset | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB | Touch | Residual |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset in payload['datasets']:
        for source in ('reference_bm25', 'reference_dense', 'exact_bge_dense'):
            metrics = dataset[source]
            lines.append(
                f"| {dataset['dataset']} | {source} | "
                f"{metrics['ndcg_at_10']:.6f} | {metrics['map_at_100']:.6f} | "
                f"{metrics['recall_at_100']:.6f} | {metrics['mrr_at_20']:.6f} | "
                f"{metrics['candidate_upper_bound']:.6f} | - | - |"
            )
        for source in ('latent_full', 'latent_bounded'):
            summary = dataset[source]['summary']
            metrics = summary['quality']
            lines.append(
                f"| {dataset['dataset']} | {source} | "
                f"{metrics['ndcg_at_10']:.6f} | {metrics['map_at_100']:.6f} | "
                f"{metrics['recall_at_100']:.6f} | {metrics['mrr_at_20']:.6f} | "
                f"{metrics['candidate_upper_bound']:.6f} | "
                f"{summary['touch_ratio_mean']:.6f} | "
                f"{summary['residual']['residual_recovery_micro']:.6f} |"
            )
    gate = payload['gate']
    lines.extend(
        [
            '',
            '## Gate',
            '',
            f"- Training healthy: `{gate['training_healthy']}`.",
            f"- Source passes: `{gate['source_dataset_passes']}/3`.",
            f"- Cost passes: `{gate['cost_dataset_passes']}/3`.",
            f"- Scale authorized: `{gate['scale_authorized']}`.",
            '',
            'The run is a bounded mechanism test, not a reproduction of the ',
            'paper\'s 30B-token training scale. Qrels are evaluation-only.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def save_checkpoint(
    model: LatentTermsSAE,
    config: TrainConfig,
    path: Path,
) -> None:
    torch.save(
        {
            'schema': SCHEMA,
            'config': asdict(config),
            'state_dict': {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
        },
        path,
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    task = init_clearml(args)
    device = resolve_device(args.device)
    config = TrainConfig(
        latent_dims=args.latent_dims,
        active_k=args.active_k,
        max_tokens=args.max_tokens,
        max_documents=args.max_documents,
        max_length=args.max_length,
        hidden_batch_size=args.hidden_batch_size,
        train_batch_size=args.train_batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    tokenizer, encoder = load_encoder(args.model_path, device)
    train_rows = select_rows_by_hash(
        args.train_corpus,
        config.max_documents,
        config.seed,
    )
    states = collect_training_states(
        train_rows,
        tokenizer=tokenizer,
        model=encoder,
        device=device,
        config=config,
    )
    started = time.perf_counter()
    sae, history = train_sae(
        states,
        config=config,
        device=device,
        task=task,
    )
    checkpoint = args.output_dir / 'm1540a_sae.pt'
    save_checkpoint(sae, config, checkpoint)
    m1520 = baseline_dataset_map(args.m1520_baseline)
    datasets = [value for value in args.datasets.split(',') if value]
    dataset_rows = [
        evaluate_dataset(
            dataset,
            args=args,
            tokenizer=tokenizer,
            encoder=encoder,
            sae=sae,
            device=device,
            m1520=m1520,
        )
        for dataset in datasets
    ]
    gate = gate_results(dataset_rows, history)
    decision = 'scale' if gate['scale_authorized'] else 'stop_at_smoke'
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'qrels_usage': 'evaluation_only',
        'paper_boundary': 'mechanism_smoke_not_30b_token_reproduction',
        'config': asdict(config),
        'inputs': {
            'model_config': file_signature(args.model_path / 'config.json'),
            'train_corpus': file_signature(args.train_corpus),
            'm1520_baseline': file_signature(args.m1520_baseline),
        },
        'training': {
            'tokens': len(states),
            'history': history,
            'elapsed_seconds': time.perf_counter() - started,
            'checkpoint': {
                **(file_signature(checkpoint) or {}),
                'sha256': sha256(checkpoint),
            },
        },
        'datasets': dataset_rows,
        'gate': gate,
    }
    json_path = args.output_dir / 'summary.json'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, args.output_dir / 'summary.md')
    log(f'wrote {json_path} decision={decision}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
