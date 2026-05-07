#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


TOKEN_RE = re.compile(r'[a-z0-9]+')


@dataclass
class EmbeddingRecord:
    record_id: str
    text: str
    embedding: list[float]
    relevant_ids: list[str] | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class LatentRecord:
    record_id: str
    dimensions: list[int]
    weights: list[float]
    norm: float
    metadata: dict[str, Any] | None = None


@dataclass
class TrainConfig:
    input_dim: int
    latent_dims: int
    active_dims: int
    normalize: str
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    ensure_dir(path.parent)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_vector(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return [float(x) for x in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value]
    text = str(value).strip()
    if not text:
        return []
    if text[0] in '[{' and text[-1] in ']}':
        text = text[1:-1]
    if not text:
        return []
    return [float(part) for part in text.split(',') if part.strip()]


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def load_embedding_records(path: Path) -> list[EmbeddingRecord]:
    records: list[EmbeddingRecord] = []
    for row in read_jsonl(path):
        record_id = row.get('id', row.get('record_id'))
        if record_id is None:
            raise ValueError(f'Missing record id in {path}: {row}')
        embedding = parse_vector(row.get('embedding'))
        records.append(
            EmbeddingRecord(
                record_id=str(record_id),
                text=str(row.get('text') or ''),
                embedding=embedding,
                relevant_ids=[
                    str(value)
                    for value in row.get('relevant_ids') or []
                ] or None,
                metadata=dict(row.get('metadata') or {}),
            )
        )
    return records


def write_embedding_records(
    path: Path,
    records: Sequence[EmbeddingRecord],
) -> int:
    return write_jsonl(
        path,
        (
            {
                'id': record.record_id,
                'text': record.text,
                'embedding': record.embedding,
                'relevant_ids': record.relevant_ids or [],
                'metadata': record.metadata or {},
            }
            for record in records
        ),
    )


def records_to_matrix(records: Sequence[EmbeddingRecord]) -> np.ndarray:
    if not records:
        raise ValueError('No records loaded.')
    dims = {len(record.embedding) for record in records}
    if len(dims) != 1:
        raise ValueError(f'Embedding dimensions are inconsistent: {dims}')
    if 0 in dims:
        raise ValueError('At least one record has an empty embedding.')
    return np.asarray([record.embedding for record in records], dtype=np.float32)


def load_latent_records(path: Path) -> list[LatentRecord]:
    records: list[LatentRecord] = []
    for row in read_jsonl(path):
        records.append(
            LatentRecord(
                record_id=str(row.get('id', row.get('record_id'))),
                dimensions=[int(value) for value in row['dimensions']],
                weights=[float(value) for value in row['weights']],
                norm=float(row.get('norm') or 0.0),
                metadata=dict(row.get('metadata') or {}),
            )
        )
    return records


def write_latent_records(
    path: Path,
    records: Sequence[LatentRecord],
) -> int:
    return write_jsonl(
        path,
        (
            {
                'id': record.record_id,
                'dimensions': record.dimensions,
                'weights': record.weights,
                'norm': record.norm,
                'metadata': record.metadata or {},
            }
            for record in records
        ),
    )


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def generate_synthetic_records(
    *,
    output_dir: Path,
    documents: int,
    queries: int,
    embedding_dim: int,
    clusters: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    centers = rng.normal(size=(clusters, embedding_dim)).astype(np.float32)
    centers = l2_normalize(centers)
    cluster_terms = [
        [
            f'topic{cluster}',
            f'concept{cluster}',
            f'latent{cluster}',
            f'signal{cluster}',
        ]
        for cluster in range(clusters)
    ]
    doc_records: list[EmbeddingRecord] = []
    docs_by_cluster: dict[int, list[str]] = {i: [] for i in range(clusters)}

    for index in range(documents):
        cluster = index % clusters
        noise = rng.normal(scale=0.08, size=embedding_dim).astype(np.float32)
        vector = centers[cluster] + noise
        vector = l2_normalize(vector.reshape(1, -1))[0]
        doc_id = f'doc-{index:05d}'
        docs_by_cluster[cluster].append(doc_id)
        terms = cluster_terms[cluster]
        distractor = cluster_terms[py_rng.randrange(clusters)][0]
        text = (
            f'{terms[0]} {terms[1]} {terms[2]} document {index} '
            f'with {terms[3]} and background {distractor}'
        )
        doc_records.append(
            EmbeddingRecord(
                record_id=doc_id,
                text=text,
                embedding=[float(x) for x in vector],
                metadata={'cluster': cluster},
            )
        )

    query_records: list[EmbeddingRecord] = []
    for index in range(queries):
        cluster = index % clusters
        noise = rng.normal(scale=0.06, size=embedding_dim).astype(np.float32)
        vector = centers[cluster] + noise
        vector = l2_normalize(vector.reshape(1, -1))[0]
        terms = cluster_terms[cluster]
        relevant_ids = docs_by_cluster[cluster]
        query_records.append(
            EmbeddingRecord(
                record_id=f'query-{index:05d}',
                text=f'{terms[1]} retrieval question about {terms[3]}',
                embedding=[float(x) for x in vector],
                relevant_ids=relevant_ids,
                metadata={'cluster': cluster},
            )
        )

    ensure_dir(output_dir)
    write_embedding_records(output_dir / 'documents.jsonl', doc_records)
    write_embedding_records(output_dir / 'queries.jsonl', query_records)
    write_jsonl(
        output_dir / 'qrels.jsonl',
        (
            {'query_id': query.record_id, 'relevant_ids': query.relevant_ids}
            for query in query_records
        ),
    )
    inventory = {
        'source': 'synthetic',
        'documents': documents,
        'queries': queries,
        'embedding_dim': embedding_dim,
        'clusters': clusters,
        'seed': seed,
        'paths': {
            'documents': str(output_dir / 'documents.jsonl'),
            'queries': str(output_dir / 'queries.jsonl'),
            'qrels': str(output_dir / 'qrels.jsonl'),
        },
    }
    write_json(output_dir / 'data_inventory.json', inventory)
    return inventory


class TopKSAE(nn.Module):
    def __init__(self, input_dim: int, latent_dims: int, active_dims: int):
        super().__init__()
        if active_dims <= 0:
            raise ValueError('active_dims must be positive.')
        if active_dims > latent_dims:
            raise ValueError('active_dims cannot exceed latent_dims.')
        self.input_dim = input_dim
        self.latent_dims = latent_dims
        self.active_dims = active_dims
        self.encoder = nn.Linear(input_dim, latent_dims)
        self.decoder = nn.Linear(latent_dims, input_dim)

    def encode_topk(self, x: torch.Tensor) -> torch.Tensor:
        activations = torch.relu(self.encoder(x))
        k = min(self.active_dims, activations.shape[-1])
        values, indices = torch.topk(activations, k=k, dim=-1)
        sparse = torch.zeros_like(activations)
        return sparse.scatter(dim=-1, index=indices, src=values)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sparse = self.encode_topk(x)
        return self.decoder(sparse), sparse


def train_topk_sae(
    embeddings: np.ndarray,
    config: TrainConfig,
    *,
    output_dir: Path,
    device: str = 'cpu',
) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if config.normalize == 'l2':
        embeddings = l2_normalize(embeddings)
    elif config.normalize != 'none':
        raise ValueError(f'Unsupported normalization: {config.normalize}')

    ensure_dir(output_dir)
    model = TopKSAE(
        input_dim=config.input_dim,
        latent_dims=config.latent_dims,
        active_dims=config.active_dims,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=1e-5,
    )
    tensor = torch.from_numpy(embeddings.astype(np.float32))
    dataset = TensorDataset(tensor)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )

    epoch_metrics: list[dict[str, float]] = []
    started = time.perf_counter()
    for epoch in range(config.epochs):
        losses: list[float] = []
        active_counts: list[float] = []
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, sparse = model(batch)
            recon_loss = torch.mean((reconstruction - batch) ** 2)
            activation_l1 = torch.mean(torch.abs(sparse))
            loss = recon_loss + 1.0e-4 * activation_l1
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            active = torch.count_nonzero(sparse, dim=1).float().mean()
            active_counts.append(float(active.detach().cpu()))
        epoch_metrics.append(
            {
                'epoch': float(epoch + 1),
                'loss': statistics.fmean(losses),
                'mean_active_dims': statistics.fmean(active_counts),
            }
        )

    payload = {
        'config': asdict(config),
        'state_dict': model.state_dict(),
    }
    torch.save(payload, output_dir / 'sae.pt')
    metrics = {
        'config': asdict(config),
        'epochs': epoch_metrics,
        'elapsed_seconds': time.perf_counter() - started,
        'final_loss': epoch_metrics[-1]['loss'] if epoch_metrics else None,
    }
    write_json(output_dir / 'training_metrics.json', metrics)
    write_json(output_dir / 'config.json', asdict(config))
    return metrics


def load_sae_model(model_dir: Path, *, device: str = 'cpu') -> TopKSAE:
    payload = torch.load(
        model_dir / 'sae.pt',
        map_location=torch.device(device),
        weights_only=False,
    )
    config = payload['config']
    model = TopKSAE(
        input_dim=int(config['input_dim']),
        latent_dims=int(config['latent_dims']),
        active_dims=int(config['active_dims']),
    ).to(device)
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model


def encode_latents(
    records: Sequence[EmbeddingRecord],
    model: TopKSAE,
    *,
    batch_size: int,
    normalize: str,
    device: str = 'cpu',
) -> list[LatentRecord]:
    embeddings = records_to_matrix(records)
    if normalize == 'l2':
        embeddings = l2_normalize(embeddings)
    elif normalize != 'none':
        raise ValueError(f'Unsupported normalization: {normalize}')

    latents: list[LatentRecord] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            end = min(start + batch_size, len(records))
            batch = torch.from_numpy(embeddings[start:end]).to(device)
            sparse = model.encode_topk(batch).detach().cpu().numpy()
            for offset, vector in enumerate(sparse):
                row = records[start + offset]
                nz = np.flatnonzero(vector > 0.0)
                weights = vector[nz].astype(np.float32)
                order = np.argsort(nz)
                dims = [int(nz[i]) for i in order]
                values = [float(weights[i]) for i in order]
                norm = float(np.linalg.norm(weights))
                latents.append(
                    LatentRecord(
                        record_id=row.record_id,
                        dimensions=dims,
                        weights=values,
                        norm=norm,
                        metadata=row.metadata,
                    )
                )
    return latents


def compute_idf(records: Sequence[LatentRecord]) -> dict[int, float]:
    doc_count = len(records)
    df: dict[int, int] = {}
    for record in records:
        for dim in set(record.dimensions):
            df[dim] = df.get(dim, 0) + 1
    return {
        dim: math.log((doc_count + 1.0) / (freq + 0.5)) + 1.0
        for dim, freq in df.items()
    }


def latent_density_report(records: Sequence[LatentRecord]) -> dict[str, Any]:
    counts = [len(record.dimensions) for record in records]
    norms = [record.norm for record in records]
    unique_dims = sorted({dim for record in records for dim in record.dimensions})
    return {
        'records': len(records),
        'unique_dimensions': len(unique_dims),
        'mean_active_dims': statistics.fmean(counts) if counts else 0.0,
        'max_active_dims': max(counts) if counts else 0,
        'mean_norm': statistics.fmean(norms) if norms else 0.0,
        'zero_vectors': sum(1 for count in counts if count == 0),
    }


def sparse_rankings(
    doc_records: Sequence[LatentRecord],
    query_records: Sequence[LatentRecord],
    *,
    top_k: int,
    score_mode: str,
) -> dict[str, list[tuple[str, float]]]:
    idf = compute_idf(doc_records)
    postings: dict[int, list[tuple[int, float]]] = {}
    for doc_index, record in enumerate(doc_records):
        norm = record.norm or 1.0
        for dim, weight in zip(record.dimensions, record.weights):
            adjusted = weight
            if score_mode in {'normalized_idf_dot', 'normalized_dot'}:
                adjusted = adjusted / norm
            postings.setdefault(dim, []).append((doc_index, adjusted))

    rankings: dict[str, list[tuple[str, float]]] = {}
    for query in query_records:
        scores: dict[int, float] = {}
        for dim, query_weight in zip(query.dimensions, query.weights):
            dim_idf = idf.get(dim, 1.0)
            if score_mode in {'dot', 'normalized_dot'}:
                dim_idf = 1.0
            elif score_mode not in {'idf_dot', 'normalized_idf_dot'}:
                raise ValueError(f'Unsupported score mode: {score_mode}')
            for doc_index, doc_weight in postings.get(dim, []):
                scores[doc_index] = (
                    scores.get(doc_index, 0.0)
                    + query_weight * doc_weight * dim_idf
                )
        ordered = sorted(
            (
                (doc_records[doc_index].record_id, score)
                for doc_index, score in scores.items()
            ),
            key=lambda item: (-item[1], item[0]),
        )
        rankings[query.record_id] = ordered[:top_k]
    return rankings


def dense_rankings(
    doc_records: Sequence[EmbeddingRecord],
    query_records: Sequence[EmbeddingRecord],
    *,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    doc_matrix = l2_normalize(records_to_matrix(doc_records))
    query_matrix = l2_normalize(records_to_matrix(query_records))
    doc_ids = [record.record_id for record in doc_records]
    rankings: dict[str, list[tuple[str, float]]] = {}
    for query, query_vector in zip(query_records, query_matrix):
        scores = doc_matrix @ query_vector
        order = np.argsort(-scores)[:top_k]
        rankings[query.record_id] = [
            (doc_ids[index], float(scores[index]))
            for index in order
        ]
    return rankings


def bm25_rankings(
    doc_records: Sequence[EmbeddingRecord],
    query_records: Sequence[EmbeddingRecord],
    *,
    top_k: int,
    k1: float = 1.2,
    b: float = 0.75,
) -> dict[str, list[tuple[str, float]]]:
    doc_tokens = [tokenize(record.text) for record in doc_records]
    query_tokens = [tokenize(record.text) for record in query_records]
    doc_count = len(doc_records)
    avg_len = statistics.fmean([len(tokens) for tokens in doc_tokens]) or 1.0
    df: dict[str, int] = {}
    term_freqs: list[dict[str, int]] = []
    for tokens in doc_tokens:
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        term_freqs.append(tf)
        for token in tf:
            df[token] = df.get(token, 0) + 1

    doc_ids = [record.record_id for record in doc_records]
    rankings: dict[str, list[tuple[str, float]]] = {}
    for query, tokens in zip(query_records, query_tokens):
        query_terms = set(tokens)
        scored: list[tuple[str, float]] = []
        for doc_id, doc_tf, doc_len in zip(doc_ids, term_freqs, doc_tokens):
            score = 0.0
            for term in query_terms:
                freq = doc_tf.get(term, 0)
                if freq == 0:
                    continue
                idf = math.log(
                    1.0
                    + (doc_count - df.get(term, 0) + 0.5)
                    / (df.get(term, 0) + 0.5)
                )
                denom = freq + k1 * (
                    1.0 - b + b * (len(doc_len) / avg_len)
                )
                score += idf * (freq * (k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        rankings[query.record_id] = scored[:top_k]
    return rankings


def qrels_from_queries(
    query_records: Sequence[EmbeddingRecord],
) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    for query in query_records:
        if query.relevant_ids:
            qrels[query.record_id] = set(query.relevant_ids)
    return qrels


def load_qrels(path: Path | None) -> dict[str, set[str]]:
    if path is None or not path.exists():
        return {}
    qrels: dict[str, set[str]] = {}
    for row in read_jsonl(path):
        query_id = str(row.get('query_id', row.get('id')))
        qrels[query_id] = {str(value) for value in row.get('relevant_ids', [])}
    return qrels


def evaluate_rankings(
    rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, set[str]],
    *,
    ks: Sequence[int],
) -> dict[str, Any]:
    if not qrels:
        return {'has_qrels': False}
    metrics: dict[str, Any] = {'has_qrels': True, 'queries': len(qrels)}
    for k in ks:
        recalls: list[float] = []
        reciprocal_ranks: list[float] = []
        for query_id, relevant in qrels.items():
            if not relevant:
                continue
            ranked = [doc_id for doc_id, _ in rankings.get(query_id, [])[:k]]
            hits = [doc_id for doc_id in ranked if doc_id in relevant]
            recalls.append(len(hits) / len(relevant))
            rr = 0.0
            for rank, doc_id in enumerate(ranked, start=1):
                if doc_id in relevant:
                    rr = 1.0 / rank
                    break
            reciprocal_ranks.append(rr)
        metrics[f'recall_at_{k}'] = (
            statistics.fmean(recalls) if recalls else 0.0
        )
        metrics[f'mrr_at_{k}'] = (
            statistics.fmean(reciprocal_ranks)
            if reciprocal_ranks
            else 0.0
        )
    return metrics


def ranking_overlap(
    left: dict[str, list[tuple[str, float]]],
    right: dict[str, list[tuple[str, float]]],
    *,
    k: int,
) -> dict[str, float]:
    overlaps: list[float] = []
    for query_id, left_rows in left.items():
        right_rows = right.get(query_id, [])
        if not left_rows or not right_rows:
            continue
        left_ids = {doc_id for doc_id, _ in left_rows[:k]}
        right_ids = {doc_id for doc_id, _ in right_rows[:k]}
        overlaps.append(len(left_ids & right_ids) / max(1, min(k, len(left_ids))))
    return {
        'queries': float(len(overlaps)),
        'mean_overlap': statistics.fmean(overlaps) if overlaps else 0.0,
    }


def write_rankings_jsonl(
    path: Path,
    rankings: dict[str, list[tuple[str, float]]],
) -> None:
    write_jsonl(
        path,
        (
            {
                'query_id': query_id,
                'ranking': [
                    {'id': doc_id, 'score': score}
                    for doc_id, score in rows
                ],
            }
            for query_id, rows in rankings.items()
        ),
    )


def render_summary_markdown(
    *,
    title: str,
    metrics: dict[str, Any],
    output_path: Path,
) -> None:
    lines = [f'# {title}', '']
    for section, payload in metrics.items():
        lines.append(f'## {section}')
        lines.append('')
        if isinstance(payload, dict):
            for key, value in payload.items():
                lines.append(f'- `{key}`: `{value}`')
        else:
            lines.append(f'- `{payload}`')
        lines.append('')
    ensure_dir(output_path.parent)
    output_path.write_text('\n'.join(lines), encoding='utf-8')
