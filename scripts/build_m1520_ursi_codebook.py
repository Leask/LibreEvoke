#!/usr/bin/env python3
"""Fit and apply the qrels-free M1520 URSI semantic codebook."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import random
from collections import Counter
from heapq import heapify, heappop, heappush
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional


SCHEMA = 'm1520_ursi_hierarchical_codebook_v1'
ENCODING_SCHEMA = 'm1520_ursi_codebook_postings_v1'


@dataclass(frozen=True)
class TextRow:
    row_id: str
    text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    fit = subparsers.add_parser('fit')
    fit.add_argument('--model-path', type=Path, required=True)
    fit.add_argument('--corpus', type=Path, required=True)
    fit.add_argument('--output', type=Path, required=True)
    fit.add_argument('--device', default='cuda')
    fit.add_argument('--max-documents', type=int, default=4096)
    fit.add_argument('--max-tokens', type=int, default=262144)
    fit.add_argument('--max-length', type=int, default=256)
    fit.add_argument('--batch-size', type=int, default=16)
    fit.add_argument('--background-components', type=int, default=8)
    fit.add_argument('--background-quantile', type=float, default=0.20)
    fit.add_argument('--lexical-background-df', type=float, default=0.20)
    fit.add_argument('--coarse-clusters', type=int, default=256)
    fit.add_argument('--fine-clusters', type=int, default=128)
    fit.add_argument('--coarse-iterations', type=int, default=15)
    fit.add_argument('--fine-iterations', type=int, default=8)
    fit.add_argument('--assignment-chunk', type=int, default=8192)
    fit.add_argument('--seed', type=int, default=1520)

    encode = subparsers.add_parser('encode')
    encode.add_argument('--model-path', type=Path, required=True)
    encode.add_argument('--codebook', type=Path, required=True)
    encode.add_argument('--input', type=Path, required=True)
    encode.add_argument('--output', type=Path, required=True)
    encode.add_argument('--kind', choices=('document', 'query'), required=True)
    encode.add_argument('--device', default='cuda')
    encode.add_argument('--max-length', type=int, default=256)
    encode.add_argument('--batch-size', type=int, default=16)
    encode.add_argument('--top-k', type=int, required=True)
    encode.add_argument('--df-from-documents', type=Path)
    encode.add_argument('--limit', type=int, default=0)
    return parser.parse_args()


def stable_hash(value: str, seed: int) -> int:
    digest = hashlib.blake2b(
        f'{seed}:{value}'.encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, 'big')


def row_text(payload: dict[str, Any]) -> str:
    return str(payload.get('text') or payload.get('text_content') or '').strip()


def parse_text_row(
    payload: dict[str, Any],
    path: Path,
    *,
    allow_empty: bool = False,
) -> TextRow:
    row_id = str(payload.get('id') or payload.get('query_id') or '')
    text = row_text(payload)
    if not row_id:
        raise ValueError(f'{path}: row is missing id')
    if not text and not allow_empty:
        raise ValueError(f'{path}: row {row_id} has empty text')
    return TextRow(row_id=row_id, text=text)


def iter_text_rows(
    path: Path,
    limit: int = 0,
    *,
    allow_empty: bool = False,
) -> Iterator[TextRow]:
    seen = 0
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if limit > 0 and seen >= limit:
                return
            if not line.strip():
                continue
            yield parse_text_row(
                json.loads(line),
                path,
                allow_empty=allow_empty,
            )
            seen += 1


def select_rows_by_hash(
    path: Path,
    max_documents: int,
    seed: int,
) -> list[TextRow]:
    if max_documents <= 0:
        raise ValueError('max_documents must be positive')
    heap: list[tuple[int, str, TextRow]] = []
    for row in iter_text_rows(path):
        score = stable_hash(row.row_id, seed)
        entry = (-score, row.row_id, row)
        if len(heap) < max_documents:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    selected = [(-negative, row_id, row) for negative, row_id, row in heap]
    selected.sort(key=lambda item: (item[0], item[1]))
    return [row for _score, _row_id, row in selected]


def batched(rows: Sequence[TextRow], size: int) -> Iterator[list[TextRow]]:
    for offset in range(0, len(rows), size):
        yield list(rows[offset : offset + size])


def load_encoder(model_path: Path, device: torch.device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        str(model_path),
        local_files_only=True,
        torch_dtype=torch.bfloat16 if device.type == 'cuda' else torch.float32,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


def collect_token_states(
    rows: Sequence[TextRow],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int,
    max_length: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, Counter[int], int]:
    vectors: list[torch.Tensor] = []
    token_ids: list[torch.Tensor] = []
    document_frequency: Counter[int] = Counter()
    documents_used = 0
    token_count = 0
    for batch in batched(rows, batch_size):
        encoded = tokenizer(
            [row.text for row in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
            return_tensors='pt',
        )
        special = encoded.pop('special_tokens_mask').bool()
        model_inputs = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**model_inputs).last_hidden_state.float().cpu()
        attention = encoded['attention_mask'].bool()
        ids = encoded['input_ids']
        for row_index in range(len(batch)):
            mask = attention[row_index] & ~special[row_index]
            row_ids = ids[row_index][mask]
            row_vectors = hidden[row_index][mask]
            remaining = max_tokens - token_count
            if remaining <= 0:
                break
            if len(row_ids) > remaining:
                row_ids = row_ids[:remaining]
                row_vectors = row_vectors[:remaining]
            if len(row_ids) == 0:
                continue
            vectors.append(row_vectors.contiguous())
            token_ids.append(row_ids.contiguous())
            document_frequency.update(set(int(value) for value in row_ids))
            documents_used += 1
            token_count += len(row_ids)
        if token_count >= max_tokens:
            break
    if not vectors:
        raise ValueError('no token states collected')
    return (
        torch.cat(vectors, dim=0),
        torch.cat(token_ids, dim=0),
        document_frequency,
        documents_used,
    )


def residualize(
    vectors: torch.Tensor,
    mean: torch.Tensor,
    components: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    centered = vectors - mean
    if components.numel():
        centered = centered - (centered @ components) @ components.T
    centered_norm = torch.linalg.vector_norm(vectors - mean, dim=1)
    residual_norm = torch.linalg.vector_norm(centered, dim=1)
    energy_ratio = residual_norm / centered_norm.clamp_min(1.0e-8)
    normalized = functional.normalize(centered, dim=1)
    return normalized, energy_ratio


def fit_background(
    vectors: torch.Tensor,
    token_ids: torch.Tensor,
    document_frequency: Counter[int],
    documents_used: int,
    *,
    components: int,
    background_quantile: float,
    lexical_background_df: float,
    device: torch.device,
) -> dict[str, Any]:
    if not 0.0 <= background_quantile < 1.0:
        raise ValueError('background_quantile must be in [0, 1)')
    if not 0.0 <= lexical_background_df <= 1.0:
        raise ValueError('lexical_background_df must be in [0, 1]')
    values = vectors.to(device)
    mean = values.mean(dim=0, keepdim=True)
    centered = values - mean
    component_count = min(components, centered.shape[1], centered.shape[0] - 1)
    if component_count > 0:
        _u, _s, basis = torch.pca_lowrank(
            centered,
            q=component_count,
            center=False,
            niter=3,
        )
    else:
        basis = torch.empty(
            (centered.shape[1], 0),
            device=device,
            dtype=centered.dtype,
        )
    normalized, energy_ratio = residualize(values, mean, basis)
    energy_threshold = float(
        torch.quantile(energy_ratio, background_quantile).item()
    )
    common_token_ids = sorted(
        token_id
        for token_id, count in document_frequency.items()
        if count / max(documents_used, 1) >= lexical_background_df
    )
    common = torch.zeros(len(token_ids), dtype=torch.bool)
    common_values = set(common_token_ids)
    for offset, token_id in enumerate(token_ids.tolist()):
        common[offset] = int(token_id) in common_values
    semantic_mask = (~common.to(device)) & (energy_ratio > energy_threshold)
    return {
        'mean': mean.squeeze(0).cpu(),
        'components': basis.cpu(),
        'energy_threshold': energy_threshold,
        'common_token_ids': common_token_ids,
        'normalized_semantic': normalized[semantic_mask],
        'semantic_mask': semantic_mask.cpu(),
        'semantic_token_ratio': float(semantic_mask.float().mean().item()),
    }


def assign_centroids(
    vectors: torch.Tensor,
    centroids: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assignments: list[torch.Tensor] = []
    similarities: list[torch.Tensor] = []
    for offset in range(0, len(vectors), chunk_size):
        scores = vectors[offset : offset + chunk_size] @ centroids.T
        values, indices = scores.max(dim=1)
        assignments.append(indices)
        similarities.append(values)
    return torch.cat(assignments), torch.cat(similarities)


def initialize_spherical_centroids(
    vectors: torch.Tensor,
    clusters: int,
    generator: torch.Generator,
    *,
    candidate_limit: int = 8192,
) -> torch.Tensor:
    """Seed diverse directions without a full vectors-by-clusters matrix."""
    candidate_count = min(len(vectors), candidate_limit)
    indices = torch.randperm(
        len(vectors),
        generator=generator,
        device=vectors.device,
    )[:candidate_count]
    candidates = vectors[indices]
    selected = [0]
    best_similarity = candidates @ candidates[0]
    best_similarity[0] = torch.inf
    while len(selected) < min(clusters, candidate_count):
        next_index = int(best_similarity.argmin().item())
        selected.append(next_index)
        similarity = candidates @ candidates[next_index]
        best_similarity = torch.maximum(best_similarity, similarity)
        best_similarity[selected] = torch.inf
    centroids = candidates[selected]
    if len(centroids) < clusters:
        extra = torch.randint(
            len(vectors),
            (clusters - len(centroids),),
            generator=generator,
            device=vectors.device,
        )
        centroids = torch.cat((centroids, vectors[extra]), dim=0)
    return functional.normalize(centroids, dim=1)


def spherical_kmeans(
    vectors: torch.Tensor,
    clusters: int,
    iterations: int,
    *,
    seed: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError('vectors must be a non-empty matrix')
    if clusters <= 0 or iterations <= 0:
        raise ValueError('clusters and iterations must be positive')
    generator = torch.Generator(device=vectors.device)
    generator.manual_seed(seed)
    centroids = initialize_spherical_centroids(
        vectors,
        clusters,
        generator,
    )
    assignments = torch.zeros(
        len(vectors),
        dtype=torch.long,
        device=vectors.device,
    )
    for _iteration in range(iterations):
        assignments, similarities = assign_centroids(
            vectors,
            centroids,
            chunk_size,
        )
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assignments, vectors)
        counts = torch.bincount(assignments, minlength=clusters)
        empty = counts == 0
        if empty.any():
            replacement_count = int(empty.sum())
            replacement_order = similarities.argsort()
            repeats = math.ceil(replacement_count / len(replacement_order))
            replacements = replacement_order.repeat(repeats)[
                :replacement_count
            ]
            sums[empty] = vectors[replacements]
        centroids = functional.normalize(sums, dim=1)
    assignments, similarities = assign_centroids(
        vectors,
        centroids,
        chunk_size,
    )
    counts = torch.bincount(assignments, minlength=clusters)
    return (
        centroids,
        assignments,
        {
            'mean_similarity': float(similarities.mean().item()),
            'empty_clusters': int((counts == 0).sum().item()),
            'min_cluster_size': int(counts.min().item()),
            'max_cluster_size': int(counts.max().item()),
        },
    )


def allocate_fine_clusters(
    cluster_sizes: Sequence[int],
    total_clusters: int,
) -> list[int]:
    """Allocate concepts proportionally while never exceeding observations."""
    if not cluster_sizes or any(size <= 0 for size in cluster_sizes):
        raise ValueError('coarse clusters must all contain observations')
    if total_clusters < len(cluster_sizes):
        raise ValueError('total clusters cannot cover every coarse cluster')
    if total_clusters > sum(cluster_sizes):
        raise ValueError('total clusters exceed semantic observations')
    allocations = [1 for _size in cluster_sizes]
    total_observations = sum(cluster_sizes)
    ideal = [
        total_clusters * size / total_observations for size in cluster_sizes
    ]
    heap = [
        (allocations[cluster_id] - ideal[cluster_id], cluster_id)
        for cluster_id, size in enumerate(cluster_sizes)
        if size > 1
    ]
    heapify(heap)
    remaining = total_clusters - len(cluster_sizes)
    while remaining:
        if not heap:
            raise ValueError('fine-cluster capacity exhausted')
        _load, cluster_id = heappop(heap)
        allocations[cluster_id] += 1
        remaining -= 1
        if allocations[cluster_id] < cluster_sizes[cluster_id]:
            heappush(
                heap,
                (
                    allocations[cluster_id] - ideal[cluster_id],
                    cluster_id,
                ),
            )
    return allocations


def fit_hierarchical_codebook(
    vectors: torch.Tensor,
    *,
    coarse_clusters: int,
    fine_clusters: int,
    coarse_iterations: int,
    fine_iterations: int,
    seed: int,
    chunk_size: int,
) -> dict[str, Any]:
    coarse, assignments, coarse_stats = spherical_kmeans(
        vectors,
        coarse_clusters,
        coarse_iterations,
        seed=seed,
        chunk_size=chunk_size,
    )
    cluster_sizes = torch.bincount(
        assignments,
        minlength=coarse_clusters,
    ).tolist()
    fine_allocations = allocate_fine_clusters(
        cluster_sizes,
        coarse_clusters * fine_clusters,
    )
    fine_rows: list[torch.Tensor] = []
    fine_offsets = [0]
    fine_stats: list[dict[str, float]] = []
    for coarse_id in range(coarse_clusters):
        subset = vectors[assignments == coarse_id]
        fine, _fine_assignments, stats = spherical_kmeans(
            subset,
            fine_allocations[coarse_id],
            fine_iterations,
            seed=seed + coarse_id + 1,
            chunk_size=chunk_size,
        )
        fine_rows.append(fine)
        fine_offsets.append(fine_offsets[-1] + len(fine))
        fine_stats.append(stats)
    return {
        'coarse_centroids': coarse,
        'fine_centroids': torch.cat(fine_rows),
        'fine_offsets': torch.tensor(fine_offsets, dtype=torch.long),
        'fine_cluster_counts': fine_allocations,
        'coarse_stats': coarse_stats,
        'fine_empty_clusters': sum(
            int(row['empty_clusters']) for row in fine_stats
        ),
        'fine_mean_similarity': statistics_mean(
            [float(row['mean_similarity']) for row in fine_stats]
        ),
    }


def statistics_mean(values: Sequence[float]) -> float:
    return sum(values) / max(len(values), 1)


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
        'sha256': digest.hexdigest(),
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_fit(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device(args.device)
    rows = select_rows_by_hash(
        args.corpus,
        args.max_documents,
        args.seed,
    )
    tokenizer, model = load_encoder(args.model_path, device)
    vectors, token_ids, token_df, documents_used = collect_token_states(
        rows,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_tokens=args.max_tokens,
    )
    background = fit_background(
        vectors,
        token_ids,
        token_df,
        documents_used,
        components=args.background_components,
        background_quantile=args.background_quantile,
        lexical_background_df=args.lexical_background_df,
        device=device,
    )
    semantic = background.pop('normalized_semantic')
    background.pop('semantic_mask')
    codebook = fit_hierarchical_codebook(
        semantic,
        coarse_clusters=args.coarse_clusters,
        fine_clusters=args.fine_clusters,
        coarse_iterations=args.coarse_iterations,
        fine_iterations=args.fine_iterations,
        seed=args.seed,
        chunk_size=args.assignment_chunk,
    )
    payload = {
        'schema': SCHEMA,
        'config': {
            'model_path': str(args.model_path.resolve()),
            'max_documents': args.max_documents,
            'max_tokens': args.max_tokens,
            'max_length': args.max_length,
            'background_components': args.background_components,
            'background_quantile': args.background_quantile,
            'lexical_background_df': args.lexical_background_df,
            'coarse_clusters': args.coarse_clusters,
            'fine_clusters': args.fine_clusters,
            'coarse_iterations': args.coarse_iterations,
            'fine_iterations': args.fine_iterations,
            'seed': args.seed,
            'qrels_used': False,
        },
        'source': {
            'corpus': file_signature(args.corpus),
            'model_config': file_signature(args.model_path / 'config.json'),
        },
        'fit': {
            'documents_used': documents_used,
            'tokens_collected': len(vectors),
            'semantic_tokens': len(semantic),
            'semantic_token_ratio': background['semantic_token_ratio'],
            'common_token_count': len(background['common_token_ids']),
            'coarse_stats': codebook['coarse_stats'],
            'fine_empty_clusters': codebook['fine_empty_clusters'],
            'fine_mean_similarity': codebook['fine_mean_similarity'],
            'fine_cluster_count_min': min(
                codebook['fine_cluster_counts']
            ),
            'fine_cluster_count_max': max(
                codebook['fine_cluster_counts']
            ),
            'concepts': sum(codebook['fine_cluster_counts']),
        },
        'mean': background['mean'],
        'background_components': background['components'],
        'background_energy_threshold': background['energy_threshold'],
        'common_token_ids': background['common_token_ids'],
        'coarse_centroids': codebook['coarse_centroids'].half().cpu(),
        'fine_centroids': codebook['fine_centroids'].half().cpu(),
        'fine_offsets': codebook['fine_offsets'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, args.output)
    summary = {
        'schema': SCHEMA,
        'config': payload['config'],
        'source': payload['source'],
        'fit': payload['fit'],
        'artifact': file_signature(args.output),
    }
    args.output.with_suffix('.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def load_document_frequency(path: Path) -> tuple[Counter[str], int]:
    counts: Counter[str] = Counter()
    documents = 0
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            keys = payload.get('keys', payload.get('dimensions'))
            if not isinstance(keys, list):
                raise ValueError(f'{path}: posting row is missing keys')
            counts.update(set(str(value) for value in keys))
            documents += 1
    return counts, documents


def assign_hierarchical(
    vectors: torch.Tensor,
    coarse: torch.Tensor,
    fine: torch.Tensor,
    fine_offsets: torch.Tensor,
    chunk_size: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    coarse_ids, _coarse_similarity = assign_centroids(
        vectors,
        coarse,
        chunk_size,
    )
    concept_ids = torch.empty_like(coarse_ids)
    similarities = torch.empty(
        len(vectors),
        device=vectors.device,
        dtype=vectors.dtype,
    )
    for coarse_id in torch.unique(coarse_ids).tolist():
        positions = torch.nonzero(
            coarse_ids == coarse_id,
            as_tuple=False,
        ).squeeze(1)
        fine_start = int(fine_offsets[int(coarse_id)].item())
        fine_end = int(fine_offsets[int(coarse_id) + 1].item())
        fine_ids, fine_similarity = assign_centroids(
            vectors[positions],
            fine[fine_start:fine_end],
            chunk_size,
        )
        concept_ids[positions] = fine_start + fine_ids
        similarities[positions] = fine_similarity
    return concept_ids, similarities


def encode_hidden_row(
    hidden: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    codebook: dict[str, Any],
    common_token_ids: set[int],
    device: torch.device,
) -> tuple[dict[int, float], int]:
    mean = codebook['mean'].to(device=device, dtype=torch.float32)
    components = codebook['background_components'].to(
        device=device,
        dtype=torch.float32,
    )
    normalized, energy_ratio = residualize(
        hidden.float(),
        mean,
        components,
    )
    threshold = float(codebook['background_energy_threshold'])
    semantic_mask = energy_ratio > threshold
    for offset, token_id in enumerate(token_ids.tolist()):
        if int(token_id) in common_token_ids:
            semantic_mask[offset] = False
    background_count = int((~semantic_mask).sum().item())
    if not semantic_mask.any():
        return {}, background_count
    semantic = normalized[semantic_mask]
    semantic_energy = energy_ratio[semantic_mask]
    coarse = codebook['coarse_centroids'].to(
        device=device,
        dtype=torch.float32,
    )
    fine = codebook['fine_centroids'].to(
        device=device,
        dtype=torch.float32,
    )
    fine_offsets = codebook['fine_offsets'].to(device=device)
    concept_ids, similarity = assign_hierarchical(
        semantic,
        coarse,
        fine,
        fine_offsets,
    )
    impacts = similarity.clamp_min(0.0) * semantic_energy
    aggregated: dict[int, float] = {}
    for concept_id, impact in zip(
        concept_ids.tolist(),
        impacts.tolist(),
        strict=True,
    ):
        aggregated[int(concept_id)] = max(
            aggregated.get(int(concept_id), 0.0),
            float(impact),
        )
    return aggregated, background_count


def run_encode(args: argparse.Namespace) -> None:
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    device = torch.device(args.device)
    codebook = torch.load(args.codebook, map_location='cpu', weights_only=False)
    if codebook.get('schema') != SCHEMA:
        raise ValueError(f'{args.codebook}: incompatible codebook schema')
    tokenizer, model = load_encoder(args.model_path, device)
    common_token_ids = set(int(value) for value in codebook['common_token_ids'])
    concept_df: Counter[str] = Counter()
    df_documents = 0
    if args.df_from_documents is not None:
        concept_df, df_documents = load_document_frequency(
            args.df_from_documents
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    rows_written = 0
    background_tokens = 0
    raw_tokens = 0
    with temporary.open('w', encoding='utf-8') as handle:
        batch: list[TextRow] = []
        for row in iter_text_rows(
            args.input,
            args.limit,
            allow_empty=args.kind == 'document',
        ):
            batch.append(row)
            if len(batch) < args.batch_size:
                continue
            rows_written, background_tokens, raw_tokens = encode_batch(
                batch,
                handle=handle,
                tokenizer=tokenizer,
                model=model,
                codebook=codebook,
                common_token_ids=common_token_ids,
                concept_df=concept_df,
                df_documents=df_documents,
                device=device,
                max_length=args.max_length,
                top_k=args.top_k,
                rows_written=rows_written,
                background_tokens=background_tokens,
                raw_tokens=raw_tokens,
            )
            batch = []
        if batch:
            rows_written, background_tokens, raw_tokens = encode_batch(
                batch,
                handle=handle,
                tokenizer=tokenizer,
                model=model,
                codebook=codebook,
                common_token_ids=common_token_ids,
                concept_df=concept_df,
                df_documents=df_documents,
                device=device,
                max_length=args.max_length,
                top_k=args.top_k,
                rows_written=rows_written,
                background_tokens=background_tokens,
                raw_tokens=raw_tokens,
            )
    os.replace(temporary, args.output)
    manifest = {
        'schema': ENCODING_SCHEMA,
        'kind': args.kind,
        'rows': rows_written,
        'top_k': args.top_k,
        'qrels_used': False,
        'background_token_ratio': background_tokens / max(raw_tokens, 1),
        'input': file_signature(args.input),
        'codebook': file_signature(args.codebook),
        'df_from_documents': file_signature(args.df_from_documents)
        if args.df_from_documents
        else None,
        'output': file_signature(args.output),
    }
    args.output.with_suffix('.manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


def encode_batch(
    batch: Sequence[TextRow],
    *,
    handle: Any,
    tokenizer: Any,
    model: Any,
    codebook: dict[str, Any],
    common_token_ids: set[int],
    concept_df: Counter[str],
    df_documents: int,
    device: torch.device,
    max_length: int,
    top_k: int,
    rows_written: int,
    background_tokens: int,
    raw_tokens: int,
) -> tuple[int, int, int]:
    encoded = tokenizer(
        [row.text for row in batch],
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
    attention = encoded['attention_mask'].bool()
    token_ids = encoded['input_ids']
    for row_index, row in enumerate(batch):
        mask = attention[row_index] & ~special[row_index]
        ids = token_ids[row_index][mask].to(device)
        states = hidden[row_index][mask.to(device)]
        impacts, background_count = encode_hidden_row(
            states,
            ids,
            codebook=codebook,
            common_token_ids=common_token_ids,
            device=device,
        )
        weighted = []
        for concept_id, impact in impacts.items():
            if df_documents:
                df = concept_df[str(concept_id)]
                impact *= math.log(
                    (df_documents + 1.0) / (df + 1.0)
                ) + 1.0
            weighted.append((concept_id, impact))
        weighted.sort(key=lambda item: (-item[1], item[0]))
        selected = weighted[:top_k]
        handle.write(
            json.dumps(
                {
                    'id': row.row_id,
                    'keys': [concept_id for concept_id, _impact in selected],
                    'weights': [impact for _concept_id, impact in selected],
                    'metadata': {
                        'background_tokens': background_count,
                        'raw_tokens': len(ids),
                        'schema': ENCODING_SCHEMA,
                    },
                },
                sort_keys=True,
            )
            + '\n'
        )
        rows_written += 1
        background_tokens += background_count
        raw_tokens += len(ids)
    return rows_written, background_tokens, raw_tokens


def main() -> None:
    args = parse_args()
    if args.command == 'fit':
        run_fit(args)
    else:
        run_encode(args)


if __name__ == '__main__':
    main()
