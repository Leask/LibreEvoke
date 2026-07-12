#!/usr/bin/env python3
"""Audit score-decomposable balanced and residual semantic postings."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional


SCHEMA = 'm1710_score_decomposable_semantic_posting_v1'
POLICIES = (
    ('first_p4', 4, 0),
    ('first_p8', 8, 0),
    ('first_p16', 16, 0),
    ('residual_p2_2', 2, 2),
    ('residual_p4_4', 4, 4),
    ('residual_p8_8', 8, 8),
)
OVERLAP_DEPTHS = (10, 100, 256)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--codebook-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1710)
    parser.add_argument('--residual-keys', type=int, default=256)
    parser.add_argument('--residual-samples', type=int, default=20000)
    parser.add_argument('--residual-steps', type=int, default=10)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--max-read-ratio', type=float, default=0.30)
    parser.add_argument('--max-df-ratio', type=float, default=0.02)
    parser.add_argument('--clearml-project', default='II42/M1710')
    parser.add_argument(
        '--clearml-task',
        default='m1710a-score-decomposable-heldout',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1710] {message}', flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
        'sha256': sha256(path),
    }


def resolve_device(raw: str) -> torch.device:
    device = torch.device(raw)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('M1710 requires the requested CUDA device')
    return device


def load_cache(path: Path) -> dict[str, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    required = {'queries', 'documents', 'dense_top256'}
    if not required.issubset(payload.files):
        raise ValueError(f'{path}: incomplete dense cache')
    queries = payload['queries'].astype(np.float32, copy=False)
    documents = payload['documents'].astype(np.float32, copy=False)
    dense_top = payload['dense_top256'].astype(np.int32, copy=False)
    if queries.ndim != 2 or documents.ndim != 2:
        raise ValueError(f'{path}: dense matrices must have rank two')
    if queries.shape[1] != documents.shape[1]:
        raise ValueError(f'{path}: query/document dimensions differ')
    if dense_top.shape != (len(queries), 256):
        raise ValueError(f'{path}: dense top256 shape differs')
    if dense_top.min() < 0 or dense_top.max() >= len(documents):
        raise ValueError(f'{path}: dense top256 offsets are invalid')
    return {
        'queries': queries,
        'documents': documents,
        'dense_top256': dense_top,
    }


def load_frozen_codebook(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    expected = 'm1600_balanced_discrete_posting_v1_capacity_initialization_v1'
    if payload.get('schema') != expected:
        raise ValueError('unexpected M1600 codebook checkpoint schema')
    if payload.get('groups') != 8 or payload.get('keys_per_group') != 512:
        raise ValueError('M1710 requires the frozen 8 x 512 M1600 codebook')
    state = payload['model']
    adapter = state['adapter_up.weight']
    if float(torch.max(torch.abs(adapter))) != 0.0:
        raise ValueError('M1710 requires the untrained zero residual adapter')
    rotation = state['rotation'].float().numpy()
    codebooks = functional.normalize(
        state['codebooks'].float(),
        dim=-1,
    ).numpy()
    dimension = int(payload['dimension'])
    if rotation.shape != (dimension, dimension):
        raise ValueError('invalid frozen rotation shape')
    if codebooks.shape != (8, 512, dimension // 8):
        raise ValueError('invalid frozen codebook shape')
    orthogonality = rotation.T @ rotation
    metadata = {
        'schema': payload['schema'],
        'dimension': dimension,
        'groups': 8,
        'keys_per_group': 512,
        'group_dimension': dimension // 8,
        'rotation_orthogonality_max_error': float(
            np.max(np.abs(orthogonality - np.eye(dimension)))
        ),
        'adapter_up_max_abs': 0.0,
    }
    return rotation, codebooks, metadata


def grouped_vectors(
    vectors: np.ndarray,
    rotation: torch.Tensor,
    *,
    groups: int,
    device: torch.device,
) -> torch.Tensor:
    values = torch.from_numpy(vectors).to(device=device, dtype=torch.float32)
    values = functional.normalize(values, dim=-1)
    rotated = values @ rotation
    return rotated.reshape(len(values), groups, -1)


def first_level_projection(
    grouped: torch.Tensor,
    codebooks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normalized = functional.normalize(grouped, dim=-1)
    similarities = torch.einsum('ngd,gkd->ngk', normalized, codebooks)
    assignments = torch.argmax(similarities, dim=-1)
    expanded = codebooks.unsqueeze(0).expand(len(grouped), -1, -1, -1)
    selected = torch.gather(
        expanded,
        2,
        assignments[..., None, None].expand(-1, -1, 1, grouped.shape[-1]),
    ).squeeze(2)
    impacts = torch.sum(grouped * selected, dim=-1)
    reconstruction = impacts.unsqueeze(-1) * selected
    residual = grouped - reconstruction
    return assignments, impacts, residual


def euclidean_kmeans(
    values: torch.Tensor,
    *,
    clusters: int,
    steps: int,
    seed: int,
) -> tuple[torch.Tensor, list[dict[str, float]]]:
    if clusters <= 0 or clusters > len(values):
        raise ValueError('invalid residual cluster count')
    generator = torch.Generator(device=values.device).manual_seed(seed)
    initial = torch.randperm(
        len(values),
        generator=generator,
        device=values.device,
    )[:clusters]
    centroids = values[initial].clone()
    history = []
    for step in range(steps):
        row_norms = torch.sum(values * values, dim=-1, keepdim=True)
        centroid_norms = torch.sum(
            centroids * centroids,
            dim=-1,
        ).unsqueeze(0)
        distances = row_norms + centroid_norms - 2.0 * values @ centroids.T
        minimum, assignments = torch.min(distances, dim=1)
        counts = torch.bincount(assignments, minlength=clusters)
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, assignments, values)
        nonempty = counts > 0
        updated = centroids.clone()
        updated[nonempty] = (
            sums[nonempty]
            / counts[nonempty].to(values.dtype).unsqueeze(1)
        )
        empty = torch.nonzero(~nonempty, as_tuple=False).flatten()
        if empty.numel():
            replacements = torch.argsort(minimum, descending=True)
            updated[empty] = values[replacements[:empty.numel()]]
        movement = torch.mean(torch.sum((updated - centroids) ** 2, dim=-1))
        history.append(
            {
                'step': float(step + 1),
                'mse': float(torch.mean(minimum)),
                'empty': float(empty.numel()),
                'centroid_movement': float(movement),
            }
        )
        centroids = updated
    return centroids, history


def fit_residual_codebooks(
    train_documents: np.ndarray,
    rotation: torch.Tensor,
    first_codebooks: torch.Tensor,
    *,
    samples: int,
    clusters: int,
    steps: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    count = min(samples, len(train_documents))
    selected = rng.choice(len(train_documents), size=count, replace=False)
    grouped = grouped_vectors(
        train_documents[selected],
        rotation,
        groups=first_codebooks.shape[0],
        device=device,
    )
    _assignments, _impacts, residual = first_level_projection(
        grouped,
        first_codebooks,
    )
    codebooks = []
    diagnostics = []
    for group in range(first_codebooks.shape[0]):
        log(f'fitting residual group={group + 1}/{first_codebooks.shape[0]}')
        centroids, history = euclidean_kmeans(
            residual[:, group],
            clusters=clusters,
            steps=steps,
            seed=seed + group,
        )
        codebooks.append(centroids)
        diagnostics.append(
            {
                'group': group,
                'first': history[0],
                'final': history[-1],
            }
        )
    return torch.stack(codebooks), diagnostics


def residual_assignments(
    residual: torch.Tensor,
    codebooks: torch.Tensor,
) -> torch.Tensor:
    assignments = []
    for group in range(residual.shape[1]):
        values = residual[:, group]
        centroids = codebooks[group]
        distances = (
            torch.sum(values * values, dim=-1, keepdim=True)
            + torch.sum(centroids * centroids, dim=-1).unsqueeze(0)
            - 2.0 * values @ centroids.T
        )
        assignments.append(torch.argmin(distances, dim=-1))
    return torch.stack(assignments, dim=1)


def assignment_df(
    assignments: torch.Tensor,
    keys: int,
) -> torch.Tensor:
    rows = []
    for group in range(assignments.shape[1]):
        rows.append(
            torch.bincount(assignments[:, group], minlength=keys)
        )
    return torch.stack(rows)


def stable_ranking(
    scores: np.ndarray,
    touched: np.ndarray,
    *,
    limit: int,
) -> np.ndarray:
    candidates = np.flatnonzero(touched)
    if not len(candidates):
        return np.empty((0,), dtype=np.int32)
    order = np.lexsort((candidates, -scores[candidates]))
    return candidates[order[:limit]].astype(np.int32, copy=False)


def overlap(left: Sequence[int], right: Sequence[int], depth: int) -> float:
    denominator = min(depth, len(left), len(right))
    if denominator <= 0:
        return 0.0
    return len(
        set(left[:denominator]) & set(right[:denominator])
    ) / denominator


def evaluate_policy(
    *,
    name: str,
    first_probes: int,
    residual_probes: int,
    query_groups: torch.Tensor,
    documents: torch.Tensor,
    dense_top256: np.ndarray,
    first_assignments: torch.Tensor,
    first_impacts: torch.Tensor,
    first_codebooks: torch.Tensor,
    first_df: torch.Tensor,
    residual_assignments_value: torch.Tensor,
    residual_codebooks: torch.Tensor,
    residual_df: torch.Tensor,
    batch_size: int,
) -> dict[str, Any]:
    direct = {depth: [] for depth in OVERLAP_DEPTHS}
    upper = {depth: [] for depth in OVERLAP_DEPTHS}
    reads = []
    touched_ratios = []
    touched_min = len(documents)
    for start in range(0, len(query_groups), batch_size):
        end = min(start + batch_size, len(query_groups))
        queries = query_groups[start:end]
        batch = len(queries)
        scores = torch.zeros(
            (batch, len(documents)),
            dtype=torch.float32,
            device=documents.device,
        )
        touched = torch.zeros(
            (batch, len(documents)),
            dtype=torch.bool,
            device=documents.device,
        )
        batch_reads = torch.zeros(
            (batch,),
            dtype=torch.int64,
            device=documents.device,
        )
        first_weights = torch.einsum(
            'bgd,gkd->bgk',
            queries,
            first_codebooks,
        )
        first_keys = torch.topk(
            first_weights,
            first_probes,
            dim=-1,
        ).indices
        for group in range(first_assignments.shape[1]):
            keys = first_keys[:, group]
            matches = (
                first_assignments[:, group][None, :, None]
                == keys[:, None, :]
            )
            weights = torch.gather(
                first_weights[:, group],
                1,
                keys,
            )
            contribution = torch.sum(
                matches.to(torch.float32) * weights[:, None, :],
                dim=-1,
            )
            scores += contribution * first_impacts[:, group][None, :]
            touched |= torch.any(matches, dim=-1)
            batch_reads += torch.sum(first_df[group][keys], dim=-1)
        if residual_probes:
            residual_weights = torch.einsum(
                'bgd,gkd->bgk',
                queries,
                residual_codebooks,
            )
            residual_keys = torch.topk(
                residual_weights,
                residual_probes,
                dim=-1,
            ).indices
            for group in range(residual_assignments_value.shape[1]):
                keys = residual_keys[:, group]
                matches = (
                    residual_assignments_value[:, group][None, :, None]
                    == keys[:, None, :]
                )
                weights = torch.gather(
                    residual_weights[:, group],
                    1,
                    keys,
                )
                scores += torch.sum(
                    matches.to(torch.float32) * weights[:, None, :],
                    dim=-1,
                )
                touched |= torch.any(matches, dim=-1)
                batch_reads += torch.sum(residual_df[group][keys], dim=-1)
        dense_scores = queries.reshape(batch, -1) @ documents.reshape(
            len(documents),
            -1,
        ).T
        score_rows = scores.cpu().numpy()
        touched_rows = touched.cpu().numpy()
        dense_rows = dense_scores.cpu().numpy()
        reads.extend(batch_reads.cpu().numpy().tolist())
        for offset in range(batch):
            touched_count = int(np.count_nonzero(touched_rows[offset]))
            touched_min = min(touched_min, touched_count)
            touched_ratios.append(touched_count / len(documents))
            ranking = stable_ranking(
                score_rows[offset],
                touched_rows[offset],
                limit=256,
            )
            upper_ranking = stable_ranking(
                dense_rows[offset],
                touched_rows[offset],
                limit=256,
            )
            dense = dense_top256[start + offset]
            for depth in OVERLAP_DEPTHS:
                direct[depth].append(overlap(ranking, dense, depth))
                upper[depth].append(overlap(upper_ranking, dense, depth))
    read_ratios = np.asarray(reads, dtype=np.float64) / len(documents)
    return {
        'name': name,
        'first_probes_per_group': first_probes,
        'residual_probes_per_group': residual_probes,
        'direct': {
            f'dense_overlap_at_{depth}': statistics.fmean(direct[depth])
            for depth in OVERLAP_DEPTHS
        },
        'exact_dense_rerank_upper': {
            f'dense_overlap_at_{depth}': statistics.fmean(upper[depth])
            for depth in OVERLAP_DEPTHS
        },
        'posting_read_ratio_mean': float(np.mean(read_ratios)),
        'posting_read_ratio_p95': float(np.percentile(read_ratios, 95)),
        'touched_document_ratio_mean': statistics.fmean(touched_ratios),
        'touched_document_ratio_p95': float(
            np.percentile(touched_ratios, 95)
        ),
        'minimum_touched_documents': touched_min,
    }


def evaluate_ceiling(
    *,
    name: str,
    query_groups: torch.Tensor,
    reconstructed_documents: torch.Tensor,
    original_documents: torch.Tensor,
    dense_top256: np.ndarray,
    batch_size: int,
) -> dict[str, Any]:
    overlaps = {depth: [] for depth in OVERLAP_DEPTHS}
    correlations = []
    touched = np.ones((len(original_documents),), dtype=np.bool_)
    reconstructed_flat = reconstructed_documents.reshape(
        len(reconstructed_documents),
        -1,
    )
    original_flat = original_documents.reshape(len(original_documents), -1)
    for start in range(0, len(query_groups), batch_size):
        end = min(start + batch_size, len(query_groups))
        queries = query_groups[start:end].reshape(end - start, -1)
        approximate = (queries @ reconstructed_flat.T).cpu().numpy()
        exact = (queries @ original_flat.T).cpu().numpy()
        for offset in range(end - start):
            ranking = stable_ranking(
                approximate[offset],
                touched,
                limit=256,
            )
            dense = dense_top256[start + offset]
            for depth in OVERLAP_DEPTHS:
                overlaps[depth].append(overlap(ranking, dense, depth))
            left = approximate[offset] - np.mean(approximate[offset])
            right = exact[offset] - np.mean(exact[offset])
            denominator = np.linalg.norm(left) * np.linalg.norm(right)
            correlations.append(
                float(np.dot(left, right) / max(denominator, 1.0e-12))
            )
    document_cosine = torch.sum(
        reconstructed_flat * original_flat,
        dim=-1,
    ) / torch.clamp(
        torch.linalg.vector_norm(reconstructed_flat, dim=-1)
        * torch.linalg.vector_norm(original_flat, dim=-1),
        min=1.0e-12,
    )
    return {
        'name': name,
        **{
            f'dense_overlap_at_{depth}': statistics.fmean(overlaps[depth])
            for depth in OVERLAP_DEPTHS
        },
        'score_pearson_mean': statistics.fmean(correlations),
        'reconstruction_cosine_mean': float(torch.mean(document_cosine)),
    }


def add_policy_cost_and_gate(
    row: dict[str, Any],
    *,
    source: Mapping[str, float],
    max_reads: float,
    max_df: float,
) -> None:
    row['source'] = dict(source)
    row['gate'] = {
        'direct_o100': row['direct']['dense_overlap_at_100'] >= 0.95,
        'direct_o256': row['direct']['dense_overlap_at_256'] >= 0.90,
        'upper_o100': (
            row['exact_dense_rerank_upper']['dense_overlap_at_100'] >= 0.95
        ),
        'upper_o256': (
            row['exact_dense_rerank_upper']['dense_overlap_at_256'] >= 0.90
        ),
        'read_budget': row['posting_read_ratio_mean'] <= max_reads,
        'max_df': source['max_df_ratio'] <= max_df,
        'minimum_candidates': row['minimum_touched_documents'] >= 256,
    }
    row['gate']['pass'] = all(row['gate'].values())


def decide(
    policies: Sequence[Mapping[str, Any]],
    residual_ceiling: Mapping[str, float],
) -> tuple[str, str | None]:
    ceiling_pass = (
        residual_ceiling['dense_overlap_at_100'] >= 0.98
        and residual_ceiling['dense_overlap_at_256'] >= 0.95
    )
    if not ceiling_pass:
        return 'stop_m1710_representation_capacity', None
    passing = [row for row in policies if row['gate']['pass']]
    if passing:
        selected = min(
            passing,
            key=lambda row: (
                row['posting_read_ratio_mean'],
                -row['direct']['dense_overlap_at_256'],
                -row['direct']['dense_overlap_at_100'],
                row['name'],
            ),
        )
        return 'authorize_m1710_official_fiqa_replication', str(selected['name'])
    upper_pass = any(
        row['exact_dense_rerank_upper']['dense_overlap_at_100'] >= 0.95
        and row['exact_dense_rerank_upper']['dense_overlap_at_256'] >= 0.90
        and row['posting_read_ratio_mean'] <= 0.30
        for row in policies
    )
    if upper_pass:
        return 'stop_m1710_score_decomposition', None
    return 'stop_m1710_bounded_access_tradeoff', None


def init_clearml(args: argparse.Namespace) -> Any:
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            }
        )
        return task
    except Exception as error:  # pragma: no cover - runtime integration
        log(f'ClearML unavailable: {error}')
        return None


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1710 Score-Decomposable Semantic Posting',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '## Representation Ceilings',
        '',
        '| Source | O@10 | O@100 | O@256 | Pearson | Reconstruction cosine |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in summary['ceilings'].values():
        lines.append(
            f"| {row['name']} | {row['dense_overlap_at_10']:.6f} | "
            f"{row['dense_overlap_at_100']:.6f} | "
            f"{row['dense_overlap_at_256']:.6f} | "
            f"{row['score_pearson_mean']:.6f} | "
            f"{row['reconstruction_cosine_mean']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## Bounded Posting Policies',
            '',
            '| Policy | Direct O@100 | Direct O@256 | Upper O@100 | '
            'Upper O@256 | Reads | Max DF | Pass |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
        ]
    )
    for row in summary['policies']:
        lines.append(
            f"| {row['name']} | "
            f"{row['direct']['dense_overlap_at_100']:.6f} | "
            f"{row['direct']['dense_overlap_at_256']:.6f} | "
            f"{row['exact_dense_rerank_upper']['dense_overlap_at_100']:.6f} | "
            f"{row['exact_dense_rerank_upper']['dense_overlap_at_256']:.6f} | "
            f"{row['posting_read_ratio_mean']:.6f}x | "
            f"{row['source']['max_df_ratio']:.6f} | "
            f"{str(row['gate']['pass']).lower()} |"
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if (
        args.seed != 1710
        or args.residual_keys != 256
        or args.residual_samples != 20000
        or args.residual_steps != 10
        or args.max_read_ratio != 0.30
        or args.max_df_ratio != 0.02
    ):
        raise ValueError('M1710 frozen configuration changed')
    args.output_dir.mkdir(parents=True)
    started = time.time()
    task = init_clearml(args)
    device = resolve_device(args.device)
    train = load_cache(args.train_cache)
    validation = load_cache(args.validation_cache)
    rotation_np, codebooks_np, codebook_metadata = load_frozen_codebook(
        args.codebook_checkpoint
    )
    if train['documents'].shape[1] != codebook_metadata['dimension']:
        raise ValueError('train cache and codebook dimensions differ')
    if validation['documents'].shape[1] != codebook_metadata['dimension']:
        raise ValueError('validation cache and codebook dimensions differ')
    rotation = torch.from_numpy(rotation_np).to(device)
    first_codebooks = torch.from_numpy(codebooks_np).to(device)

    log('fitting deterministic residual codebooks')
    residual_codebooks, residual_fit = fit_residual_codebooks(
        train['documents'],
        rotation,
        first_codebooks,
        samples=args.residual_samples,
        clusters=args.residual_keys,
        steps=args.residual_steps,
        seed=args.seed,
        device=device,
    )

    log('compiling heldout document and query groups')
    document_groups = grouped_vectors(
        validation['documents'],
        rotation,
        groups=codebook_metadata['groups'],
        device=device,
    )
    query_groups = grouped_vectors(
        validation['queries'],
        rotation,
        groups=codebook_metadata['groups'],
        device=device,
    )
    first_assign, first_impacts, residual = first_level_projection(
        document_groups,
        first_codebooks,
    )
    residual_assign = residual_assignments(residual, residual_codebooks)
    first_df = assignment_df(first_assign, codebook_metadata['keys_per_group'])
    residual_df = assignment_df(residual_assign, args.residual_keys)
    document_count = len(document_groups)
    first_reconstruction = document_groups - residual
    residual_selected = torch.gather(
        residual_codebooks.unsqueeze(0).expand(
            document_count,
            -1,
            -1,
            -1,
        ),
        2,
        residual_assign[..., None, None].expand(
            -1,
            -1,
            1,
            document_groups.shape[-1],
        ),
    ).squeeze(2)
    residual_reconstruction = first_reconstruction + residual_selected

    first_source = {
        'document_postings_per_document': float(first_assign.shape[1]),
        'max_df_ratio': float(torch.max(first_df)) / document_count,
        'p99_df_ratio': float(
            torch.quantile(first_df.float(), 0.99)
        ) / document_count,
        'nonempty_keys': float(torch.count_nonzero(first_df)),
    }
    residual_source = {
        'document_postings_per_document': float(
            first_assign.shape[1] + residual_assign.shape[1]
        ),
        'max_df_ratio': max(
            float(torch.max(first_df)),
            float(torch.max(residual_df)),
        ) / document_count,
        'p99_df_ratio': max(
            float(torch.quantile(first_df.float(), 0.99)),
            float(torch.quantile(residual_df.float(), 0.99)),
        ) / document_count,
        'nonempty_keys': float(
            torch.count_nonzero(first_df) + torch.count_nonzero(residual_df)
        ),
    }

    log('evaluating full-code representation ceilings')
    ceilings = {
        'exact_rotated': evaluate_ceiling(
            name='exact_rotated_control',
            query_groups=query_groups,
            reconstructed_documents=document_groups,
            original_documents=document_groups,
            dense_top256=validation['dense_top256'],
            batch_size=args.query_batch_size,
        ),
        'first': evaluate_ceiling(
            name='first_order_full_code',
            query_groups=query_groups,
            reconstructed_documents=first_reconstruction,
            original_documents=document_groups,
            dense_top256=validation['dense_top256'],
            batch_size=args.query_batch_size,
        ),
        'residual': evaluate_ceiling(
            name='residual_full_code',
            query_groups=query_groups,
            reconstructed_documents=residual_reconstruction,
            original_documents=document_groups,
            dense_top256=validation['dense_top256'],
            batch_size=args.query_batch_size,
        ),
    }

    policies = []
    for name, first_probes, residual_probes in POLICIES:
        log(f'evaluating policy={name}')
        row = evaluate_policy(
            name=name,
            first_probes=first_probes,
            residual_probes=residual_probes,
            query_groups=query_groups,
            documents=document_groups,
            dense_top256=validation['dense_top256'],
            first_assignments=first_assign,
            first_impacts=first_impacts,
            first_codebooks=first_codebooks,
            first_df=first_df,
            residual_assignments_value=residual_assign,
            residual_codebooks=residual_codebooks,
            residual_df=residual_df,
            batch_size=args.query_batch_size,
        )
        source = residual_source if residual_probes else first_source
        add_policy_cost_and_gate(
            row,
            source=source,
            max_reads=args.max_read_ratio,
            max_df=args.max_df_ratio,
        )
        policies.append(row)

    integrity = {
        f'exact_rotated_o{depth}': (
            ceilings['exact_rotated'][f'dense_overlap_at_{depth}'] >= 0.999
        )
        for depth in OVERLAP_DEPTHS
    }
    if all(integrity.values()):
        decision, selected = decide(policies, ceilings['residual'])
    else:
        decision, selected = 'stop_m1710_evaluator_integrity', None
    artifact = args.output_dir / 'residual-codebooks.npz'
    np.savez_compressed(
        artifact,
        residual_codebooks=residual_codebooks.cpu().numpy(),
        first_codebooks=first_codebooks.cpu().numpy(),
        rotation=rotation.cpu().numpy(),
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'selected_policy': selected,
        'qrels_usage': 'none',
        'elapsed_seconds': time.time() - started,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'inputs': {
            'train_cache': file_identity(args.train_cache),
            'validation_cache': file_identity(args.validation_cache),
            'codebook_checkpoint': file_identity(args.codebook_checkpoint),
        },
        'surface': {
            'train_documents': len(train['documents']),
            'validation_documents': len(validation['documents']),
            'validation_queries': len(validation['queries']),
            **codebook_metadata,
        },
        'residual_fit': residual_fit,
        'sources': {
            'first': first_source,
            'residual': residual_source,
        },
        'ceilings': ceilings,
        'integrity': integrity,
        'policies': policies,
        'artifacts': {
            'residual_codebooks': file_identity(artifact),
        },
    }
    summary_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    report_path.write_text(render(summary), encoding='utf-8')
    if task is not None:  # pragma: no cover - runtime integration
        logger = task.get_logger()
        for index, row in enumerate(policies):
            logger.report_scalar(
                'direct_o100',
                row['name'],
                iteration=index,
                value=row['direct']['dense_overlap_at_100'],
            )
            logger.report_scalar(
                'direct_o256',
                row['name'],
                iteration=index,
                value=row['direct']['dense_overlap_at_256'],
            )
        task.upload_artifact('summary', artifact_object=summary_path)
        task.upload_artifact('residual_codebooks', artifact_object=artifact)
        task.close()
    log(f'decision={decision} selected={selected}')


if __name__ == '__main__':
    main()
