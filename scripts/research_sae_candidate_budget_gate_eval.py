#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    TopKSAE,
    ensure_dir,
    evaluate_rankings,
    latent_density_report,
    l2_normalize,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    records_to_matrix,
    sparse_rankings,
    write_json,
    write_latent_records,
)


DEFAULT_WEIGHTS = [0.0, 0.005, 0.01, 0.02, 0.05]


@dataclass(frozen=True)
class GateConfig:
    active_dims: int
    pool_factor: int
    min_pool: int
    cost_power: float
    cost_mode: str
    base_cost: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate incremental candidate-budget query gating.',
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--weights', nargs='+', type=float, default=DEFAULT_WEIGHTS)
    parser.add_argument('--query-active-dims', type=int, default=0)
    parser.add_argument('--pool-factor', type=int, default=4)
    parser.add_argument('--min-pool', type=int, default=128)
    parser.add_argument('--cost-power', type=float, default=1.0)
    parser.add_argument(
        '--cost-mode',
        choices=['log', 'ratio'],
        default='log',
        help='Normalize incremental candidate openings with log or ratio cost.',
    )
    parser.add_argument(
        '--base-cost',
        choices=['none', 'auto', 'query', 'document'],
        default='auto',
        help='Optional static cost applied before the incremental gate.',
    )
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--skip-unified-eval', action='store_true')
    return parser.parse_args()


def load_model_payload(model_dir: Path, *, device: str) -> dict[str, Any]:
    return torch.load(
        model_dir / 'sae.pt',
        map_location=torch.device(device),
        weights_only=False,
    )


def load_model(model_dir: Path, *, device: str) -> tuple[TopKSAE, dict[str, Any]]:
    payload = load_model_payload(model_dir, device=device)
    config = payload['config']
    model = TopKSAE(
        input_dim=int(config['input_dim']),
        latent_dims=int(config['latent_dims']),
        active_dims=int(config['active_dims']),
    ).to(device)
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, payload


def load_query_encoder(
    payload: dict[str, Any],
    *,
    input_dim: int,
    latent_dims: int,
    device: str,
) -> nn.Linear | None:
    state = payload.get('query_encoder_state_dict')
    if state is None:
        return None
    query_encoder = nn.Linear(input_dim, latent_dims).to(device)
    query_encoder.load_state_dict(state)
    query_encoder.eval()
    return query_encoder


def load_vector(path: Path, *, dtype: np.dtype[Any]) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.load(path).astype(dtype)


def resolve_base_cost(args: argparse.Namespace, latent_dims: int) -> np.ndarray:
    zero = np.zeros(latent_dims, dtype=np.float32)
    if args.base_cost == 'none':
        return zero

    query_cost = load_vector(
        args.run_dir / 'query_selection_cost.npy',
        dtype=np.float32,
    )
    document_cost = load_vector(
        args.run_dir / 'selection_cost.npy',
        dtype=np.float32,
    )
    if args.base_cost == 'query':
        return query_cost if query_cost is not None else zero
    if args.base_cost == 'document':
        return document_cost if document_cost is not None else zero
    if query_cost is not None:
        return query_cost
    if document_cost is not None:
        return document_cost
    return zero


def resolve_selection_blocked(run_dir: Path, latent_dims: int) -> np.ndarray:
    blocked = load_vector(run_dir / 'selection_blocked.npy', dtype=bool)
    if blocked is None:
        return np.zeros(latent_dims, dtype=bool)
    if blocked.shape != (latent_dims,):
        raise ValueError(f'selection_blocked has bad shape: {blocked.shape}')
    return blocked


def document_postings_matrix(
    records: Sequence[LatentRecord],
    *,
    latent_dims: int,
) -> np.ndarray:
    postings = np.zeros((latent_dims, len(records)), dtype=bool)
    for doc_index, record in enumerate(records):
        for dim in set(record.dimensions):
            postings[int(dim), doc_index] = True
    return postings


def normalized_incremental_cost(
    counts: np.ndarray,
    *,
    doc_count: int,
    mode: str,
    power: float,
) -> np.ndarray:
    if power <= 0.0:
        raise ValueError('--cost-power must be positive.')
    if mode == 'ratio':
        cost = counts.astype(np.float32) / float(max(doc_count, 1))
    elif mode == 'log':
        scale = math.log1p(max(doc_count, 1))
        cost = np.log1p(counts.astype(np.float32)) / scale
    else:
        raise ValueError(f'Unsupported cost mode: {mode}')
    if power != 1.0:
        cost = np.power(cost, power)
    return cost.astype(np.float32)


def select_incremental_budget_dims(
    activations: np.ndarray,
    *,
    postings: np.ndarray,
    blocked: np.ndarray,
    base_cost: np.ndarray,
    weight: float,
    config: GateConfig,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    if weight < 0.0:
        raise ValueError('candidate-budget weight must be non-negative.')
    latent_dims, doc_count = postings.shape
    if activations.shape != (latent_dims,):
        raise ValueError(f'activation shape mismatch: {activations.shape}')

    base_scores = activations - base_cost
    base_scores = base_scores.astype(np.float32, copy=True)
    base_scores[blocked] = -np.inf
    # Keep zero-activation latents eligible so weight=0 exactly reproduces the
    # existing top-k gate. A high static cost can intentionally let zero
    # latents consume slots; they are omitted from the final sparse record.
    eligible = np.flatnonzero(np.isfinite(base_scores))
    if eligible.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), 0, 0

    pool_size = max(config.min_pool, config.active_dims * config.pool_factor)
    pool_size = min(pool_size, eligible.size)
    if pool_size < eligible.size:
        selected = np.argpartition(base_scores[eligible], -pool_size)[-pool_size:]
        candidate_dims = eligible[selected]
    else:
        candidate_dims = eligible.copy()
    order = np.argsort(-base_scores[candidate_dims])
    candidate_dims = candidate_dims[order]

    candidate_postings = postings[candidate_dims]
    candidate_activations = activations[candidate_dims].astype(np.float32)
    candidate_base_scores = base_scores[candidate_dims].astype(np.float32)
    available = np.ones(candidate_dims.shape[0], dtype=bool)
    covered_docs = np.zeros(doc_count, dtype=bool)
    selected_positions: list[int] = []
    postings_touched = 0

    for _ in range(min(config.active_dims, candidate_dims.shape[0])):
        uncovered = np.logical_not(covered_docs)
        incremental_counts = np.count_nonzero(
            candidate_postings & uncovered[None, :],
            axis=1,
        )
        incremental_cost = normalized_incremental_cost(
            incremental_counts,
            doc_count=doc_count,
            mode=config.cost_mode,
            power=config.cost_power,
        )
        scores = candidate_base_scores - weight * incremental_cost
        scores[~available] = -np.inf
        position = int(np.argmax(scores))
        if not np.isfinite(scores[position]):
            break
        selected_positions.append(position)
        available[position] = False
        if candidate_activations[position] > 0.0:
            covered_docs |= candidate_postings[position]
            postings_touched += int(
                np.count_nonzero(candidate_postings[position])
            )

    if not selected_positions:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), 0, 0
    selected_dims = candidate_dims[np.asarray(selected_positions, dtype=np.int64)]
    selected_values = candidate_activations[
        np.asarray(selected_positions, dtype=np.int64)
    ]
    positive_values = selected_values > 0.0
    selected_dims = selected_dims[positive_values]
    selected_values = selected_values[positive_values]
    if selected_dims.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), 0, 0
    order = np.argsort(selected_dims)
    return (
        selected_dims[order].astype(np.int64),
        selected_values[order].astype(np.float32),
        int(np.count_nonzero(covered_docs)),
        postings_touched,
    )


def encode_queries_with_candidate_budget(
    records: Sequence[EmbeddingRecord],
    *,
    model: TopKSAE,
    query_encoder: nn.Module | None,
    postings: np.ndarray,
    blocked: np.ndarray,
    base_cost: np.ndarray,
    weight: float,
    config: GateConfig,
    batch_size: int,
    device: str,
) -> tuple[list[LatentRecord], dict[str, Any]]:
    embeddings = l2_normalize(records_to_matrix(records))
    encoder = query_encoder if query_encoder is not None else model.encoder
    latents: list[LatentRecord] = []
    candidate_counts: list[int] = []
    postings_counts: list[int] = []

    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            end = min(start + batch_size, len(records))
            batch = torch.from_numpy(embeddings[start:end]).to(device)
            activations = torch.relu(encoder(batch)).detach().cpu().numpy()
            for offset, activation_row in enumerate(activations):
                dims, values, candidate_count, postings_count = (
                    select_incremental_budget_dims(
                        activation_row,
                        postings=postings,
                        blocked=blocked,
                        base_cost=base_cost,
                        weight=weight,
                        config=config,
                    )
                )
                record = records[start + offset]
                norm = float(np.linalg.norm(values)) if values.size else 0.0
                latents.append(
                    LatentRecord(
                        record_id=record.record_id,
                        dimensions=[int(dim) for dim in dims],
                        weights=[float(value) for value in values],
                        norm=norm,
                        metadata=record.metadata,
                    )
                )
                candidate_counts.append(candidate_count)
                postings_counts.append(postings_count)

    return latents, {
        'mean_sae_candidate_docs': (
            float(np.mean(candidate_counts)) if candidate_counts else 0.0
        ),
        'mean_sae_postings_touched': (
            float(np.mean(postings_counts)) if postings_counts else 0.0
        ),
        'max_sae_candidate_docs': (
            int(max(candidate_counts)) if candidate_counts else 0
        ),
        'max_sae_postings_touched': (
            int(max(postings_counts)) if postings_counts else 0
        ),
    }


def symlink_force(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def run_unified_eval(
    *,
    script_dir: Path,
    dataset: str,
    documents: Path,
    queries: Path,
    doc_latents: Path,
    query_latents: Path,
    output_dir: Path,
    score_mode: str,
    top_k: int,
) -> dict[str, Any]:
    work_dir = output_dir / 'dense_replacement_work'
    latent_dir = work_dir / dataset / 'sae_8192_64'
    ensure_dir(latent_dir)
    symlink_force(documents, work_dir / dataset / 'documents.jsonl')
    symlink_force(queries, work_dir / dataset / 'queries.jsonl')
    symlink_force(doc_latents, latent_dir / 'doc_latents.jsonl')
    symlink_force(query_latents, latent_dir / 'query_latents.jsonl')
    command = [
        sys.executable,
        str(script_dir / 'research_sae_dense_replacement_eval.py'),
        '--work-dir',
        str(work_dir),
        '--output-dir',
        str(output_dir / 'dense_replacement_eval'),
        '--datasets',
        dataset,
        '--latent-dims',
        '8192',
        '--active-dims',
        '64',
        '--score-mode',
        score_mode,
        '--bm25-mode',
        'plain',
        '--top-k',
        str(top_k),
    ]
    subprocess.run(command, cwd=script_dir.parent, check=True)
    report_path = output_dir / 'dense_replacement_eval' / (
        'dense_replacement_eval.json'
    )
    return json.loads(report_path.read_text(encoding='utf-8'))


def collect_unified_summary(report: dict[str, Any], dataset: str) -> dict[str, Any]:
    result = report['results'][dataset]
    best_recall = result['best']['boundable_recall_at_100']
    best_mrr = result['best']['boundable_mrr_at_20']
    cost = result['cost_model']
    return {
        'best_recall_at_100': best_recall['run']['metrics']['recall_at_100'],
        'best_recall_name': best_recall['name'],
        'best_mrr_at_20': best_mrr['run']['metrics']['mrr_at_20'],
        'best_mrr_name': best_mrr['name'],
        'mean_candidate_docs': cost['mean_candidate_docs'],
        'mean_sae_candidate_docs': cost['mean_sae_candidate_docs'],
        'mean_sae_postings_touched': cost['mean_sae_postings_touched'],
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Candidate-Budget Gate Evaluation',
        '',
        '## Scope',
        '',
        (
            'This evaluates a query-time incremental candidate-budget gate. '
            'Documents and model weights are fixed; only query latent '
            'selection changes.'
        ),
        '',
        '## Results',
        '',
        '| Weight | Direct R@100 | Direct MRR@20 | '
        'SAE candidates | SAE postings | Unified R@100 | Unified MRR@20 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['results']:
        unified = row.get('unified') or {}
        lines.append(
            f"| {row['weight']:.4f} | "
            f"{row['direct']['recall_at_100']:.4f} | "
            f"{row['direct']['mrr_at_20']:.4f} | "
            f"{row['cost']['mean_sae_candidate_docs']:.1f} | "
            f"{row['cost']['mean_sae_postings_touched']:.1f} | "
            f"{unified.get('best_recall_at_100', 0.0):.4f} | "
            f"{unified.get('best_mrr_at_20', 0.0):.4f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.query_active_dims < 0:
        raise ValueError('--query-active-dims must be non-negative.')
    if args.pool_factor <= 0:
        raise ValueError('--pool-factor must be positive.')
    if args.min_pool <= 0:
        raise ValueError('--min-pool must be positive.')

    script_dir = Path(__file__).resolve().parent
    ensure_dir(args.output_dir)
    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.run_dir / 'doc_latents.jsonl')
    model, payload = load_model(args.run_dir / 'model', device=args.device)
    config_payload = payload['config']
    query_encoder = load_query_encoder(
        payload,
        input_dim=int(config_payload['input_dim']),
        latent_dims=int(config_payload['latent_dims']),
        device=args.device,
    )
    active_dims = (
        args.query_active_dims
        if args.query_active_dims > 0
        else int(config_payload.get('query_active_dims') or 0)
    )
    if active_dims <= 0:
        active_dims = int(config_payload['active_dims'])
    active_dims = min(active_dims, int(config_payload['active_dims']))

    latent_dims = int(config_payload['latent_dims'])
    postings = document_postings_matrix(doc_latents, latent_dims=latent_dims)
    blocked = resolve_selection_blocked(args.run_dir, latent_dims)
    base_cost = resolve_base_cost(args, latent_dims)
    qrels = qrels_from_queries(queries)
    gate_config = GateConfig(
        active_dims=active_dims,
        pool_factor=args.pool_factor,
        min_pool=args.min_pool,
        cost_power=args.cost_power,
        cost_mode=args.cost_mode,
        base_cost=args.base_cost,
    )

    results: list[dict[str, Any]] = []
    for weight in args.weights:
        name = f'weight_{weight:.4f}'.replace('.', 'p')
        run_output = args.output_dir / name
        ensure_dir(run_output)
        query_latents, cost = encode_queries_with_candidate_budget(
            queries,
            model=model,
            query_encoder=query_encoder,
            postings=postings,
            blocked=blocked,
            base_cost=base_cost,
            weight=weight,
            config=gate_config,
            batch_size=args.batch_size,
            device=args.device,
        )
        query_latents_path = run_output / 'query_latents.jsonl'
        write_latent_records(query_latents_path, query_latents)
        rankings = sparse_rankings(
            doc_latents,
            query_latents,
            top_k=args.top_k,
            score_mode=args.score_mode,
        )
        direct = evaluate_rankings(rankings, qrels, ks=(20, args.top_k))
        unified = None
        if not args.skip_unified_eval:
            unified_report = run_unified_eval(
                script_dir=script_dir,
                dataset=args.dataset,
                documents=args.documents,
                queries=args.queries,
                doc_latents=args.run_dir / 'doc_latents.jsonl',
                query_latents=query_latents_path,
                output_dir=run_output,
                score_mode=args.score_mode,
                top_k=args.top_k,
            )
            unified = collect_unified_summary(unified_report, args.dataset)
        result = {
            'weight': weight,
            'direct': direct,
            'density': latent_density_report(query_latents),
            'cost': cost,
            'unified': unified,
        }
        write_json(run_output / 'candidate_budget_metrics.json', result)
        results.append(result)

    payload_out = {
        'dataset': args.dataset,
        'run_dir': str(args.run_dir),
        'config': {
            'query_active_dims': active_dims,
            'pool_factor': args.pool_factor,
            'min_pool': args.min_pool,
            'cost_power': args.cost_power,
            'cost_mode': args.cost_mode,
            'base_cost': args.base_cost,
            'weights': args.weights,
        },
        'results': results,
    }
    write_json(args.output_dir / 'candidate_budget_summary.json', payload_out)
    render_markdown(payload_out, args.output_dir / 'candidate_budget_summary.md')
    print(f'wrote {args.output_dir / "candidate_budget_summary.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
