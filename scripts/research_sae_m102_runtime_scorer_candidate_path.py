#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m98_stage_b_ranking_calibration import (
    RowFeatures,
    build_feature_rows,
)
from research_sae_m99_stage_b_candidate_residual import (
    DEFAULT_SCORE_CACHE,
    ResidualRow,
    load_payload,
    raw_candidate_features,
)
from research_sae_m101_batched_stage_b_ranker import (
    BatchedCandidateResidualRanker,
    fixed_scores,
    padded_batch,
)


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m102-runtime-scorer-candidate-path-v0',
)
DEFAULT_EXPORT_JSON = (
    Path('/home/huoju/leask/runs/m101-batched-stage-b-ranker-v0')
    / 'm101_stage_b_ranker_export.json'
)


@dataclass(frozen=True)
class CandidateSubset:
    full_row: RowFeatures
    subset_row: RowFeatures
    indices: torch.Tensor
    bm25_k: int
    sae_k: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M102 minimal runtime scorer path for the exported M101 '
            'BM25+SAE Stage-B ranker under candidate-budget sweeps.'
        ),
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--score-cache', type=Path, default=DEFAULT_SCORE_CACHE)
    parser.add_argument('--export-json', type=Path, default=DEFAULT_EXPORT_JSON)
    parser.add_argument('--bm25-budgets', default='5,10,20,40,80,120,200')
    parser.add_argument('--sae-budgets', default='5,10,20,40,80,120,200')
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--device', default='cpu')
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part) for part in value.split(',') if part.strip()]
    if not rows or any(row < 0 for row in rows):
        raise ValueError('expected comma-separated integers >= 0')
    return rows


def metric_mean(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {
        key: statistics.fmean(row.get(key, 0.0) for row in rows)
        for key in keys
    }


def ndcg_with_full_ideal(
    ranked_labels: torch.Tensor,
    full_labels: torch.Tensor,
    *,
    k: int,
) -> float:
    values = ranked_labels[: min(k, ranked_labels.numel())].float()
    if values.numel() == 0:
        return 0.0
    gains = values / torch.log2(
        torch.arange(values.numel(), dtype=torch.float32) + 2.0,
    )
    ideal = torch.sort(full_labels.float(), descending=True).values[:k]
    ideal_gains = ideal / torch.log2(
        torch.arange(ideal.numel(), dtype=torch.float32) + 2.0,
    )
    denom = float(ideal_gains.sum().item())
    if denom <= 0.0:
        return 0.0
    return float(gains.sum().item() / denom)


def candidate_metrics(
    scores: torch.Tensor,
    labels: torch.Tensor,
    full_labels: torch.Tensor,
    *,
    top_k: int,
) -> dict[str, float]:
    # Smaller candidate pools must be penalized for missing positives; otherwise
    # recall/NDCG would be inflated after candidate pruning.
    valid = torch.isfinite(scores)
    scores = scores.masked_fill(~valid, float('-inf')).float()
    labels = labels.masked_fill(~valid, 0.0).float()
    positives = labels > 0.0
    full_positive_count = int(torch.count_nonzero(full_labels > 0.0).item())
    if full_positive_count == 0:
        return {
            'recall_at_1': 0.0,
            'recall_at_5': 0.0,
            'recall_at_10': 0.0,
            'mrr': 0.0,
            'ndcg_at_10': 0.0,
        }
    order = torch.argsort(scores, descending=True)
    output: dict[str, float] = {}
    for k in [1, 5, 10]:
        top = order[: min(k, order.numel())]
        hits = int(torch.count_nonzero(positives[top]).item())
        output[f'recall_at_{k}'] = hits / full_positive_count
    positive_ranks = torch.nonzero(positives[order], as_tuple=False)
    output['mrr'] = (
        1.0 / (int(positive_ranks[0].item()) + 1)
        if len(positive_ranks)
        else 0.0
    )
    output['ndcg_at_10'] = ndcg_with_full_ideal(
        labels[order],
        full_labels,
        k=top_k,
    )
    return output


def evaluate_subset_scores(
    subsets: Sequence[CandidateSubset],
    scores_by_row: Sequence[torch.Tensor],
    *,
    split: str,
    top_k: int,
) -> dict[str, Any]:
    metrics = []
    by_family: dict[str, list[dict[str, float]]] = defaultdict(list)
    for subset, scores in zip(subsets, scores_by_row):
        if split != 'eval' and subset.full_row.split != split:
            continue
        if split == 'eval' and subset.full_row.split == 'train':
            continue
        metric = candidate_metrics(
            scores,
            subset.subset_row.labels,
            subset.full_row.labels,
            top_k=top_k,
        )
        metrics.append(metric)
        by_family[subset.full_row.family].append(metric)
    return {
        'summary': metric_mean(metrics),
        'by_family': {
            family: metric_mean(values)
            for family, values in sorted(by_family.items())
        },
    }


def build_residual_rows_with_meta(
    rows: Sequence[RowFeatures],
    candidate_meta: dict[str, Any],
) -> list[ResidualRow]:
    mean = torch.tensor(
        candidate_meta['candidate_feature_mean'],
        dtype=torch.float32,
    )
    std = torch.tensor(
        candidate_meta['candidate_feature_std'],
        dtype=torch.float32,
    ).clamp_min(1.0e-6)
    output = []
    for row in rows:
        features = raw_candidate_features(row)
        output.append(
            ResidualRow(
                base=row,
                candidate_features=(features - mean) / std,
            ),
        )
    return output


def load_exported_model(
    export: dict[str, Any],
    *,
    query_feature_dim: int,
    candidate_feature_dim: int,
    device: torch.device,
) -> BatchedCandidateResidualRanker:
    model_config = export['model']
    model = BatchedCandidateResidualRanker(
        query_feature_dim=query_feature_dim,
        candidate_feature_dim=candidate_feature_dim,
        hidden_dim=int(model_config['hidden_dim']),
        residual_max=float(model_config['residual_max']),
    )
    state = {
        key: torch.tensor(value, dtype=torch.float32)
        for key, value in model_config['state_dict'].items()
    }
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def score_with_exported_model(
    rows: Sequence[RowFeatures],
    export: dict[str, Any],
    *,
    device: torch.device,
) -> list[torch.Tensor]:
    residual_rows = build_residual_rows_with_meta(
        rows,
        export['candidate_feature_meta'],
    )
    batch = padded_batch(residual_rows).to(device)
    model = load_exported_model(
        export,
        query_feature_dim=batch.query_features.shape[1],
        candidate_feature_dim=batch.candidate_features.shape[2],
        device=device,
    )
    indices = torch.arange(len(rows), dtype=torch.long, device=device)
    with torch.no_grad():
        scores = model(batch, indices).detach().cpu()
    return [
        scores[index, : rows[index].labels.numel()].clone()
        for index in range(len(rows))
    ]


def top_indices(scores: torch.Tensor, k: int) -> list[int]:
    if k <= 0 or scores.numel() == 0:
        return []
    limit = min(k, scores.numel())
    return torch.topk(scores, k=limit, largest=True).indices.cpu().tolist()


def build_candidate_subsets(
    rows: Sequence[RowFeatures],
    *,
    bm25_k: int,
    sae_k: int,
) -> list[CandidateSubset]:
    output = []
    for row in rows:
        indices = sorted(
            set(top_indices(row.bm25, bm25_k))
            | set(top_indices(row.sae, sae_k)),
        )
        if not indices:
            indices = top_indices(row.bm25 + row.sae, 1)
        tensor_indices = torch.tensor(indices, dtype=torch.long)
        output.append(
            CandidateSubset(
                full_row=row,
                subset_row=RowFeatures(
                    row_id=row.row_id,
                    split=row.split,
                    family=row.family,
                    labels=row.labels[tensor_indices],
                    bm25=row.bm25[tensor_indices],
                    dense=row.dense[tensor_indices],
                    sae=row.sae[tensor_indices],
                    features=row.features,
                ),
                indices=tensor_indices,
                bm25_k=bm25_k,
                sae_k=sae_k,
            ),
        )
    return output


def candidate_cost(subsets: Sequence[CandidateSubset]) -> dict[str, float]:
    counts = [subset.indices.numel() for subset in subsets]
    total_sizes = [subset.full_row.labels.numel() for subset in subsets]
    positive_hits = []
    for subset in subsets:
        full_positive = int(torch.count_nonzero(subset.full_row.labels > 0.0).item())
        if full_positive <= 0:
            positive_hits.append(0.0)
            continue
        visible = int(torch.count_nonzero(subset.subset_row.labels > 0.0).item())
        positive_hits.append(visible / full_positive)
    sorted_counts = sorted(counts)
    return {
        'candidate_docs_mean': statistics.fmean(counts),
        'candidate_docs_p50': float(statistics.median(sorted_counts)),
        'candidate_docs_p95': float(
            sorted_counts[min(len(sorted_counts) - 1, int(0.95 * len(sorted_counts)))]
        ),
        'candidate_docs_max': float(max(counts)),
        'surface_docs_mean': statistics.fmean(total_sizes),
        'positive_coverage_mean': statistics.fmean(positive_hits),
    }


def evaluate_variant(
    rows: Sequence[RowFeatures],
    export: dict[str, Any],
    *,
    bm25_k: int,
    sae_k: int,
    device: torch.device,
    top_k: int,
) -> dict[str, Any]:
    subsets = build_candidate_subsets(rows, bm25_k=bm25_k, sae_k=sae_k)
    subset_rows = [subset.subset_row for subset in subsets]
    scores = score_with_exported_model(subset_rows, export, device=device)
    metrics = {
        split: evaluate_subset_scores(
            subsets,
            scores,
            split=split,
            top_k=top_k,
        )
        for split in ['validation', 'holdout', 'eval']
    }
    return {
        'name': f'bm25{bm25_k}_sae{sae_k}',
        'bm25_k': bm25_k,
        'sae_k': sae_k,
        'metrics': metrics,
        'cost': candidate_cost(subsets),
    }


def evaluate_full_surface(
    rows: Sequence[RowFeatures],
    export: dict[str, Any],
    *,
    device: torch.device,
    top_k: int,
) -> dict[str, Any]:
    scores = score_with_exported_model(rows, export, device=device)
    subsets = [
        CandidateSubset(
            full_row=row,
            subset_row=row,
            indices=torch.arange(row.labels.numel(), dtype=torch.long),
            bm25_k=row.labels.numel(),
            sae_k=row.labels.numel(),
        )
        for row in rows
    ]
    return {
        'metrics': {
            split: evaluate_subset_scores(
                subsets,
                scores,
                split=split,
                top_k=top_k,
            )
            for split in ['validation', 'holdout', 'eval']
        },
        'cost': candidate_cost(subsets),
    }


def evaluate_fixed_baselines(
    rows: Sequence[RowFeatures],
    *,
    top_k: int,
) -> dict[str, Any]:
    residual_rows = [
        ResidualRow(base=row, candidate_features=torch.empty((row.labels.numel(), 0)))
        for row in rows
    ]
    batch = padded_batch(residual_rows)
    output: dict[str, Any] = {}
    for run in ['bm25', 'bm25_dense_w2', 'bm25_sae_w2']:
        run_scores = fixed_scores(
            batch,
            torch.arange(len(rows), dtype=torch.long),
            run,
        )
        row_scores = [
            run_scores[index, : rows[index].labels.numel()]
            for index in range(len(rows))
        ]
        subsets = [
            CandidateSubset(
                full_row=row,
                subset_row=row,
                indices=torch.arange(row.labels.numel(), dtype=torch.long),
                bm25_k=row.labels.numel(),
                sae_k=row.labels.numel(),
            )
            for row in rows
        ]
        output[run] = {
            split: evaluate_subset_scores(
                subsets,
                row_scores,
                split=split,
                top_k=top_k,
            )
            for split in ['validation', 'holdout', 'eval']
        }
    return output


def choose_recommended_variant(
    variants: Sequence[dict[str, Any]],
    full_surface: dict[str, Any],
) -> dict[str, Any]:
    full_ndcg = full_surface['metrics']['eval']['summary']['ndcg_at_10']
    candidates = [
        row for row in variants
        if row['metrics']['eval']['summary']['ndcg_at_10'] >= full_ndcg - 0.005
    ]
    if candidates:
        return min(candidates, key=lambda row: row['cost']['candidate_docs_mean'])
    return max(
        variants,
        key=lambda row: row['metrics']['eval']['summary']['ndcg_at_10'],
    )


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M102 Runtime Scorer Candidate Path Report',
        '',
        'M102 wires the exported M101 Stage-B ranker into a minimal runtime ',
        'scoring path and sweeps BM25/SAE candidate budgets over the existing ',
        'M81 candidate surface. This is a candidate-surface approximation, ',
        'not yet native full-corpus retrieval.',
        '',
        '## Data',
        '',
    ]
    for key, value in payload['data'].items():
        lines.append(f'- `{key}`: `{value}`')
    lines.extend([
        '',
        '## Full-Surface Baselines',
        '',
        '| Run | Recall@10 | MRR | NDCG@10 | Mean Candidates |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for run, metrics in payload['baselines'].items():
        row = metrics['eval']['summary']
        mean_candidates = payload['full_surface']['cost']['candidate_docs_mean']
        lines.append(
            f"| `{run}` | {row['recall_at_10']:.4f} | "
            f"{row['mrr']:.4f} | {row['ndcg_at_10']:.4f} | "
            f"{mean_candidates:.1f} |"
        )
    full = payload['full_surface']
    full_row = full['metrics']['eval']['summary']
    lines.append(
        f"| `m101_full_surface` | {full_row['recall_at_10']:.4f} | "
        f"{full_row['mrr']:.4f} | {full_row['ndcg_at_10']:.4f} | "
        f"{full['cost']['candidate_docs_mean']:.1f} |"
    )
    lines.extend([
        '',
        '## Candidate Budget Sweep',
        '',
        '| Variant | Recall@10 | MRR | NDCG@10 | Mean Cand | P95 Cand | Pos Coverage |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for variant in payload['variants']:
        row = variant['metrics']['eval']['summary']
        cost = variant['cost']
        lines.append(
            f"| `{variant['name']}` | {row['recall_at_10']:.4f} | "
            f"{row['mrr']:.4f} | {row['ndcg_at_10']:.4f} | "
            f"{cost['candidate_docs_mean']:.1f} | "
            f"{cost['candidate_docs_p95']:.1f} | "
            f"{cost['positive_coverage_mean']:.4f} |"
        )
    rec = payload['recommended_variant']
    rec_row = rec['metrics']['eval']['summary']
    lines.extend([
        '',
        '## Decision',
        '',
        f"- Recommended candidate-budget point: `{rec['name']}`.",
        f"- Eval Recall@10/MRR/NDCG@10: `{rec_row['recall_at_10']:.4f}/"
        f"{rec_row['mrr']:.4f}/{rec_row['ndcg_at_10']:.4f}`.",
        f"- Mean candidate docs: `{rec['cost']['candidate_docs_mean']:.1f}` ",
        f"versus full surface `{full['cost']['candidate_docs_mean']:.1f}`.",
        '',
        'M102 keeps the exported M101 scorer viable under constrained candidate ',
        'pools. The next step is to replace this candidate-surface approximation ',
        'with postings-driven full-corpus candidate generation and then rerun the ',
        'same scorer/cost matrix.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    score_payload = load_payload(args)
    rows, feature_meta = build_feature_rows(score_payload)
    export = json.loads(args.export_json.read_text(encoding='utf-8'))
    started = time.perf_counter()
    full_surface = evaluate_full_surface(
        rows,
        export,
        device=device,
        top_k=args.top_k,
    )
    baselines = evaluate_fixed_baselines(rows, top_k=args.top_k)
    variants = []
    for bm25_k in parse_int_csv(args.bm25_budgets):
        for sae_k in parse_int_csv(args.sae_budgets):
            print(f'evaluate bm25_k={bm25_k} sae_k={sae_k}', flush=True)
            variants.append(
                evaluate_variant(
                    rows,
                    export,
                    bm25_k=bm25_k,
                    sae_k=sae_k,
                    device=device,
                    top_k=args.top_k,
                ),
            )
    recommended = choose_recommended_variant(variants, full_surface)
    output = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'score_cache': str(args.score_cache),
            'export_json': str(args.export_json),
            'bm25_budgets': parse_int_csv(args.bm25_budgets),
            'sae_budgets': parse_int_csv(args.sae_budgets),
            'top_k': args.top_k,
            'device': args.device,
        },
        'data': {
            'rows': len(rows),
            'train_rows': len([row for row in rows if row.split == 'train']),
            'validation_rows': len([row for row in rows if row.split == 'validation']),
            'holdout_rows': len([row for row in rows if row.split == 'holdout']),
            'eval_rows': len([row for row in rows if row.split != 'train']),
            'feature_dim': len(rows[0].features),
            'candidate_feature_dim': int(
                export['candidate_feature_meta']['candidate_feature_dim'],
            ),
            'elapsed_seconds': time.perf_counter() - started,
        },
        'feature_meta': feature_meta,
        'export_kind': export.get('kind'),
        'baselines': baselines,
        'full_surface': full_surface,
        'variants': variants,
        'recommended_variant': recommended,
    }
    write_json(args.output_dir / 'm102_runtime_scorer_candidate_path.json', output)
    render_markdown(output, args.output_dir / 'summary.md')
    print(f'wrote M102 runtime scorer candidate path -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
