#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import LatentRecord, ensure_dir, tokenize, write_json
from research_sae_m29_query_ranking_train import (
    DEFAULT_DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_PREFIX_CACHE,
    DatasetContext,
    build_context,
    metric_row,
)
from research_sae_m40_df_gate_sweep import is_broad, parse_float_csv
from research_sae_m42_atom_utility_prune_sweep import parse_int_csv
from research_sae_m45_checkpoint_export_sweep import (
    Bm25QueryScores,
    EncodedQuery,
    ScoredQuery,
    build_query_latents,
    context_args,
    encode_queries,
    precompute_bm25_scores,
    precompute_scores,
    resolve_device,
)
from research_sae_text_atom_eval_checkpoint import load_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / 'results/sae/m40/lexical-df-gate-train-eval-current'
    / 'm31_joint_final_ranking_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m46/profile-selector-sweep'
METRICS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
HARD_DATASETS = ['trec-covid', 'msmarco', 'dbpedia-entity', 'nfcorpus']


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    pool_dims: int
    export_dims: int
    fanout_power: float
    df_threshold: float
    low_sae_weight: float
    high_sae_weight: float
    high_share_threshold: float = 0.25


@dataclass(frozen=True)
class QueryCost:
    candidate_docs: int
    bm25_postings: int
    sae_postings: int


@dataclass(frozen=True)
class QuerySignals:
    content_mean_df: float
    content_high_df_share: float
    bm25_concentration: float
    query_length: int
    high_sae_postings: int
    high_candidate_docs: int


@dataclass(frozen=True)
class ProfileArtifact:
    spec: ProfileSpec
    latents: dict[str, list[LatentRecord]]
    scored: dict[str, dict[str, ScoredQuery]]
    rankings: dict[str, dict[str, list[tuple[str, float]]]]
    costs: dict[str, dict[str, QueryCost]]
    means: dict[str, float]
    physical_means: dict[str, float]
    hard_datasets: dict[str, dict[str, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M46 runtime-safe profile selector sweep over the M44/M45 payload '
            'frontier.'
        ),
    )
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-candidates', type=int, default=220)
    parser.add_argument('--content-high-df-feature-threshold', type=float, default=0.10)
    parser.add_argument('--df-thresholds', default='0.08,0.10,0.12,0.15,0.18,0.20')
    parser.add_argument('--fanout-thresholds', default='500,750,1000,1250,1500,2000,3000')
    parser.add_argument('--bm25-concentration-thresholds', default='0.05,0.10,0.15,0.20,0.30')
    parser.add_argument('--top-n', type=int, default=24)
    parser.add_argument('--device', default='mps')
    return parser.parse_args()


def profile_specs() -> list[ProfileSpec]:
    return [
        ProfileSpec(
            name='m44_low_cost',
            pool_dims=96,
            export_dims=48,
            fanout_power=0.25,
            df_threshold=0.12,
            low_sae_weight=0.40,
            high_sae_weight=1.00,
        ),
        ProfileSpec(
            name='m45_balanced',
            pool_dims=128,
            export_dims=48,
            fanout_power=0.10,
            df_threshold=0.12,
            low_sae_weight=0.45,
            high_sae_weight=1.00,
        ),
        ProfileSpec(
            name='m45_high_quality',
            pool_dims=96,
            export_dims=48,
            fanout_power=0.15,
            df_threshold=0.12,
            low_sae_weight=0.45,
            high_sae_weight=1.00,
        ),
    ]


def bm25_concentration(scores: dict[int, float]) -> float:
    total = sum(max(0.0, value) for value in scores.values())
    if total <= 0.0:
        return 0.0
    return max(scores.values()) / total


def query_cost(
    *,
    context: DatasetContext,
    query_id: str,
    query_text: str,
    latent: LatentRecord,
    bm25_scores: Bm25QueryScores,
) -> QueryCost:
    candidates = set(bm25_scores.scores)
    bm25_postings = 0
    for term in set(tokenize(query_text)):
        if ('bm25', term) in context.bm25_postings:
            rows = context.bm25_postings[('bm25', term)]
            bm25_postings += len(rows)
            candidates.update(doc_index for doc_index, _score in rows)
    sae_postings = 0
    for dim in latent.dimensions:
        rows = context.teacher_postings.get(('sae', str(dim)), [])
        sae_postings += len(rows)
        candidates.update(doc_index for doc_index, _score in rows)
    if not query_id:
        raise ValueError('query_id must be non-empty')
    return QueryCost(
        candidate_docs=len(candidates),
        bm25_postings=bm25_postings,
        sae_postings=sae_postings,
    )


def rankings_for_profile(
    *,
    context: DatasetContext,
    spec: ProfileSpec,
    latents: Sequence[LatentRecord],
    scored: dict[str, ScoredQuery],
    final_k: int,
) -> dict[str, list[tuple[str, float]]]:
    latent_by_id = {row.record_id: row for row in latents}
    output: dict[str, list[tuple[str, float]]] = {}
    for query in context.queries:
        latent = latent_by_id[query.record_id]
        metadata = latent.metadata or {}
        broad = is_broad(
            mean_df=float(metadata.get('content_mean_df') or 0.0),
            high_share=float(metadata.get('content_high_df_share') or 0.0),
            threshold=spec.df_threshold,
            high_share_threshold=spec.high_share_threshold,
        )
        sae_weight = spec.low_sae_weight if broad else spec.high_sae_weight
        rows = [
            (doc_id, bm25_norm + sae_weight * sae_norm)
            for doc_id, bm25_norm, sae_norm in scored[query.record_id].rows
            if bm25_norm > 0.0 or sae_norm > 0.0
        ]
        rows.sort(key=lambda item: (-item[1], item[0]))
        output[query.record_id] = rows[:final_k]
    return output


def physical_means_from_costs(costs: Sequence[QueryCost]) -> dict[str, float]:
    return {
        'candidate_docs': statistics.fmean(row.candidate_docs for row in costs),
        'bm25_postings': statistics.fmean(row.bm25_postings for row in costs),
        'sae_postings': statistics.fmean(row.sae_postings for row in costs),
    }


def physical_macro_means(
    costs_by_dataset: dict[str, Sequence[QueryCost]],
) -> dict[str, float]:
    # Previous M40-M45 reports use a macro average across datasets. Keep M46
    # identical so selector costs are comparable with the established frontier.
    rows = {
        dataset: physical_means_from_costs(costs)
        for dataset, costs in costs_by_dataset.items()
    }
    return {
        key: statistics.fmean(row[key] for row in rows.values())
        for key in ['candidate_docs', 'bm25_postings', 'sae_postings']
    }


def build_profile_artifact(
    *,
    spec: ProfileSpec,
    contexts: dict[str, DatasetContext],
    encoded_queries: dict[str, list[EncodedQuery]],
    df_fractions: dict[str, torch.Tensor],
    bm25_scores: dict[str, dict[str, Bm25QueryScores]],
    final_k: int,
) -> ProfileArtifact:
    latents = {
        dataset: build_query_latents(
            encoded_queries=encoded_queries[dataset],
            df_fraction=df_fractions[dataset],
            pool_dims=spec.pool_dims,
            export_dims=spec.export_dims,
            fanout_power=spec.fanout_power,
        )
        for dataset in contexts
    }
    scored = {
        dataset: precompute_scores(
            context=context,
            latents=latents[dataset],
            bm25_scores=bm25_scores[dataset],
        )
        for dataset, context in contexts.items()
    }
    rankings = {
        dataset: rankings_for_profile(
            context=context,
            spec=spec,
            latents=latents[dataset],
            scored=scored[dataset],
            final_k=final_k,
        )
        for dataset, context in contexts.items()
    }
    costs: dict[str, dict[str, QueryCost]] = {}
    for dataset, context in contexts.items():
        latent_by_id = {row.record_id: row for row in latents[dataset]}
        costs[dataset] = {
            query.record_id: query_cost(
                context=context,
                query_id=query.record_id,
                query_text=query.text,
                latent=latent_by_id[query.record_id],
                bm25_scores=bm25_scores[dataset][query.record_id],
            )
            for query in context.queries
        }
    metrics = {
        dataset: metric_row(
            rankings[dataset],
            context.queries,
            context.quality_qrels,
        )
        for dataset, context in contexts.items()
    }
    means = {
        metric: statistics.fmean(metrics[dataset][metric] for dataset in contexts)
        for metric in METRICS
    }
    return ProfileArtifact(
        spec=spec,
        latents=latents,
        scored=scored,
        rankings=rankings,
        costs=costs,
        means=means,
        physical_means=physical_macro_means(
            {
                dataset: list(dataset_costs.values())
                for dataset, dataset_costs in costs.items()
            }
        ),
        hard_datasets={
            dataset: metrics[dataset]
            for dataset in HARD_DATASETS
            if dataset in metrics
        },
    )


def query_signals(
    *,
    context: DatasetContext,
    query: Any,
    high_latent: LatentRecord,
    high_cost: QueryCost,
    bm25_scores: Bm25QueryScores,
) -> QuerySignals:
    metadata = high_latent.metadata or {}
    return QuerySignals(
        content_mean_df=float(metadata.get('content_mean_df') or 0.0),
        content_high_df_share=float(metadata.get('content_high_df_share') or 0.0),
        bm25_concentration=bm25_concentration(bm25_scores.scores),
        query_length=len(tokenize(query.text)),
        high_sae_postings=high_cost.sae_postings,
        high_candidate_docs=high_cost.candidate_docs,
    )


def select_profile(
    *,
    policy: str,
    signals: QuerySignals,
    df_threshold: float,
    fanout_threshold: float,
    bm25_concentration_threshold: float,
) -> str:
    broad = (
        signals.content_mean_df >= df_threshold
        or signals.content_high_df_share >= 0.25
    )
    high_fanout = signals.high_sae_postings >= fanout_threshold
    bm25_confident = signals.bm25_concentration >= bm25_concentration_threshold
    if policy in {'m44_low_cost', 'm45_balanced', 'm45_high_quality'}:
        return policy
    if policy == 'df_to_m44':
        return 'm44_low_cost' if broad else 'm45_high_quality'
    if policy == 'df_to_balanced':
        return 'm45_balanced' if broad else 'm45_high_quality'
    if policy == 'fanout_to_m44':
        return 'm44_low_cost' if high_fanout else 'm45_high_quality'
    if policy == 'fanout_to_balanced':
        return 'm45_balanced' if high_fanout else 'm45_high_quality'
    if policy == 'df_or_fanout_to_m44':
        return 'm44_low_cost' if broad or high_fanout else 'm45_high_quality'
    if policy == 'df_or_fanout_to_balanced':
        return 'm45_balanced' if broad or high_fanout else 'm45_high_quality'
    if policy == 'df_m44_fanout_balanced':
        if broad:
            return 'm44_low_cost'
        return 'm45_balanced' if high_fanout else 'm45_high_quality'
    if policy == 'df_balanced_fanout_m44':
        if broad:
            return 'm45_balanced'
        return 'm44_low_cost' if high_fanout else 'm45_high_quality'
    if policy == 'bm25_confident_to_m44':
        return 'm44_low_cost' if bm25_confident else 'm45_high_quality'
    if policy == 'bm25_confident_to_balanced':
        return 'm45_balanced' if bm25_confident else 'm45_high_quality'
    if policy == 'df_or_bm25_to_m44':
        return (
            'm44_low_cost'
            if broad or bm25_confident
            else 'm45_high_quality'
        )
    if policy == 'df_or_bm25_to_balanced':
        return (
            'm45_balanced'
            if broad or bm25_confident
            else 'm45_high_quality'
        )
    raise ValueError(f'unsupported policy: {policy}')


def evaluate_policy(
    *,
    policy: str,
    contexts: dict[str, DatasetContext],
    artifacts: dict[str, ProfileArtifact],
    signals: dict[str, dict[str, QuerySignals]],
    df_threshold: float,
    fanout_threshold: float,
    bm25_concentration_threshold: float,
    final_k: int,
) -> dict[str, Any]:
    selected_counts: dict[str, int] = {name: 0 for name in artifacts}
    results: dict[str, dict[str, float]] = {}
    hard_results: dict[str, dict[str, float]] = {}
    selected_costs: dict[str, list[QueryCost]] = {}
    for dataset, context in contexts.items():
        rankings: dict[str, list[tuple[str, float]]] = {}
        selected_costs[dataset] = []
        for query in context.queries:
            selected = select_profile(
                policy=policy,
                signals=signals[dataset][query.record_id],
                df_threshold=df_threshold,
                fanout_threshold=fanout_threshold,
                bm25_concentration_threshold=bm25_concentration_threshold,
            )
            selected_counts[selected] += 1
            rankings[query.record_id] = artifacts[selected].rankings[
                dataset
            ][query.record_id][:final_k]
            selected_costs[dataset].append(
                artifacts[selected].costs[dataset][query.record_id]
            )
        row = metric_row(rankings, context.queries, context.quality_qrels)
        results[dataset] = row
        if dataset in HARD_DATASETS:
            hard_results[dataset] = row
    means = {
        metric: statistics.fmean(results[dataset][metric] for dataset in contexts)
        for metric in METRICS
    }
    physical = physical_macro_means(selected_costs)
    return {
        'policy': policy,
        'df_threshold': df_threshold,
        'fanout_threshold': fanout_threshold,
        'bm25_concentration_threshold': bm25_concentration_threshold,
        'mean': means,
        'hard_datasets': hard_results,
        'physical_means': physical,
        'selected_counts': selected_counts,
        'score': means['ndcg@10'] + means['map@100'],
        'quality_cost_score': (
            means['ndcg@10']
            + means['map@100']
            - 0.02 * (physical['sae_postings'] / 1465.3588561936403)
        ),
    }


def policy_grid(args: argparse.Namespace) -> list[tuple[str, float, float, float]]:
    rows: list[tuple[str, float, float, float]] = []
    static = ['m44_low_cost', 'm45_balanced', 'm45_high_quality']
    for policy in static:
        rows.append((policy, 0.12, 1500.0, 0.10))
    df_policies = ['df_to_m44', 'df_to_balanced']
    fanout_policies = ['fanout_to_m44', 'fanout_to_balanced']
    combined = [
        'df_or_fanout_to_m44',
        'df_or_fanout_to_balanced',
        'df_m44_fanout_balanced',
        'df_balanced_fanout_m44',
    ]
    bm25_policies = [
        'bm25_confident_to_m44',
        'bm25_confident_to_balanced',
        'df_or_bm25_to_m44',
        'df_or_bm25_to_balanced',
    ]
    for threshold in parse_float_csv(args.df_thresholds):
        for policy in df_policies:
            rows.append((policy, threshold, 1500.0, 0.10))
        for fanout_threshold in parse_float_csv(args.fanout_thresholds):
            for policy in combined:
                rows.append((policy, threshold, fanout_threshold, 0.10))
    for fanout_threshold in parse_float_csv(args.fanout_thresholds):
        for policy in fanout_policies:
            rows.append((policy, 0.12, fanout_threshold, 0.10))
    for concentration in parse_float_csv(args.bm25_concentration_thresholds):
        for policy in bm25_policies:
            rows.append((policy, 0.12, 1500.0, concentration))
    return rows


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M46 Profile Selector Sweep',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `elapsed_seconds`: `{payload['elapsed_seconds']:.1f}`",
        '',
        '## Static Profiles',
        '',
        '| Profile | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | TREC MAP | Candidate docs | SAE postings |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['static_profiles'].items():
        mean = row['mean']
        physical = row['physical_means']
        trec = row['hard_datasets'].get('trec-covid', {})
        lines.append(
            f'| `{name}` | {mean["recall@100"]:.4f} | '
            f'{mean["mrr@20"]:.4f} | {mean["ndcg@10"]:.4f} | '
            f'{mean["map@100"]:.4f} | {trec.get("map@100", 0.0):.4f} | '
            f'{physical["candidate_docs"]:.1f} | '
            f'{physical["sae_postings"]:.1f} |'
        )
    lines.extend(
        [
            '',
            '## Top Quality Rows',
            '',
            '| Rank | Policy | DF | Fanout | BM25 conc | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | TREC MAP | Candidate docs | SAE postings | Counts |',
            '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
        ]
    )
    for index, row in enumerate(payload['top_quality'], start=1):
        mean = row['mean']
        physical = row['physical_means']
        trec = row['hard_datasets'].get('trec-covid', {})
        counts = ', '.join(
            f'{name}:{count}'
            for name, count in row['selected_counts'].items()
            if count
        )
        lines.append(
            f'| {index} | `{row["policy"]}` | '
            f'{row["df_threshold"]:.2f} | {row["fanout_threshold"]:.0f} | '
            f'{row["bm25_concentration_threshold"]:.2f} | '
            f'{mean["recall@100"]:.4f} | {mean["mrr@20"]:.4f} | '
            f'{mean["ndcg@10"]:.4f} | {mean["map@100"]:.4f} | '
            f'{trec.get("map@100", 0.0):.4f} | '
            f'{physical["candidate_docs"]:.1f} | '
            f'{physical["sae_postings"]:.1f} | {counts} |'
        )
    lines.extend(
        [
            '',
            '## Top Quality-Cost Rows',
            '',
            '| Rank | Policy | DF | Fanout | BM25 conc | NDCG@10 | MAP@100 | TREC MAP | Candidate docs | SAE postings | Counts |',
            '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
        ]
    )
    for index, row in enumerate(payload['top_quality_cost'], start=1):
        mean = row['mean']
        physical = row['physical_means']
        trec = row['hard_datasets'].get('trec-covid', {})
        counts = ', '.join(
            f'{name}:{count}'
            for name, count in row['selected_counts'].items()
            if count
        )
        lines.append(
            f'| {index} | `{row["policy"]}` | '
            f'{row["df_threshold"]:.2f} | {row["fanout_threshold"]:.0f} | '
            f'{row["bm25_concentration_threshold"]:.2f} | '
            f'{mean["ndcg@10"]:.4f} | {mean["map@100"]:.4f} | '
            f'{trec.get("map@100", 0.0):.4f} | '
            f'{physical["candidate_docs"]:.1f} | '
            f'{physical["sae_postings"]:.1f} | {counts} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    ensure_dir(args.output_dir)
    ctx_args = context_args(args)
    contexts = {
        dataset: build_context(dataset=dataset, args=ctx_args)
        for dataset in args.datasets
    }
    device = resolve_device(args.device)
    model, vocab, checkpoint_config = load_checkpoint(args.checkpoint, device=device)
    latent_dims = int(checkpoint_config['latent_dims'])
    from research_sae_m31_joint_final_ranking_train import sae_df_fraction_tensor

    encoded_queries = {
        dataset: encode_queries(
            model=model,
            vocab=vocab,
            checkpoint_config=checkpoint_config,
            context=context,
            high_df_threshold=args.content_high_df_feature_threshold,
            device=device,
        )
        for dataset, context in contexts.items()
    }
    df_fractions = {
        dataset: sae_df_fraction_tensor(
            context=context,
            latent_dims=latent_dims,
            device=torch.device('cpu'),
        )
        for dataset, context in contexts.items()
    }
    bm25_scores = {
        dataset: precompute_bm25_scores(
            context=context,
            bm25_mode=args.bm25_mode,
        )
        for dataset, context in contexts.items()
    }
    artifacts = {
        spec.name: build_profile_artifact(
            spec=spec,
            contexts=contexts,
            encoded_queries=encoded_queries,
            df_fractions=df_fractions,
            bm25_scores=bm25_scores,
            final_k=args.top_k,
        )
        for spec in profile_specs()
    }
    high = artifacts['m45_high_quality']
    high_latents = {
        dataset: {row.record_id: row for row in high.latents[dataset]}
        for dataset in contexts
    }
    signals = {
        dataset: {
            query.record_id: query_signals(
                context=context,
                query=query,
                high_latent=high_latents[dataset][query.record_id],
                high_cost=high.costs[dataset][query.record_id],
                bm25_scores=bm25_scores[dataset][query.record_id],
            )
            for query in context.queries
        }
        for dataset, context in contexts.items()
    }
    rows = []
    for policy, df_threshold, fanout_threshold, bm25_conc in policy_grid(args):
        rows.append(
            evaluate_policy(
                policy=policy,
                contexts=contexts,
                artifacts=artifacts,
                signals=signals,
                df_threshold=df_threshold,
                fanout_threshold=fanout_threshold,
                bm25_concentration_threshold=bm25_conc,
                final_k=args.top_k,
            )
        )
    top_quality = sorted(rows, key=lambda row: row['score'], reverse=True)
    top_quality_cost = sorted(
        rows,
        key=lambda row: row['quality_cost_score'],
        reverse=True,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            'checkpoint': str(args.checkpoint),
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'teacher_run': args.teacher_run,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'df_thresholds': args.df_thresholds,
            'fanout_thresholds': args.fanout_thresholds,
            'bm25_concentration_thresholds': (
                args.bm25_concentration_thresholds
            ),
        },
        'static_profiles': {
            name: {
                'spec': artifacts[name].spec.__dict__,
                'mean': artifacts[name].means,
                'hard_datasets': artifacts[name].hard_datasets,
                'physical_means': artifacts[name].physical_means,
            }
            for name in artifacts
        },
        'top_quality': top_quality[: args.top_n],
        'top_quality_cost': top_quality_cost[: args.top_n],
        'all_results': rows,
    }
    write_json(args.output_dir / 'm46_profile_selector_sweep.json', payload)
    render_markdown(payload, args.output_dir / 'm46_profile_selector_sweep.md')
    print(f'wrote M46 profile selector sweep -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
