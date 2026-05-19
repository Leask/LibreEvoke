#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from research_sae_common import ensure_dir, write_json
from research_sae_m29_query_ranking_train import (
    DEFAULT_DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_PREFIX_CACHE,
    metric_row,
)
from research_sae_m45_checkpoint_export_sweep import (
    context_args,
    encode_queries,
    precompute_bm25_scores,
    resolve_device,
)
from research_sae_m46_profile_selector_sweep import (
    HARD_DATASETS,
    METRICS,
    ProfileArtifact,
    QueryCost,
    build_profile_artifact,
    physical_macro_means,
    policy_grid,
    profile_specs,
    query_signals,
    select_profile,
)
from research_sae_text_atom_eval_checkpoint import load_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / 'results/sae/m40/lexical-df-gate-train-eval-current'
    / 'm31_joint_final_ranking_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m48/selector-holdout'

DATASET_FAMILIES = {
    'biomedical': ['nfcorpus', 'scifact', 'trec-covid'],
    'web_qa': ['cqadupstack', 'hotpotqa', 'msmarco', 'nq', 'quora'],
    'fact_entity': ['climate-fever', 'dbpedia-entity', 'fever'],
    'argument_finance_science': [
        'arguana',
        'fiqa',
        'scidocs',
        'webis-touche2020',
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M48 robustness check for the M46 runtime profile selector. It '
            'runs LODO and dataset-family holdouts without training a new '
            'encoder.'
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
    parser.add_argument('--cost-penalty', type=float, default=0.02)
    parser.add_argument('--canonical-policy', default='fanout_to_m44')
    parser.add_argument('--canonical-df-threshold', type=float, default=0.12)
    parser.add_argument('--canonical-fanout-threshold', type=float, default=3000.0)
    parser.add_argument('--canonical-bm25-concentration-threshold', type=float, default=0.10)
    parser.add_argument('--top-n', type=int, default=12)
    parser.add_argument('--device', default='mps')
    return parser.parse_args()


def quality_cost_score(
    *,
    metrics: dict[str, float],
    physical: dict[str, float],
    cost_penalty: float,
) -> float:
    return (
        metrics['ndcg@10']
        + metrics['map@100']
        - cost_penalty * (physical['sae_postings'] / 1465.3588561936403)
    )


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        metric: statistics.fmean(row[metric] for row in rows)
        for metric in METRICS
    }


def evaluate_policy_by_dataset(
    *,
    policy: str,
    contexts: dict[str, Any],
    artifacts: dict[str, ProfileArtifact],
    signals: dict[str, dict[str, Any]],
    df_threshold: float,
    fanout_threshold: float,
    bm25_concentration_threshold: float,
    final_k: int,
) -> dict[str, Any]:
    dataset_metrics = {}
    dataset_physical = {}
    selected_counts = {name: 0 for name in artifacts}
    for dataset, context in contexts.items():
        rankings = {}
        costs: list[QueryCost] = []
        counts = {name: 0 for name in artifacts}
        for query in context.queries:
            selected = select_profile(
                policy=policy,
                signals=signals[dataset][query.record_id],
                df_threshold=df_threshold,
                fanout_threshold=fanout_threshold,
                bm25_concentration_threshold=bm25_concentration_threshold,
            )
            selected_counts[selected] += 1
            counts[selected] += 1
            rankings[query.record_id] = artifacts[selected].rankings[
                dataset
            ][query.record_id][:final_k]
            costs.append(artifacts[selected].costs[dataset][query.record_id])
        dataset_metrics[dataset] = metric_row(
            rankings,
            context.queries,
            context.quality_qrels,
        )
        dataset_physical[dataset] = {
            'physical': physical_macro_means({dataset: costs}),
            'selected_counts': counts,
        }
    mean = mean_metrics(list(dataset_metrics.values()))
    physical = physical_macro_means(
        {
            dataset: [
                artifacts[select_profile(
                    policy=policy,
                    signals=signals[dataset][query.record_id],
                    df_threshold=df_threshold,
                    fanout_threshold=fanout_threshold,
                    bm25_concentration_threshold=(
                        bm25_concentration_threshold
                    ),
                )].costs[dataset][query.record_id]
                for query in context.queries
            ]
            for dataset, context in contexts.items()
        }
    )
    return {
        'policy': policy,
        'df_threshold': df_threshold,
        'fanout_threshold': fanout_threshold,
        'bm25_concentration_threshold': bm25_concentration_threshold,
        'mean': mean,
        'physical_means': physical,
        'score': mean['ndcg@10'] + mean['map@100'],
        'quality_cost_score': quality_cost_score(
            metrics=mean,
            physical=physical,
            cost_penalty=0.02,
        ),
        'selected_counts': selected_counts,
        'dataset_metrics': dataset_metrics,
        'dataset_physical': dataset_physical,
        'hard_datasets': {
            dataset: dataset_metrics[dataset]
            for dataset in HARD_DATASETS
            if dataset in dataset_metrics
        },
    }


def subset_physical_from_row(
    *,
    row: dict[str, Any],
    datasets: list[str],
) -> dict[str, float]:
    return {
        key: statistics.fmean(
            row['dataset_physical'][dataset]['physical'][key]
            for dataset in datasets
        )
        for key in ['candidate_docs', 'bm25_postings', 'sae_postings']
    }


def aggregate_subset_fixed(
    *,
    row: dict[str, Any],
    datasets: list[str],
    cost_penalty: float,
) -> dict[str, Any]:
    metrics = mean_metrics([row['dataset_metrics'][dataset] for dataset in datasets])
    physical = subset_physical_from_row(row=row, datasets=datasets)
    return {
        'mean': metrics,
        'physical_means': physical,
        'score': metrics['ndcg@10'] + metrics['map@100'],
        'quality_cost_score': quality_cost_score(
            metrics=metrics,
            physical=physical,
            cost_penalty=cost_penalty,
        ),
    }


def row_id(row: dict[str, Any]) -> str:
    return (
        f"{row['policy']}|df={row['df_threshold']:.2f}"
        f"|fanout={row['fanout_threshold']:.0f}"
        f"|bm25={row['bm25_concentration_threshold']:.2f}"
    )


def select_best_for_subset(
    *,
    rows: list[dict[str, Any]],
    train_datasets: list[str],
    cost_penalty: float,
) -> dict[str, Any]:
    ranked = sorted(
        rows,
        key=lambda row: aggregate_subset_fixed(
            row=row,
            datasets=train_datasets,
            cost_penalty=cost_penalty,
        )['quality_cost_score'],
        reverse=True,
    )
    return ranked[0]


def lodo_report(
    *,
    rows: list[dict[str, Any]],
    canonical: dict[str, Any],
    datasets: list[str],
    cost_penalty: float,
) -> list[dict[str, Any]]:
    output = []
    for heldout in datasets:
        train = [dataset for dataset in datasets if dataset != heldout]
        selected = select_best_for_subset(
            rows=rows,
            train_datasets=train,
            cost_penalty=cost_penalty,
        )
        selected_eval = aggregate_subset_fixed(
            row=selected,
            datasets=[heldout],
            cost_penalty=cost_penalty,
        )
        canonical_eval = aggregate_subset_fixed(
            row=canonical,
            datasets=[heldout],
            cost_penalty=cost_penalty,
        )
        output.append(
            {
                'heldout': heldout,
                'selected_policy': row_id(selected),
                'selected_eval': selected_eval,
                'canonical_eval': canonical_eval,
                'selected_minus_canonical': {
                    metric: (
                        selected_eval['mean'][metric]
                        - canonical_eval['mean'][metric]
                    )
                    for metric in METRICS
                },
            }
        )
    return output


def family_report(
    *,
    rows: list[dict[str, Any]],
    canonical: dict[str, Any],
    datasets: list[str],
    cost_penalty: float,
) -> list[dict[str, Any]]:
    output = []
    for family, heldout_candidates in DATASET_FAMILIES.items():
        heldout = [
            dataset for dataset in heldout_candidates
            if dataset in datasets
        ]
        if not heldout:
            continue
        train = [dataset for dataset in datasets if dataset not in heldout]
        selected = select_best_for_subset(
            rows=rows,
            train_datasets=train,
            cost_penalty=cost_penalty,
        )
        selected_eval = aggregate_subset_fixed(
            row=selected,
            datasets=heldout,
            cost_penalty=cost_penalty,
        )
        canonical_eval = aggregate_subset_fixed(
            row=canonical,
            datasets=heldout,
            cost_penalty=cost_penalty,
        )
        output.append(
            {
                'family': family,
                'heldout_datasets': heldout,
                'selected_policy': row_id(selected),
                'selected_eval': selected_eval,
                'canonical_eval': canonical_eval,
                'selected_minus_canonical': {
                    metric: (
                        selected_eval['mean'][metric]
                        - canonical_eval['mean'][metric]
                    )
                    for metric in METRICS
                },
            }
        )
    return output


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    canonical = payload['canonical']
    lines = [
        '# SAE M48 Selector Holdout Robustness',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `elapsed_seconds`: `{payload['elapsed_seconds']:.1f}`",
        '',
        '## Canonical Selector',
        '',
        f"- `policy`: `{canonical['policy']}`",
        f"- `fanout_threshold`: `{canonical['fanout_threshold']:.0f}`",
        '',
        '| Recall@100 | MRR@20 | NDCG@10 | MAP@100 | TREC MAP | Candidate docs | SAE postings |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            f'| {canonical["mean"]["recall@100"]:.4f} | '
            f'{canonical["mean"]["mrr@20"]:.4f} | '
            f'{canonical["mean"]["ndcg@10"]:.4f} | '
            f'{canonical["mean"]["map@100"]:.4f} | '
            f'{canonical["hard_datasets"]["trec-covid"]["map@100"]:.4f} | '
            f'{canonical["physical_means"]["candidate_docs"]:.1f} | '
            f'{canonical["physical_means"]["sae_postings"]:.1f} |'
        ),
        '',
        '## LODO Selection',
        '',
        '| Heldout | Selected policy | ΔRecall | ΔMRR | ΔNDCG | ΔMAP |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['lodo']:
        delta = row['selected_minus_canonical']
        lines.append(
            f'| `{row["heldout"]}` | `{row["selected_policy"]}` | '
            f'{delta["recall@100"]:+.4f} | {delta["mrr@20"]:+.4f} | '
            f'{delta["ndcg@10"]:+.4f} | {delta["map@100"]:+.4f} |'
        )
    lines.extend(
        [
            '',
            '## Family Holdout Selection',
            '',
            '| Family | Heldout datasets | Selected policy | ΔRecall | ΔMRR | ΔNDCG | ΔMAP |',
            '| --- | --- | --- | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in payload['families']:
        delta = row['selected_minus_canonical']
        heldout = ', '.join(f'`{dataset}`' for dataset in row['heldout_datasets'])
        lines.append(
            f'| `{row["family"]}` | {heldout} | '
            f'`{row["selected_policy"]}` | '
            f'{delta["recall@100"]:+.4f} | {delta["mrr@20"]:+.4f} | '
            f'{delta["ndcg@10"]:+.4f} | {delta["map@100"]:+.4f} |'
        )
    lines.extend(
        [
            '',
            '## Top Full15 Selectors',
            '',
            '| Rank | Policy | Recall@100 | NDCG@10 | MAP@100 | TREC MAP | SAE postings |',
            '| ---: | --- | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for index, row in enumerate(payload['top_full15'], start=1):
        lines.append(
            f'| {index} | `{row["id"]}` | '
            f'{row["mean"]["recall@100"]:.4f} | '
            f'{row["mean"]["ndcg@10"]:.4f} | '
            f'{row["mean"]["map@100"]:.4f} | '
            f'{row["hard_datasets"].get("trec-covid", {}).get("map@100", 0.0):.4f} | '
            f'{row["physical_means"]["sae_postings"]:.1f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    ensure_dir(args.output_dir)
    ctx_args = context_args(args)
    from research_sae_m29_query_ranking_train import build_context
    from research_sae_m31_joint_final_ranking_train import sae_df_fraction_tensor

    contexts = {
        dataset: build_context(dataset=dataset, args=ctx_args)
        for dataset in args.datasets
    }
    device = resolve_device(args.device)
    model, vocab, checkpoint_config = load_checkpoint(args.checkpoint, device=device)
    latent_dims = int(checkpoint_config['latent_dims'])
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
        row = evaluate_policy_by_dataset(
            policy=policy,
            contexts=contexts,
            artifacts=artifacts,
            signals=signals,
            df_threshold=df_threshold,
            fanout_threshold=fanout_threshold,
            bm25_concentration_threshold=bm25_conc,
            final_k=args.top_k,
        )
        row['id'] = row_id(row)
        row['quality_cost_score'] = quality_cost_score(
            metrics=row['mean'],
            physical=row['physical_means'],
            cost_penalty=args.cost_penalty,
        )
        rows.append(row)
    canonical = None
    for row in rows:
        if (
            row['policy'] == args.canonical_policy
            and abs(row['df_threshold'] - args.canonical_df_threshold) < 1.0e-9
            and abs(row['fanout_threshold'] - args.canonical_fanout_threshold)
            < 1.0e-9
            and abs(
                row['bm25_concentration_threshold']
                - args.canonical_bm25_concentration_threshold
            )
            < 1.0e-9
        ):
            canonical = row
            break
    if canonical is None:
        raise RuntimeError('canonical selector not found in policy grid')
    top_full15 = sorted(
        rows,
        key=lambda row: row['quality_cost_score'],
        reverse=True,
    )[: args.top_n]
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            'checkpoint': str(args.checkpoint),
            'datasets': args.datasets,
            'cost_penalty': args.cost_penalty,
            'canonical_policy': args.canonical_policy,
            'canonical_fanout_threshold': args.canonical_fanout_threshold,
        },
        'canonical': canonical,
        'top_full15': top_full15,
        'lodo': lodo_report(
            rows=rows,
            canonical=canonical,
            datasets=args.datasets,
            cost_penalty=args.cost_penalty,
        ),
        'families': family_report(
            rows=rows,
            canonical=canonical,
            datasets=args.datasets,
            cost_penalty=args.cost_penalty,
        ),
    }
    write_json(args.output_dir / 'm48_selector_holdout.json', payload)
    render_markdown(payload, args.output_dir / 'm48_selector_holdout.md')
    print(f'wrote M48 selector holdout -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
