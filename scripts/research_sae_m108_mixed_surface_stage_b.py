#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch

from research_sae_m101_batched_stage_b_ranker import (
    BatchedCandidateResidualRanker,
    padded_batch,
)
from research_sae_m102_runtime_scorer_candidate_path import (
    build_residual_rows_with_meta,
)
from research_sae_m104_postings_stage_b_ranker import (
    build_residual_rows_with_train_meta,
    choose_device,
    initialize_from_fixed_scorer,
    renormalize_query_features,
    split_indices,
    train_loss,
)
from research_sae_m105_multiconfig_postings_stage_b import (
    DEFAULT_CONFIGS,
    average_metrics,
    evaluate_model,
    export_multiconfig_payload,
    load_multiconfig_data,
    quality_score,
    validation_selection_score,
)
from research_sae_m107_export_transfer_eval import build_rows as build_transfer_rows
from research_sae_common import write_json


DEFAULT_PRIMARY_ROOT = Path(
    '/home/huoju/leask/runs/m107-m81-fulltrain-m96-materialized'
    '/m21_payload_root/m107_m81_fulltrain',
)
DEFAULT_TRANSFER_ROOT = Path(
    '/home/huoju/leask/runs/m97-stage-a-validation-v2'
    '/m21_payload_root/m97_stage_a_eval',
)
DEFAULT_M101_EXPORT_JSON = Path(
    '/home/huoju/leask/runs/m101-batched-stage-b-ranker-v0'
    '/m101_stage_b_ranker_export.json',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m108-mixed-surface-stage-b-v0',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M108 trains on the full M81 supervision surface while selecting '
            'checkpoints against both M81 validation and M97 transfer '
            'validation. This tests whether larger supervision can preserve '
            'the compact M105 M97-local ranking delta.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_PRIMARY_ROOT)
    parser.add_argument(
        '--transfer-corpus-root',
        type=Path,
        default=DEFAULT_TRANSFER_ROOT,
    )
    parser.add_argument('--latent-run', default='m96_k512')
    parser.add_argument('--m101-export-json', type=Path, default=DEFAULT_M101_EXPORT_JSON)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', default='plain')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-configs', default=DEFAULT_CONFIGS)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=260)
    parser.add_argument('--learning-rate', type=float, default=0.006)
    parser.add_argument('--hidden-dim', type=int, default=48)
    parser.add_argument('--residual-max', type=float, default=0.20)
    parser.add_argument('--teacher-weight', type=float, default=0.50)
    parser.add_argument('--qrel-weight', type=float, default=0.95)
    parser.add_argument('--pairwise-weight', type=float, default=0.60)
    parser.add_argument('--regularization-weight', type=float, default=0.020)
    parser.add_argument('--fixed-sae-weight', type=float, default=2.0)
    parser.add_argument('--teacher-temperature', type=float, default=0.75)
    parser.add_argument('--pairwise-negatives', type=int, default=96)
    parser.add_argument('--cost-penalty-weight', type=float, default=0.025)
    parser.add_argument('--primary-selection-weight', type=float, default=1.0)
    parser.add_argument('--transfer-selection-weight', type=float, default=1.0)
    parser.add_argument('--transfer-train-weight', type=float, default=0.0)
    parser.add_argument(
        '--normalization-mode',
        choices=['primary', 'combined'],
        default='primary',
    )
    parser.add_argument('--seed', type=int, default=108)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def metric_delta(
    average: dict[str, Any],
    *,
    split: str,
    run: str = 'm105_multiconfig_ranker',
) -> dict[str, float]:
    fixed = average[split]['fixed_bm25_sae']
    model = average[split][run]
    return {
        key: model[key] - fixed[key]
        for key in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
    }


def split_selection_score(
    metrics: dict[str, Any],
    *,
    split: str,
) -> float:
    average = average_metrics(metrics)
    fixed = average[split]['fixed_bm25_sae']
    model = average[split]['m105_multiconfig_ranker']
    ndcg_gap = max(0.0, fixed['ndcg@10'] - model['ndcg@10'])
    map_gap = max(0.0, fixed['map@100'] - model['map@100'])
    mrr_gap = max(0.0, fixed['mrr@20'] - model['mrr@20'])
    return (
        quality_score(model)
        - 0.75 * ndcg_gap
        - 0.50 * map_gap
        - 0.25 * mrr_gap
    )


def mixed_selection_score(
    *,
    primary_metrics: dict[str, Any],
    transfer_metrics: dict[str, Any],
    primary_costs: dict[str, dict[str, float]],
    transfer_costs: dict[str, dict[str, float]],
    args: argparse.Namespace,
) -> dict[str, float]:
    primary_score = validation_selection_score(
        primary_metrics,
        primary_costs,
        cost_penalty_weight=args.cost_penalty_weight,
    )
    # Reuse the same cost-aware validator on the transfer validation split.
    # This keeps the M97-local signal in model selection without touching
    # transfer holdout/eval, which remain the acceptance surfaces.
    transfer_score = validation_selection_score(
        transfer_metrics,
        transfer_costs,
        cost_penalty_weight=args.cost_penalty_weight,
    )
    combined = (
        args.primary_selection_weight * primary_score
        + args.transfer_selection_weight * transfer_score
    )
    return {
        'combined': combined,
        'primary_validation': primary_score,
        'transfer_validation': transfer_score,
    }


def build_transfer_surface(
    *,
    args: argparse.Namespace,
    feature_meta: dict[str, Any],
) -> tuple[list, dict[str, list[int]], dict[str, dict[str, float]], dict[str, Any]]:
    transfer_args = SimpleNamespace(
        corpus_root=args.transfer_corpus_root,
        latent_run=args.latent_run,
        score_mode=args.score_mode,
        bm25_mode=args.bm25_mode,
        top_k=args.top_k,
        candidate_configs=args.candidate_configs,
        sae_query_max_df_ratio=args.sae_query_max_df_ratio,
        max_queries=args.max_queries,
    )
    transfer_export = {'feature_meta': feature_meta}
    rows, indices_by_config, qrels, data = build_transfer_rows(
        transfer_args,
        transfer_export,
    )
    return rows, indices_by_config, qrels, data


def render_average_table(
    lines: list[str],
    *,
    title: str,
    average: dict[str, Any],
) -> None:
    lines.extend([
        '',
        f'## {title}',
        '',
        '| Split | Run | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for split in ['validation', 'holdout', 'eval', 'all']:
        for run in ['fixed_bm25_sae', 'm105_multiconfig_ranker']:
            row = average[split][run]
            run_name = 'm108_mixed_ranker' if run == 'm105_multiconfig_ranker' else run
            lines.append(
                f"| `{split}` | `{run_name}` | {row['recall@100']:.4f} | "
                f"{row['mrr@20']:.4f} | {row['ndcg@10']:.4f} | "
                f"{row['map@100']:.4f} |"
            )


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    primary_avg = payload['primary_average_metrics']
    transfer_avg = payload['transfer_average_metrics']
    lines = [
        '# SAE M108 Mixed-Surface Stage-B Report',
        '',
        'M108 trains the postings Stage-B ranker on the full M81 supervision ',
        'surface, but checkpoint selection also evaluates the original ',
        'M105/M97 transfer validation surface. The goal is to keep M107 scale ',
        'while recovering M105-local ranking quality before SQL-facing work.',
        '',
        '## Data',
        '',
        '| Surface | Documents | Queries | Runtime Rows |',
        '| --- | ---: | ---: | ---: |',
        (
            f"| Primary M81 | {payload['primary_data']['documents']} | "
            f"{payload['primary_data']['queries']} | "
            f"{payload['primary_data']['runtime_rows']} |"
        ),
        (
            f"| Transfer M97 | {payload['transfer_data']['documents']} | "
            f"{payload['transfer_data']['queries']} | "
            f"{payload['transfer_data']['runtime_rows']} |"
        ),
    ]
    render_average_table(lines, title='Primary M81 Average Metrics', average=primary_avg)
    render_average_table(
        lines,
        title='Transfer M97 Average Metrics',
        average=transfer_avg,
    )
    lines.extend([
        '',
        '## Deltas Vs Fixed BM25+SAE',
        '',
        '| Surface | Split | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for surface, average in [
        ('primary', primary_avg),
        ('transfer', transfer_avg),
    ]:
        for split in ['validation', 'holdout', 'eval']:
            delta = metric_delta(average, split=split)
            lines.append(
                f"| `{surface}` | `{split}` | "
                f"{delta['recall@100']:+.4f} | "
                f"{delta['mrr@20']:+.4f} | "
                f"{delta['ndcg@10']:+.4f} | "
                f"{delta['map@100']:+.4f} |"
            )
    decision = payload['decision']
    lines.extend([
        '',
        '## Training',
        '',
        f"- `best_epoch`: `{payload['training']['best_epoch']}`",
        f"- `best_combined_selection_score`: "
        f"`{payload['training']['best_selection']['combined']:.6f}`",
        f"- `elapsed_seconds`: `{payload['training']['elapsed_seconds']:.2f}`",
        f"- `device`: `{payload['config']['device']}`",
        '',
        '## Decision',
        '',
        f"- Status: `{decision['status']}`.",
        f"- Transfer eval NDCG delta: "
        f"`{decision['transfer_eval_delta']['ndcg@10']:+.4f}`.",
        f"- Transfer eval MAP delta: "
        f"`{decision['transfer_eval_delta']['map@100']:+.4f}`.",
        f"- Primary eval NDCG delta: "
        f"`{decision['primary_eval_delta']['ndcg@10']:+.4f}`.",
        '',
        decision['summary'],
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def decision_summary(payload: dict[str, Any]) -> dict[str, Any]:
    primary_delta = metric_delta(payload['primary_average_metrics'], split='eval')
    transfer_delta = metric_delta(payload['transfer_average_metrics'], split='eval')
    transfer_map = transfer_delta['map@100']
    transfer_ndcg = transfer_delta['ndcg@10']
    primary_ok = primary_delta['ndcg@10'] > 0.0 and primary_delta['map@100'] > 0.0
    transfer_ok = transfer_ndcg > 0.0 and transfer_map > 0.0
    near_m105 = transfer_ndcg >= 0.0035 and transfer_map >= 0.0035
    if primary_ok and transfer_ok and near_m105:
        status = 'mixed-surface-pass'
        summary = (
            'The mixed-surface checkpoint keeps primary-surface gains and '
            'recovers most of the M105 M97-local NDCG/MAP delta. It can be '
            'used for the next narrow runtime-contract experiment.'
        )
    elif primary_ok and transfer_ok:
        status = 'transfer-positive-below-m105'
        summary = (
            'The mixed-surface checkpoint is safe and positive on both '
            'surfaces, but it still does not recover enough M105 M97-local '
            'ranking delta. Keep Stage-B research before SQL-facing work.'
        )
    else:
        status = 'mixed-surface-fail'
        summary = (
            'The mixed-surface checkpoint does not beat fixed BM25+SAE on '
            'both primary and transfer eval surfaces. Do not proceed to '
            'runtime integration from this checkpoint.'
        )
    return {
        'status': status,
        'primary_eval_delta': primary_delta,
        'transfer_eval_delta': transfer_delta,
        'summary': summary,
    }


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    device = choose_device(args.device)
    m101_export = json.loads(args.m101_export_json.read_text(encoding='utf-8'))

    primary_rows, config_names, primary_indices, primary_qrels, primary_meta = (
        load_multiconfig_data(args, m101_export)
    )
    transfer_rows, transfer_indices, transfer_qrels, transfer_data = (
        build_transfer_surface(
            args=args,
            feature_meta=primary_meta['feature_meta'],
        )
    )

    if args.normalization_mode == 'combined':
        combined_rows = primary_rows + transfer_rows
        combined_rows, combined_feature_meta = renormalize_query_features(
            combined_rows,
            primary_meta['feature_meta'],
        )
        primary_count = len(primary_rows)
        primary_rows = combined_rows[:primary_count]
        transfer_rows = combined_rows[primary_count:]
        primary_meta['feature_meta'] = combined_feature_meta

    if args.normalization_mode == 'combined':
        combined_residual_rows, candidate_meta = build_residual_rows_with_train_meta(
            primary_rows + transfer_rows,
        )
        primary_count = len(primary_rows)
        primary_residual_rows = combined_residual_rows[:primary_count]
        transfer_residual_rows = combined_residual_rows[primary_count:]
    else:
        primary_residual_rows, candidate_meta = build_residual_rows_with_train_meta(
            primary_rows,
        )
        transfer_residual_rows = build_residual_rows_with_meta(
            [row.row for row in transfer_rows],
            candidate_meta,
        )

    primary_batch = padded_batch(primary_residual_rows).to(device)
    train_indices = split_indices(primary_batch, 'train').to(device)
    transfer_batch = padded_batch(transfer_residual_rows).to(device)
    transfer_train_indices = split_indices(transfer_batch, 'train').to(device)

    model = BatchedCandidateResidualRanker(
        query_feature_dim=primary_batch.query_features.shape[1],
        candidate_feature_dim=primary_batch.candidate_features.shape[2],
        hidden_dim=args.hidden_dim,
        residual_max=args.residual_max,
    ).to(device)
    initialize_from_fixed_scorer(model, fixed_sae_weight=args.fixed_sae_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_selection = {
        'combined': float('-inf'),
        'primary_validation': float('-inf'),
        'transfer_validation': float('-inf'),
    }
    history = []

    def evaluate_current() -> tuple[dict[str, Any], dict[str, Any]]:
        primary_metrics = evaluate_model(
            rows=primary_rows,
            indices_by_config=primary_indices,
            batch=primary_batch,
            model=model,
            qrels=primary_qrels,
            fixed_sae_weight=args.fixed_sae_weight,
            top_k=args.top_k,
        )
        transfer_metrics = evaluate_model(
            rows=transfer_rows,
            indices_by_config=transfer_indices,
            batch=transfer_batch,
            model=model,
            qrels=transfer_qrels,
            fixed_sae_weight=args.fixed_sae_weight,
            top_k=args.top_k,
        )
        return primary_metrics, transfer_metrics

    def evaluate_selection() -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
        primary_metrics, transfer_metrics = evaluate_current()
        selection = mixed_selection_score(
            primary_metrics=primary_metrics,
            transfer_metrics=transfer_metrics,
            primary_costs=primary_meta['data']['config_costs'],
            transfer_costs=transfer_data['config_costs'],
            args=args,
        )
        return primary_metrics, transfer_metrics, selection

    primary_metrics, transfer_metrics, selection = evaluate_selection()
    best_epoch = 0
    best_selection = selection
    best_state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }
    history.append({
        'epoch': 0,
        'loss': None,
        'selection': selection,
        'primary_validation': average_metrics(primary_metrics)['validation'],
        'transfer_validation': average_metrics(transfer_metrics)['validation'],
    })
    print(
        'epoch=0 loss=nan '
        f"score={selection['combined']:.6f} "
        f"primary={selection['primary_validation']:.6f} "
        f"transfer={selection['transfer_validation']:.6f}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = train_loss(
            model,
            primary_batch,
            train_indices,
            qrel_weight=args.qrel_weight,
            teacher_weight=args.teacher_weight,
            pairwise_weight=args.pairwise_weight,
            regularization_weight=args.regularization_weight,
            fixed_sae_weight=args.fixed_sae_weight,
            teacher_temperature=args.teacher_temperature,
            pairwise_negatives=args.pairwise_negatives,
        )
        transfer_loss_value: float | None = None
        if args.transfer_train_weight > 0.0 and transfer_train_indices.numel() > 0:
            transfer_loss = train_loss(
                model,
                transfer_batch,
                transfer_train_indices,
                qrel_weight=args.qrel_weight,
                teacher_weight=args.teacher_weight,
                pairwise_weight=args.pairwise_weight,
                regularization_weight=args.regularization_weight,
                fixed_sae_weight=args.fixed_sae_weight,
                teacher_temperature=args.teacher_temperature,
                pairwise_negatives=args.pairwise_negatives,
            )
            transfer_loss_value = float(transfer_loss.item())
            loss = loss + args.transfer_train_weight * transfer_loss
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            primary_metrics, transfer_metrics, selection = evaluate_selection()
            primary_validation = average_metrics(primary_metrics)['validation']
            transfer_validation = average_metrics(transfer_metrics)['validation']
            history.append({
                'epoch': epoch,
                'loss': float(loss.item()),
                'transfer_loss': transfer_loss_value,
                'selection': selection,
                'primary_validation': primary_validation,
                'transfer_validation': transfer_validation,
            })
            print(
                f'epoch={epoch} loss={loss.item():.6f} '
                f"score={selection['combined']:.6f} "
                f"primary_ndcg="
                f"{primary_validation['m105_multiconfig_ranker']['ndcg@10']:.4f} "
                f"transfer_ndcg="
                f"{transfer_validation['m105_multiconfig_ranker']['ndcg@10']:.4f}",
                flush=True,
            )
            if selection['combined'] > best_selection['combined']:
                best_selection = selection
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }

    if best_state is not None:
        model.load_state_dict(best_state)
    primary_metrics, transfer_metrics = evaluate_current()
    export = export_multiconfig_payload(
        args,
        model,
        primary_meta['feature_meta'],
        candidate_meta,
        sorted(set(config_names)),
    )
    export['kind'] = 'm108_mixed_surface_stage_b_ranker'
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'corpus_root': str(args.corpus_root),
            'transfer_corpus_root': str(args.transfer_corpus_root),
            'latent_run': args.latent_run,
            'm101_export_json': str(args.m101_export_json),
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'top_k': args.top_k,
            'candidate_configs': args.candidate_configs,
            'epochs': args.epochs,
            'learning_rate': args.learning_rate,
            'hidden_dim': args.hidden_dim,
            'residual_max': args.residual_max,
            'teacher_weight': args.teacher_weight,
            'qrel_weight': args.qrel_weight,
            'pairwise_weight': args.pairwise_weight,
            'regularization_weight': args.regularization_weight,
            'fixed_sae_weight': args.fixed_sae_weight,
            'teacher_temperature': args.teacher_temperature,
            'cost_penalty_weight': args.cost_penalty_weight,
            'primary_selection_weight': args.primary_selection_weight,
            'transfer_selection_weight': args.transfer_selection_weight,
            'transfer_train_weight': args.transfer_train_weight,
            'normalization_mode': args.normalization_mode,
            'seed': args.seed,
            'device': str(device),
        },
        'primary_data': primary_meta['data'],
        'transfer_data': transfer_data,
        'feature_meta': primary_meta['feature_meta'],
        'candidate_feature_meta': candidate_meta,
        'training': {
            'best_epoch': best_epoch,
            'best_selection': best_selection,
            'elapsed_seconds': time.perf_counter() - started,
            'history': history,
        },
        'primary_metrics': primary_metrics,
        'primary_average_metrics': average_metrics(primary_metrics),
        'transfer_metrics': transfer_metrics,
        'transfer_average_metrics': average_metrics(transfer_metrics),
        'export': export,
    }
    payload['decision'] = decision_summary(payload)
    write_json(args.output_dir / 'm108_mixed_surface_stage_b.json', payload)
    write_json(
        args.output_dir / 'm108_mixed_surface_stage_b_export.json',
        payload['export'],
    )
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote M108 mixed-surface Stage-B -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
