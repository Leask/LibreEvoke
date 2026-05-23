#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_block_max_sim import doc_impacts, latent_df
from research_sae_candidate_budget_rerank import (
    build_doc_indices_by_dim,
    build_postings_by_dim,
)
from research_sae_common import load_latent_records, write_json
from research_sae_m101_batched_stage_b_ranker import (
    BatchedCandidateResidualRanker,
    padded_batch,
)
from research_sae_m103_postings_runtime_candidate_path import (
    DEFAULT_CORPUS_ROOT,
    DEFAULT_EXPORT_JSON,
    RunConfig,
    RuntimeCandidateRow,
    build_bm25_postings_for_mode,
    build_query_contexts,
    build_rankings,
    generate_runtime_rows,
    load_qrels,
    load_text_records,
    summarize_quality,
    trace_summary,
)
from research_sae_m104_postings_stage_b_ranker import (
    build_residual_rows_with_train_meta,
    choose_device,
    fixed_score_tensor,
    initialize_from_fixed_scorer,
    renormalize_query_features,
    split_indices,
    train_loss,
)


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m105-multiconfig-postings-stage-b-v0',
)
DEFAULT_CONFIGS = '8:16:100,8:32:100,16:16:100,16:32:100'


@dataclass(frozen=True)
class ConfiguredRows:
    config: RunConfig
    rows: list[RuntimeCandidateRow]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M105 trains one postings Stage-B residual ranker across multiple '
            'candidate-generation configs and reports a cost/quality frontier.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--latent-run', default='m96_k512')
    parser.add_argument('--m101-export-json', type=Path, default=DEFAULT_EXPORT_JSON)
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
    parser.add_argument('--teacher-weight', type=float, default=0.55)
    parser.add_argument('--qrel-weight', type=float, default=0.85)
    parser.add_argument('--pairwise-weight', type=float, default=0.45)
    parser.add_argument('--regularization-weight', type=float, default=0.025)
    parser.add_argument('--fixed-sae-weight', type=float, default=2.0)
    parser.add_argument('--teacher-temperature', type=float, default=0.75)
    parser.add_argument('--pairwise-negatives', type=int, default=48)
    parser.add_argument('--cost-penalty-weight', type=float, default=0.025)
    parser.add_argument('--seed', type=int, default=105)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def parse_candidate_configs(value: str) -> list[RunConfig]:
    configs = []
    seen = set()
    for raw_part in value.split(','):
        part = raw_part.strip()
        if not part:
            continue
        pieces = part.replace('/', ':').replace('-', ':').split(':')
        if len(pieces) != 3:
            raise ValueError(
                'candidate configs must be active:postings:bm25 triples',
            )
        config = RunConfig(
            active_dims=int(pieces[0]),
            postings_per_dim=int(pieces[1]),
            bm25_candidate_k=int(pieces[2]),
        )
        key = (config.active_dims, config.postings_per_dim, config.bm25_candidate_k)
        if any(value < 0 for value in key):
            raise ValueError('candidate config values must be >= 0')
        if key not in seen:
            configs.append(config)
            seen.add(key)
    if not configs:
        raise ValueError('at least one candidate config is required')
    return configs


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def query_split_map(rows: Sequence[RuntimeCandidateRow]) -> dict[str, str]:
    by_family: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_family[row.family].add(row.query_id)
    output = {}
    for family, query_ids in by_family.items():
        ordered = sorted(
            query_ids,
            key=lambda query_id: (
                zlib.crc32(query_id.encode('utf-8')),
                query_id,
            ),
        )
        count = len(ordered)
        if count == 1:
            split_names = ['train']
        elif count == 2:
            split_names = ['train', 'holdout']
        else:
            train_cut = max(1, int(count * 0.70))
            validation_cut = max(train_cut + 1, int(count * 0.85))
            validation_cut = min(validation_cut, count - 1)
            split_names = []
            for index in range(count):
                if index < train_cut:
                    split_names.append('train')
                elif index < validation_cut:
                    split_names.append('validation')
                else:
                    split_names.append('holdout')
        for query_id, split in zip(ordered, split_names):
            output[query_id] = split
    return output


def with_split(row: RuntimeCandidateRow, split: str) -> RuntimeCandidateRow:
    return replace(
        row,
        split=split,
        row=replace(row.row, split=split),
    )


def apply_query_splits(
    rows_by_config: Sequence[ConfiguredRows],
) -> list[ConfiguredRows]:
    first_rows = rows_by_config[0].rows
    split_map = query_split_map(first_rows)
    output = []
    for configured in rows_by_config:
        rows = [
            with_split(row, split_map[row.query_id])
            for row in configured.rows
        ]
        output.append(ConfiguredRows(config=configured.config, rows=rows))
    return output


def split_flat_rows(
    rows_by_config: Sequence[ConfiguredRows],
) -> tuple[list[RuntimeCandidateRow], list[str], dict[str, list[int]]]:
    rows = []
    config_names = []
    indices_by_config: dict[str, list[int]] = {}
    for configured in rows_by_config:
        name = configured.config.name
        indices_by_config[name] = []
        for row in configured.rows:
            indices_by_config[name].append(len(rows))
            config_names.append(name)
            rows.append(row)
    return rows, config_names, indices_by_config


def regroup_flat_rows(
    rows: Sequence[RuntimeCandidateRow],
    rows_by_config: Sequence[ConfiguredRows],
) -> list[ConfiguredRows]:
    output = []
    offset = 0
    for configured in rows_by_config:
        count = len(configured.rows)
        output.append(
            ConfiguredRows(
                config=configured.config,
                rows=list(rows[offset: offset + count]),
            ),
        )
        offset += count
    return output


def load_multiconfig_data(
    args: argparse.Namespace,
    m101_export: dict[str, Any],
) -> tuple[
    list[RuntimeCandidateRow],
    list[str],
    dict[str, list[int]],
    dict[str, dict[str, float]],
    dict[str, Any],
]:
    documents = load_text_records(args.corpus_root / 'documents.jsonl')
    queries = load_text_records(args.corpus_root / 'queries.jsonl')
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    qrels = load_qrels(args.corpus_root / 'quality_qrels.json')
    latent_root = args.corpus_root / args.latent_run
    doc_latents = load_latent_records(latent_root / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_root / 'query_latents.jsonl')
    if args.max_queries > 0:
        allowed = {query.record_id for query in queries}
        query_latents = [
            latent for latent in query_latents if latent.record_id in allowed
        ]
    impacts = doc_impacts(doc_latents, score_mode=args.score_mode)
    df = latent_df(doc_latents)
    postings_by_dim = build_postings_by_dim(
        impacts=impacts,
        documents=documents,
    )
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    contexts = build_query_contexts(
        queries=queries,
        query_latents_by_id={latent.record_id: latent for latent in query_latents},
        bm25_postings=bm25_postings,
        bm25_mode=args.bm25_mode,
        df=df,
        max_df=max_df,
    )
    rows_by_config = []
    doc_indices_cache: dict[int, dict[int, tuple[int, ...]]] = {}
    for config in parse_candidate_configs(args.candidate_configs):
        if config.postings_per_dim not in doc_indices_cache:
            doc_indices_cache[config.postings_per_dim] = build_doc_indices_by_dim(
                postings_by_dim=postings_by_dim,
                postings_per_dim=config.postings_per_dim,
            )
        print(f'generate {config.name}', flush=True)
        rows = generate_runtime_rows(
            config=config,
            documents=documents,
            contexts=contexts,
            qrels=qrels,
            impacts=impacts,
            df=df,
            doc_indices_by_dim=doc_indices_cache[config.postings_per_dim],
            feature_meta=m101_export['feature_meta'],
            top_k=args.top_k,
        )
        rows_by_config.append(ConfiguredRows(config=config, rows=rows))
    split_configs = apply_query_splits(rows_by_config)
    flat_rows, config_names, indices_by_config = split_flat_rows(split_configs)
    renormalized, feature_meta = renormalize_query_features(
        flat_rows,
        m101_export['feature_meta'],
    )
    normalized_configs = regroup_flat_rows(renormalized, split_configs)
    flat_rows, config_names, indices_by_config = split_flat_rows(normalized_configs)
    split_counts = {
        split: sum(1 for row in flat_rows if row.split == split)
        for split in ['train', 'validation', 'holdout']
    }
    data = {
        'documents': len(documents),
        'queries': len(queries),
        'runtime_rows': len(flat_rows),
        **{f'{key}_rows': value for key, value in split_counts.items()},
        'candidate_configs': [configured.config.name for configured in rows_by_config],
        'bm25_terms': bm25_stats['dimensions'],
        'bm25_postings': bm25_stats['postings'],
        'sae_dims': len(postings_by_dim),
        'sae_postings': sum(len(rows) for rows in postings_by_dim.values()),
        'config_costs': {
            configured.config.name: trace_summary(
                [row.trace for row in configured.rows],
            )
            for configured in normalized_configs
        },
    }
    return flat_rows, config_names, indices_by_config, qrels, {
        'data': data,
        'feature_meta': feature_meta,
    }


def row_matches_split(row: RuntimeCandidateRow, split: str) -> bool:
    if split == 'eval':
        return row.split != 'train'
    if split == 'all':
        return True
    return row.split == split


def quality_for_indices(
    *,
    rows: Sequence[RuntimeCandidateRow],
    scores_by_row: Sequence[torch.Tensor],
    indices: Sequence[int],
    qrels: dict[str, dict[str, float]],
    split: str,
    top_k: int,
) -> dict[str, float]:
    selected_indices = [
        index for index in indices if row_matches_split(rows[index], split)
    ]
    selected_rows = [rows[index] for index in selected_indices]
    selected_scores = [scores_by_row[index] for index in selected_indices]
    rankings = build_rankings(
        rows=selected_rows,
        scores_by_row=selected_scores,
        top_k=top_k,
    )
    query_ids = [row.query_id for row in selected_rows if row.query_id in qrels]
    return summarize_quality(rankings=rankings, query_ids=query_ids, qrels=qrels)


def tensor_scores_to_rows(
    rows: Sequence[RuntimeCandidateRow],
    tensor: torch.Tensor,
) -> list[torch.Tensor]:
    return [
        tensor[index, : rows[index].row.labels.numel()].detach().cpu()
        for index in range(len(rows))
    ]


def evaluate_scores(
    *,
    rows: Sequence[RuntimeCandidateRow],
    indices_by_config: dict[str, list[int]],
    model_scores: Sequence[torch.Tensor],
    fixed_scores_by_row: Sequence[torch.Tensor],
    qrels: dict[str, dict[str, float]],
    top_k: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for config_name, indices in indices_by_config.items():
        output[config_name] = {}
        for split in ['train', 'validation', 'holdout', 'eval', 'all']:
            output[config_name][split] = {
                'm105_multiconfig_ranker': quality_for_indices(
                    rows=rows,
                    scores_by_row=model_scores,
                    indices=indices,
                    qrels=qrels,
                    split=split,
                    top_k=top_k,
                ),
                'fixed_bm25_sae': quality_for_indices(
                    rows=rows,
                    scores_by_row=fixed_scores_by_row,
                    indices=indices,
                    qrels=qrels,
                    split=split,
                    top_k=top_k,
                ),
            }
    return output


def metric_average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: mean([row[key] for row in rows]) for key in keys}


def average_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for split in ['train', 'validation', 'holdout', 'eval', 'all']:
        output[split] = {}
        for run in ['fixed_bm25_sae', 'm105_multiconfig_ranker']:
            rows = [
                config_metrics[split][run]
                for config_metrics in metrics.values()
            ]
            output[split][run] = metric_average(rows)
    return output


def quality_score(row: dict[str, float]) -> float:
    return (
        row['ndcg@10']
        + 0.50 * row['mrr@20']
        + 0.25 * row['recall@100']
        + 0.25 * row['map@100']
    )


def validation_selection_score(
    metrics: dict[str, Any],
    costs: dict[str, dict[str, float]],
    *,
    cost_penalty_weight: float,
) -> float:
    min_candidates = max(
        1.0,
        min(cost['mean_candidate_docs'] for cost in costs.values()),
    )
    scores = []
    for config_name, config_metrics in metrics.items():
        model = config_metrics['validation']['m105_multiconfig_ranker']
        fixed = config_metrics['validation']['fixed_bm25_sae']
        ndcg_gap = max(0.0, fixed['ndcg@10'] - model['ndcg@10'])
        map_gap = max(0.0, fixed['map@100'] - model['map@100'])
        cost = costs[config_name]
        cost_ratio = cost['mean_candidate_docs'] / min_candidates
        penalty = cost_penalty_weight * math.log1p(max(0.0, cost_ratio - 1.0))
        scores.append(
            quality_score(model)
            - 0.75 * ndcg_gap
            - 0.50 * map_gap
            - penalty
        )
    return mean(scores)


def evaluate_model(
    *,
    rows: Sequence[RuntimeCandidateRow],
    indices_by_config: dict[str, list[int]],
    batch,
    model: BatchedCandidateResidualRanker,
    qrels: dict[str, dict[str, float]],
    fixed_sae_weight: float,
    top_k: int,
) -> dict[str, Any]:
    indices = torch.arange(len(rows), dtype=torch.long, device=batch.labels.device)
    model.eval()
    with torch.no_grad():
        model_tensor = model(batch, indices).detach().cpu()
        fixed_tensor = fixed_score_tensor(
            batch,
            indices,
            fixed_sae_weight,
        ).detach().cpu()
    return evaluate_scores(
        rows=rows,
        indices_by_config=indices_by_config,
        model_scores=tensor_scores_to_rows(rows, model_tensor),
        fixed_scores_by_row=tensor_scores_to_rows(rows, fixed_tensor),
        qrels=qrels,
        top_k=top_k,
    )


def pareto_frontier(
    metrics: dict[str, Any],
    costs: dict[str, dict[str, float]],
    *,
    split: str,
) -> list[str]:
    items = []
    for config_name, config_metrics in metrics.items():
        row = config_metrics[split]['m105_multiconfig_ranker']
        cost = costs[config_name]
        items.append((
            config_name,
            row['ndcg@10'],
            row['map@100'],
            cost['mean_candidate_docs'],
            cost['mean_sae_generation_postings_touched'],
        ))
    frontier = []
    for name, ndcg, map_score, candidates, postings in items:
        dominated = False
        for other in items:
            other_name, other_ndcg, other_map, other_candidates, other_postings = other
            if other_name == name:
                continue
            no_worse_quality = other_ndcg >= ndcg and other_map >= map_score
            no_worse_cost = (
                other_candidates <= candidates
                and other_postings <= postings
            )
            strictly_better = (
                other_ndcg > ndcg
                or other_map > map_score
                or other_candidates < candidates
                or other_postings < postings
            )
            if no_worse_quality and no_worse_cost and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(name)
    return sorted(frontier)


def recommended_config(
    metrics: dict[str, Any],
    costs: dict[str, dict[str, float]],
) -> str:
    min_candidates = max(
        1.0,
        min(cost['mean_candidate_docs'] for cost in costs.values()),
    )
    return max(
        metrics.keys(),
        key=lambda name: (
            quality_score(metrics[name]['holdout']['m105_multiconfig_ranker'])
            - 0.02
            * math.log1p(
                costs[name]['mean_candidate_docs'] / min_candidates - 1.0,
            ),
            metrics[name]['eval']['m105_multiconfig_ranker']['ndcg@10'],
            -costs[name]['mean_candidate_docs'],
        ),
    )


def export_multiconfig_payload(
    args: argparse.Namespace,
    model: BatchedCandidateResidualRanker,
    feature_meta: dict[str, Any],
    candidate_feature_meta: dict[str, Any],
    candidate_configs: Sequence[str],
) -> dict[str, Any]:
    return {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'kind': 'm105_multiconfig_postings_stage_b_ranker',
        'model': {
            'hidden_dim': args.hidden_dim,
            'residual_max': args.residual_max,
            'state_dict': {
                key: value.detach().cpu().tolist()
                for key, value in model.state_dict().items()
            },
        },
        'feature_meta': feature_meta,
        'candidate_feature_meta': candidate_feature_meta,
        'candidate_configs': list(candidate_configs),
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M105 Multiconfig Postings Stage-B Report',
        '',
        'M105 trains one Stage-B residual ranker across multiple full-corpus ',
        'postings-generated candidate configurations. This tests whether the ',
        'M104 distribution repair survives outside the single compact config ',
        'and whether a cost/quality frontier exists before SQL productization.',
        '',
        '## Data',
        '',
    ]
    for key, value in payload['data'].items():
        if key == 'config_costs':
            continue
        lines.append(f'- `{key}`: `{value}`')
    lines.extend([
        '',
        '## Config Matrix',
        '',
        '| Config | Run | Split | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Cand | SAE Gen Postings |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for config_name, config_metrics in payload['metrics'].items():
        cost = payload['data']['config_costs'][config_name]
        for split in ['holdout', 'eval', 'all']:
            for run in ['fixed_bm25_sae', 'm105_multiconfig_ranker']:
                row = config_metrics[split][run]
                lines.append(
                    f"| `{config_name}` | `{run}` | `{split}` | "
                    f"{row['recall@100']:.4f} | {row['mrr@20']:.4f} | "
                    f"{row['ndcg@10']:.4f} | {row['map@100']:.4f} | "
                    f"{cost['mean_candidate_docs']:.1f} | "
                    f"{cost['mean_sae_generation_postings_touched']:.1f} |"
                )
    avg = payload['average_metrics']
    lines.extend([
        '',
        '## Average Config Metrics',
        '',
        '| Split | Run | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for split in ['holdout', 'eval', 'all']:
        for run in ['fixed_bm25_sae', 'm105_multiconfig_ranker']:
            row = avg[split][run]
            lines.append(
                f"| `{split}` | `{run}` | {row['recall@100']:.4f} | "
                f"{row['mrr@20']:.4f} | {row['ndcg@10']:.4f} | "
                f"{row['map@100']:.4f} |"
            )
    lines.extend([
        '',
        '## Training',
        '',
        f"- `best_epoch`: `{payload['training']['best_epoch']}`",
        f"- `best_validation_score`: "
        f"`{payload['training']['best_validation_score']:.6f}`",
        f"- `elapsed_seconds`: `{payload['training']['elapsed_seconds']:.2f}`",
        f"- `device`: `{payload['config']['device']}`",
        '',
        '## Decision',
        '',
        f"- Recommended config: `{payload['decision']['recommended_config']}`.",
        f"- Holdout Pareto frontier: "
        f"`{', '.join(payload['decision']['holdout_pareto_frontier'])}`.",
        f"- Eval Pareto frontier: "
        f"`{', '.join(payload['decision']['eval_pareto_frontier'])}`.",
        f"- Decision: `{payload['decision']['status']}`.",
        '',
        payload['decision']['summary'],
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def decision_summary(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload['metrics']
    costs = payload['data']['config_costs']
    recommended = recommended_config(metrics, costs)
    holdout_frontier = pareto_frontier(metrics, costs, split='holdout')
    eval_frontier = pareto_frontier(metrics, costs, split='eval')
    avg = payload['average_metrics']
    holdout_model = avg['holdout']['m105_multiconfig_ranker']
    holdout_fixed = avg['holdout']['fixed_bm25_sae']
    eval_model = avg['eval']['m105_multiconfig_ranker']
    eval_fixed = avg['eval']['fixed_bm25_sae']
    holdout_delta = holdout_model['ndcg@10'] - holdout_fixed['ndcg@10']
    eval_delta = eval_model['ndcg@10'] - eval_fixed['ndcg@10']
    if holdout_delta > 0.0 and eval_delta > 0.0:
        status = 'promote-postings-trained-multiconfig-route'
        summary = (
            'The postings-trained ranker improves average holdout and eval '
            'NDCG over fixed scoring across the tested configs. The route is '
            'ready for a narrower SQL-facing runtime contract experiment.'
        )
    else:
        status = 'keep-research'
        summary = (
            'The multiconfig route does not yet beat fixed scoring on both '
            'holdout and eval averages. Keep the simulator path and inspect '
            'config-specific regressions before any SQL-facing integration.'
        )
    return {
        'recommended_config': recommended,
        'holdout_pareto_frontier': holdout_frontier,
        'eval_pareto_frontier': eval_frontier,
        'holdout_average_ndcg_delta': holdout_delta,
        'eval_average_ndcg_delta': eval_delta,
        'status': status,
        'summary': summary,
    }


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    device = choose_device(args.device)
    m101_export = json.loads(args.m101_export_json.read_text(encoding='utf-8'))
    rows, config_names, indices_by_config, qrels, meta = load_multiconfig_data(
        args,
        m101_export,
    )
    residual_rows, candidate_meta = build_residual_rows_with_train_meta(rows)
    batch = padded_batch(residual_rows).to(device)
    train_indices = split_indices(batch, 'train').to(device)
    model = BatchedCandidateResidualRanker(
        query_feature_dim=batch.query_features.shape[1],
        candidate_feature_dim=batch.candidate_features.shape[2],
        hidden_dim=args.hidden_dim,
        residual_max=args.residual_max,
    ).to(device)
    initialize_from_fixed_scorer(model, fixed_sae_weight=args.fixed_sae_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_score = float('-inf')
    history = []

    def evaluate_current() -> dict[str, Any]:
        return evaluate_model(
            rows=rows,
            indices_by_config=indices_by_config,
            batch=batch,
            model=model,
            qrels=qrels,
            fixed_sae_weight=args.fixed_sae_weight,
            top_k=args.top_k,
        )

    initial_metrics = evaluate_current()
    best_score = validation_selection_score(
        initial_metrics,
        meta['data']['config_costs'],
        cost_penalty_weight=args.cost_penalty_weight,
    )
    best_epoch = 0
    best_state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }
    history.append({
        'epoch': 0,
        'loss': None,
        'validation_score': best_score,
        'average_validation': average_metrics(initial_metrics)['validation'],
    })
    print(f'epoch=0 loss=nan val_score={best_score:.6f}', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = train_loss(
            model,
            batch,
            train_indices,
            qrel_weight=args.qrel_weight,
            teacher_weight=args.teacher_weight,
            pairwise_weight=args.pairwise_weight,
            regularization_weight=args.regularization_weight,
            fixed_sae_weight=args.fixed_sae_weight,
            teacher_temperature=args.teacher_temperature,
            pairwise_negatives=args.pairwise_negatives,
        )
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            metrics = evaluate_current()
            score = validation_selection_score(
                metrics,
                meta['data']['config_costs'],
                cost_penalty_weight=args.cost_penalty_weight,
            )
            average_validation = average_metrics(metrics)['validation']
            history.append({
                'epoch': epoch,
                'loss': float(loss.item()),
                'validation_score': score,
                'average_validation': average_validation,
            })
            print(
                f'epoch={epoch} loss={loss.item():.6f} '
                f'val_score={score:.6f} '
                f"val_ndcg={average_validation['m105_multiconfig_ranker']['ndcg@10']:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = evaluate_current()
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'corpus_root': str(args.corpus_root),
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
            'seed': args.seed,
            'device': str(device),
        },
        'data': meta['data'],
        'feature_meta': meta['feature_meta'],
        'candidate_feature_meta': candidate_meta,
        'training': {
            'best_epoch': best_epoch,
            'best_validation_score': best_score,
            'elapsed_seconds': time.perf_counter() - started,
            'history': history,
        },
        'metrics': metrics,
        'average_metrics': average_metrics(metrics),
        'export': export_multiconfig_payload(
            args,
            model,
            meta['feature_meta'],
            candidate_meta,
            sorted(set(config_names)),
        ),
    }
    payload['decision'] = decision_summary(payload)
    write_json(
        args.output_dir / 'm105_multiconfig_postings_stage_b.json',
        payload,
    )
    write_json(
        args.output_dir / 'm105_multiconfig_postings_stage_b_export.json',
        payload['export'],
    )
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote M105 multiconfig postings Stage-B -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
