#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from research_sae_block_max_sim import doc_impacts, latent_df
from research_sae_candidate_budget_rerank import (
    build_doc_indices_by_dim,
    build_postings_by_dim,
)
from research_sae_common import load_latent_records, write_json
from research_sae_m101_batched_stage_b_ranker import padded_batch
from research_sae_m102_runtime_scorer_candidate_path import (
    score_with_exported_model,
)
from research_sae_m103_postings_runtime_candidate_path import (
    DEFAULT_CORPUS_ROOT,
    RunConfig,
    build_bm25_postings_for_mode,
    build_query_contexts,
    generate_runtime_rows,
    load_qrels,
    load_text_records,
    trace_summary,
)
from research_sae_m104_postings_stage_b_ranker import fixed_score_tensor
from research_sae_m105_multiconfig_postings_stage_b import (
    ConfiguredRows,
    apply_query_splits,
    evaluate_scores,
    parse_candidate_configs,
    split_flat_rows,
)
from research_sae_m99_stage_b_candidate_residual import ResidualRow


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m107-export-transfer-eval-v0',
)
DEFAULT_CONFIGS = '8:16:100,8:32:100,16:16:100,16:32:100'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate an exported postings Stage-B ranker on another '
            'postings-generated corpus surface without retraining.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--latent-run', default='m96_k512')
    parser.add_argument('--export-json', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', default='plain')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-configs', default=DEFAULT_CONFIGS)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def build_rows(
    args: argparse.Namespace,
    export: dict[str, Any],
) -> tuple[
    list,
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
    contexts = build_query_contexts(
        queries=queries,
        query_latents_by_id={latent.record_id: latent for latent in query_latents},
        bm25_postings=bm25_postings,
        bm25_mode=args.bm25_mode,
        df=df,
        max_df=max(1, int(len(documents) * args.sae_query_max_df_ratio)),
    )
    rows_by_config = []
    doc_indices_cache: dict[int, dict[int, tuple[int, ...]]] = {}
    for config in parse_candidate_configs(args.candidate_configs):
        if config.postings_per_dim not in doc_indices_cache:
            doc_indices_cache[config.postings_per_dim] = build_doc_indices_by_dim(
                postings_by_dim=postings_by_dim,
                postings_per_dim=config.postings_per_dim,
            )
        print(f'evaluate {config.name}', flush=True)
        rows = generate_runtime_rows(
            config=config,
            documents=documents,
            contexts=contexts,
            qrels=qrels,
            impacts=impacts,
            df=df,
            doc_indices_by_dim=doc_indices_cache[config.postings_per_dim],
            feature_meta=export['feature_meta'],
            top_k=args.top_k,
        )
        rows_by_config.append(ConfiguredRows(config=config, rows=rows))
    split_rows = apply_query_splits(rows_by_config)
    flat_rows, _config_names, indices_by_config = split_flat_rows(split_rows)
    data = {
        'documents': len(documents),
        'queries': len(queries),
        'runtime_rows': len(flat_rows),
        'candidate_configs': [row.config.name for row in split_rows],
        'bm25_terms': bm25_stats['dimensions'],
        'bm25_postings': bm25_stats['postings'],
        'sae_dims': len(postings_by_dim),
        'sae_postings': sum(len(rows) for rows in postings_by_dim.values()),
        'config_costs': {
            configured.config.name: trace_summary(
                [row.trace for row in configured.rows],
            )
            for configured in split_rows
        },
    }
    return flat_rows, indices_by_config, qrels, data


def fixed_scores_for_rows(rows: list) -> list[torch.Tensor]:
    residual_rows = [
        ResidualRow(
            base=row.row,
            candidate_features=torch.empty((row.row.labels.numel(), 0)),
        )
        for row in rows
    ]
    batch = padded_batch(residual_rows)
    indices = torch.arange(len(rows), dtype=torch.long)
    tensor = fixed_score_tensor(batch, indices, 2.0).detach().cpu()
    return [
        tensor[index, : rows[index].row.labels.numel()]
        for index in range(len(rows))
    ]


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M107 Export Transfer Evaluation',
        '',
        'This report evaluates an exported postings Stage-B ranker on a target ',
        'postings-generated corpus surface without retraining. It is the ',
        'cross-surface check that decides whether larger-supervision Stage-B ',
        'training generalizes beyond its own materialized corpus.',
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
        '## Config Metrics',
        '',
        '| Config | Run | Split | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Cand | SAE Gen Postings |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for config_name, config_metrics in payload['metrics'].items():
        cost = payload['data']['config_costs'][config_name]
        for split in ['holdout', 'eval', 'all']:
            for run in ['fixed_bm25_sae', 'm107_transfer_ranker']:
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
        '## Average Metrics',
        '',
        '| Split | Run | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for split in ['holdout', 'eval', 'all']:
        for run in ['fixed_bm25_sae', 'm107_transfer_ranker']:
            row = avg[split][run]
            lines.append(
                f"| `{split}` | `{run}` | {row['recall@100']:.4f} | "
                f"{row['mrr@20']:.4f} | {row['ndcg@10']:.4f} | "
                f"{row['map@100']:.4f} |"
            )
    lines.extend([
        '',
        '## Decision',
        '',
        f"- Eval NDCG delta vs fixed: "
        f"`{payload['decision']['eval_ndcg_delta']:+.4f}`.",
        f"- Eval MAP delta vs fixed: "
        f"`{payload['decision']['eval_map_delta']:+.4f}`.",
        f"- Status: `{payload['decision']['status']}`.",
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def mean_metric(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys() if rows else []
    return {
        key: sum(row[key] for row in rows) / max(1, len(rows))
        for key in keys
    }


def average_transfer_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for split in ['train', 'validation', 'holdout', 'eval', 'all']:
        output[split] = {}
        for run in ['fixed_bm25_sae', 'm107_transfer_ranker']:
            rows = [
                config_metrics[split][run]
                for config_metrics in metrics.values()
            ]
            output[split][run] = mean_metric(rows)
    return output


def decision(metrics: dict[str, Any]) -> dict[str, Any]:
    avg = metrics['average_metrics']
    fixed = avg['eval']['fixed_bm25_sae']
    model = avg['eval']['m107_transfer_ranker']
    ndcg_delta = model['ndcg@10'] - fixed['ndcg@10']
    map_delta = model['map@100'] - fixed['map@100']
    status = 'transfer-pass' if ndcg_delta > 0.0 and map_delta > 0.0 else 'transfer-fail'
    return {
        'eval_ndcg_delta': ndcg_delta,
        'eval_map_delta': map_delta,
        'status': status,
    }


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    export = json.loads(args.export_json.read_text(encoding='utf-8'))
    rows, indices_by_config, qrels, data = build_rows(args, export)
    model_scores = score_with_exported_model(
        [row.row for row in rows],
        export,
        device=device,
    )
    fixed_scores = fixed_scores_for_rows(rows)
    metrics = evaluate_scores(
        rows=rows,
        indices_by_config=indices_by_config,
        model_scores=model_scores,
        fixed_scores_by_row=fixed_scores,
        qrels=qrels,
        top_k=args.top_k,
    )
    # Re-label imported M105 helper output so the JSON/markdown identify this
    # as a transfer run rather than another in-domain training run.
    relabeled: dict[str, Any] = {}
    for config_name, config_metrics in metrics.items():
        relabeled[config_name] = {}
        for split, split_metrics in config_metrics.items():
            relabeled[config_name][split] = {
                'fixed_bm25_sae': split_metrics['fixed_bm25_sae'],
                'm107_transfer_ranker': split_metrics['m105_multiconfig_ranker'],
            }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'corpus_root': str(args.corpus_root),
            'latent_run': args.latent_run,
            'export_json': str(args.export_json),
            'candidate_configs': args.candidate_configs,
            'top_k': args.top_k,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'device': args.device,
        },
        'data': data,
        'metrics': relabeled,
        'average_metrics': average_transfer_metrics(relabeled),
        'elapsed_seconds': time.perf_counter() - started,
    }
    payload['decision'] = decision(payload)
    write_json(args.output_dir / 'm107_export_transfer_eval.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote M107 export transfer eval -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
