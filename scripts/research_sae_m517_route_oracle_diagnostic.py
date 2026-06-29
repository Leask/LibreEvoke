#!/usr/bin/env python3
"""M517 route-prefix oracle diagnostic.

M516 showed that a teacher-supervised threshold policy saves a little fanout
but loses fixed-p128 quality.  M517 asks a sharper question: does the existing
p64/p96/p128 route surface contain an adaptive frontier at all?

It runs the same FiQA-style route canary, then adds oracle prefix selectors:

* teacher-match oracle: smallest prefix matching fixed-p128 teacher top100
  candidate coverage.
* qrels-match oracle: smallest prefix matching fixed-p128 per-query NDCG@10
  and Recall@100.
* qrels-best oracle: best per-query NDCG@10, then Recall@100, then fanout.

The qrels oracles are diagnostic only and must not be treated as deployable.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m516_teacher_adaptive_route_lora as m516
from research_sae_m393_mteb_tail_bm25_eval import (
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    topk_sparse,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m517-route-oracle-diagnostic')
DEFAULT_JSON_NAME = 'm517_route_oracle_diagnostic.json'
DEFAULT_REPORT_NAME = 'm517_route_oracle_diagnostic.md'


def parse_args() -> argparse.Namespace:
    args = m516.parse_args()
    if args.output_root == m516.DEFAULT_OUTPUT_ROOT:
        args.output_root = DEFAULT_OUTPUT_ROOT
    if args.json_name == m516.DEFAULT_JSON_NAME:
        args.json_name = DEFAULT_JSON_NAME
    if args.report_name == m516.DEFAULT_REPORT_NAME:
        args.report_name = DEFAULT_REPORT_NAME
    return args


def log(message: str) -> None:
    print(f'[m517] {message}', flush=True)


def route_query_row(
    *,
    args: argparse.Namespace,
    candidates: np.ndarray,
    doc_active: np.ndarray,
    doc_ids: Sequence[str],
    doc_sketch: np.ndarray,
    materialized_top: np.ndarray,
    qrels: dict[str, float],
    query_coord: np.ndarray,
    query_index: int,
    query_sketch: np.ndarray,
    teacher_top: np.ndarray,
) -> dict[str, Any]:
    doc_count = float(max(len(doc_ids), 1))
    fanout = len(candidates) / doc_count
    if len(candidates) == 0:
        metrics = m516.m506d.score_ranking(
            ranking=[],
            qrels=qrels,
            k_values=m516.m506d.K_VALUES,
        )
        return {
            'candidate_recall_at_100': 0.0,
            'fanout': fanout,
            'metrics': metrics,
            'overlap_vs_materialized_at_100': 0.0,
            'overlap_vs_teacher_at_100': 0.0,
        }
    scores = m516.m506d.route_scores(
        doc_active=doc_active,
        doc_sketch=doc_sketch,
        query_coord=query_coord,
        query_sketch=query_sketch,
        query_index=query_index,
        doc_indices=candidates,
    )
    ranking_rows = m516.m506d.ranking_to_score_rows(
        doc_ids=doc_ids,
        indices=candidates,
        scores=scores,
        top_k=args.top_k,
    )
    metrics = m516.m506d.score_ranking(
        ranking=ranking_rows,
        qrels=qrels,
        k_values=m516.m506d.K_VALUES,
    )
    order = np.argsort(-scores, kind='mergesort')[:args.top_k]
    ranked_indices = candidates[order]
    candidate_set = set(int(index) for index in candidates.tolist())
    return {
        'candidate_recall_at_100': (
            len(candidate_set & set(int(i) for i in teacher_top[:100].tolist()))
            / 100.0
        ),
        'fanout': fanout,
        'metrics': metrics,
        'overlap_vs_materialized_at_100': m516.m506d.overlap_at(
            ranked_indices,
            materialized_top,
            100,
        ),
        'overlap_vs_teacher_at_100': m516.m506d.overlap_at(
            ranked_indices,
            teacher_top,
            100,
        ),
    }


def aggregate_rows(
    rows: Sequence[dict[str, Any]],
    *,
    doc_count: int,
    prefix_histogram: dict[str, int] | None = None,
) -> dict[str, Any]:
    fanouts = [float(row['fanout']) for row in rows]
    metrics = [row['metrics'] for row in rows]
    return {
        'candidate_recall_at_100': m516.m506d.average([
            float(row['candidate_recall_at_100']) for row in rows
        ]),
        'fanout': {
            'mean_touched_docs': (
                round(float(np.mean(fanouts)) * doc_count, 2)
                if fanouts else 0.0
            ),
            'mean_touched_ratio': m516.m506d.average(fanouts),
        },
        'metrics': m516.m506d.average_metric_rows(metrics),
        'overlap_vs_materialized_at_100': m516.m506d.average([
            float(row['overlap_vs_materialized_at_100']) for row in rows
        ]),
        'overlap_vs_teacher_at_100': m516.m506d.average([
            float(row['overlap_vs_teacher_at_100']) for row in rows
        ]),
        'prefix_histogram': prefix_histogram or {},
        'queries': len(rows),
    }


def select_oracle_rows(
    *,
    mode: str,
    per_prefix: dict[int, list[dict[str, Any]]],
    prefixes: Sequence[int],
) -> tuple[list[dict[str, Any]], list[int]]:
    high_prefix = max(prefixes)
    selected_rows = []
    selected_prefixes = []
    for row_index, high_row in enumerate(per_prefix[high_prefix]):
        chosen_prefix = high_prefix
        chosen_row = high_row
        if mode == 'teacher_match_p128':
            target = float(high_row['candidate_recall_at_100'])
            for prefix in sorted(prefixes):
                row = per_prefix[prefix][row_index]
                if float(row['candidate_recall_at_100']) + 1.0e-12 >= target:
                    chosen_prefix = prefix
                    chosen_row = row
                    break
        elif mode == 'qrels_match_p128':
            high_metrics = high_row['metrics']
            target_ndcg = float(high_metrics.get('ndcg_at_10', 0.0))
            target_recall = float(high_metrics.get('recall_at_100', 0.0))
            for prefix in sorted(prefixes):
                row = per_prefix[prefix][row_index]
                metrics = row['metrics']
                if (
                    float(metrics.get('ndcg_at_10', 0.0)) + 1.0e-12 >= target_ndcg
                    and float(metrics.get('recall_at_100', 0.0)) + 1.0e-12
                    >= target_recall
                ):
                    chosen_prefix = prefix
                    chosen_row = row
                    break
        elif mode == 'qrels_best_ndcg':
            scored = []
            for prefix in sorted(prefixes):
                row = per_prefix[prefix][row_index]
                metrics = row['metrics']
                scored.append((
                    float(metrics.get('ndcg_at_10', 0.0)),
                    float(metrics.get('recall_at_100', 0.0)),
                    -float(row['fanout']),
                    -prefix,
                    prefix,
                    row,
                ))
            scored.sort(reverse=True)
            chosen_prefix = int(scored[0][4])
            chosen_row = scored[0][5]
        else:
            raise ValueError(f'unknown oracle mode: {mode}')
        selected_rows.append(chosen_row)
        selected_prefixes.append(int(chosen_prefix))
    return selected_rows, selected_prefixes


def evaluate_prefix_oracles(
    *,
    args: argparse.Namespace,
    doc_active: np.ndarray,
    doc_ids: Sequence[str],
    doc_sketch: np.ndarray,
    eval_queries: np.ndarray,
    heads_by_prefix: dict[int, Any],
    materialized_rankings: dict[int, np.ndarray],
    prefixes: Sequence[int],
    qrels: dict[str, dict[str, float]],
    query_coord: np.ndarray,
    query_ids: Sequence[str],
    query_sketch: np.ndarray,
    query_sparse: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
) -> dict[str, dict[str, Any]]:
    per_prefix: dict[int, list[dict[str, Any]]] = {
        int(prefix): [] for prefix in prefixes
    }
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = str(query_ids[query_index])
        if query_id not in qrels:
            continue
        for prefix in prefixes:
            candidates = heads_by_prefix[int(prefix)].candidates(
                query_sparse[query_index],
            )
            per_prefix[int(prefix)].append(route_query_row(
                args=args,
                candidates=candidates,
                doc_active=doc_active,
                doc_ids=doc_ids,
                doc_sketch=doc_sketch,
                materialized_top=materialized_rankings[query_index][:100],
                qrels=qrels[query_id],
                query_coord=query_coord,
                query_index=query_index,
                query_sketch=query_sketch,
                teacher_top=teacher_rankings[query_index][:100],
            ))

    outputs: dict[str, dict[str, Any]] = {}
    for prefix in sorted(prefixes):
        outputs[f'm517_lora_fixed_p{prefix}'] = aggregate_rows(
            per_prefix[int(prefix)],
            doc_count=len(doc_ids),
        )
    for mode in [
        'teacher_match_p128',
        'qrels_match_p128',
        'qrels_best_ndcg',
    ]:
        rows, selected = select_oracle_rows(
            mode=mode,
            per_prefix=per_prefix,
            prefixes=prefixes,
        )
        outputs[f'm517_oracle_{mode}'] = aggregate_rows(
            rows,
            doc_count=len(doc_ids),
            prefix_histogram=m516.prefix_histogram(selected),
        )
        outputs[f'm517_oracle_{mode}']['selected_prefix_mean'] = (
            m516.m506d.average([float(item) for item in selected])
        )
    return outputs


def evaluate_oracle_task(
    task_name: str,
    task_root: Path,
    *,
    args: argparse.Namespace,
    model: m516.m509.PplxDirectPostingEncoder,
    target: m516.m509.DirectTaskTargets,
    task_index: int,
    tokenizer: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = m516.m511.m506.safe_normalize(documents.matrix)
    materialized_queries = m516.m511.m506.safe_normalize(queries.matrix)
    teacher_docs = m516.m511.m506.teacher_surface(
        args.teacher_surface,
        materialized_docs,
    )
    teacher_queries = m516.m511.m506.teacher_surface(
        args.teacher_surface,
        materialized_queries,
    )
    train_queries, eval_queries = m516.m511.m506.split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task_name),
    )
    if args.max_eval_queries > 0 and len(eval_queries) > args.max_eval_queries:
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name) + 91)
        eval_queries = np.asarray(
            sorted(rng.choice(eval_queries, size=args.max_eval_queries, replace=False)),
            dtype=np.int64,
        )
    policy_queries = m516.sample_policy_queries(
        train_queries,
        args=args,
        seed=args.seed + sum(ord(ch) for ch in task_name) + 516,
    )
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    doc_indices = m516.select_policy_route_docs(
        doc_ids=documents.ids,
        eval_queries=eval_queries,
        policy_queries=policy_queries,
        qrels=qrels,
        query_ids=queries.ids,
        teacher_docs=teacher_docs,
        teacher_queries=teacher_queries,
        args=args,
        seed=args.seed + task_index + 516,
    )
    log(
        f'{task_name}: route docs={len(doc_indices)}/{len(documents.ids)} '
        f'policy_queries={len(policy_queries)} eval_queries={len(eval_queries)}',
    )
    route_args = m516.m511.args_with_prefix(args, args.base_prefix)
    structural = m516.m511.m506.build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=route_args,
    )
    pred_doc_dense, pred_doc_support, pred_query_dense, pred_query_support = (
        m516.m511.project_route_support(
            model=model,
            tokenizer=tokenizer,
            doc_indices=doc_indices,
            documents=documents,
            queries=queries,
            args=args,
        )
    )
    subset_doc_ids = [documents.ids[int(index)] for index in doc_indices.tolist()]
    subset_materialized_docs = materialized_docs[doc_indices]
    subset_teacher_docs = teacher_docs[doc_indices]
    materialized_rankings = m516.m511.m506.dense_rankings(
        doc_matrix=subset_materialized_docs,
        query_matrix=materialized_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    teacher_rankings = m516.m511.m506.dense_rankings(
        doc_matrix=subset_teacher_docs,
        query_matrix=teacher_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    train_teacher_rankings = m516.m511.m506.dense_rankings(
        doc_matrix=subset_teacher_docs,
        query_matrix=teacher_queries,
        query_indices=policy_queries,
        top_k=args.top_k,
    )
    doc_sparse = topk_sparse(
        pred_doc_support,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        pred_query_support,
        active_dims=args.active_dims,
        normalize=True,
    )
    prefixes = [
        int(args.policy_base_prefix),
        int(args.policy_mid_prefix),
        int(args.policy_high_prefix),
    ]
    heads_by_prefix = {
        prefix: build_coordinate_heads(doc_sparse, prefix=prefix)
        for prefix in sorted(set(prefixes))
    }
    policies = m516.train_policy_specs(
        args=args,
        doc_count=len(subset_doc_ids),
        heads_by_prefix=heads_by_prefix,
        policy_queries=policy_queries,
        query_sparse=query_sparse,
        teacher_rankings=train_teacher_rankings,
    )
    sources: dict[str, Any] = {
        'route_subset_materialized_dense': m516.m511.m506.evaluate_dense_source(
            doc_ids=subset_doc_ids,
            query_ids=queries.ids,
            doc_matrix=subset_materialized_docs,
            query_matrix=materialized_queries,
            eval_queries=eval_queries,
            qrels=qrels,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            top_k=args.top_k,
        ),
        f'route_subset_teacher_{args.teacher_surface}_dense': (
            m516.m511.m506.evaluate_dense_source(
                doc_ids=subset_doc_ids,
                query_ids=queries.ids,
                doc_matrix=subset_teacher_docs,
                query_matrix=teacher_queries,
                eval_queries=eval_queries,
                qrels=qrels,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                top_k=args.top_k,
            )
        ),
    }
    sources.update(evaluate_prefix_oracles(
        args=args,
        doc_active=structural.doc_active[doc_indices],
        doc_ids=subset_doc_ids,
        doc_sketch=structural.doc_sketch[doc_indices],
        eval_queries=eval_queries,
        heads_by_prefix=heads_by_prefix,
        materialized_rankings=materialized_rankings,
        prefixes=prefixes,
        qrels=qrels,
        query_coord=structural.query_coord,
        query_ids=queries.ids,
        query_sketch=structural.query_sketch,
        query_sparse=query_sparse,
        teacher_rankings=teacher_rankings,
    ))
    sources.update(m516.evaluate_policy_route(
        args=args,
        doc_active=structural.doc_active[doc_indices],
        doc_coord=structural.doc_coord[doc_indices],
        doc_ids=subset_doc_ids,
        doc_sketch=structural.doc_sketch[doc_indices],
        eval_queries=eval_queries,
        heads_by_prefix=heads_by_prefix,
        materialized_rankings=materialized_rankings,
        policies=policies,
        qrels=qrels,
        query_coord=structural.query_coord,
        query_ids=queries.ids,
        query_sketch=structural.query_sketch,
        query_sparse=query_sparse,
        teacher_rankings=teacher_rankings,
    ))
    diagnostics = {
        'doc_dense_cosine': m516.m509.row_cosine(
            pred_doc_dense,
            target.doc_dense[doc_indices],
        ),
        'doc_support_active_jaccard': m516.m509.active_jaccard(
            pred_doc_support,
            target.doc_support[doc_indices],
            args.active_dims,
        ),
        'doc_support_cosine': m516.m509.row_cosine(
            pred_doc_support,
            target.doc_support[doc_indices],
        ),
        'query_dense_cosine': m516.m509.row_cosine(
            pred_query_dense,
            target.query_dense,
        ),
        'query_support_active_jaccard': m516.m509.active_jaccard(
            pred_query_support,
            target.query_support,
            args.active_dims,
        ),
        'query_support_cosine': m516.m509.row_cosine(
            pred_query_support,
            target.query_support,
        ),
    }
    return {
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'eval_queries': len(eval_queries),
        'policy_queries': len(policy_queries),
        'route_docs': int(len(doc_indices)),
        'route_docs_total': len(documents.ids),
        'sources': sources,
        'split': 'heldout_query_canary',
        'task': task_name,
        'target_training': target.training,
    }


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = m516.m511.summarize_payload(units)
    source_details: dict[str, dict[str, Any]] = {}
    for unit in units:
        for source, row in unit['sources'].items():
            detail: dict[str, Any] = {}
            if 'prefix_histogram' in row:
                detail['prefix_histogram'] = row.get('prefix_histogram', {})
            if 'selected_prefix_mean' in row:
                detail['selected_prefix_mean'] = row.get('selected_prefix_mean', 0.0)
            if 'policy' in row:
                detail['policy'] = row.get('policy', {})
            if detail:
                source_details[source] = detail
    base['source_details'] = source_details
    return base


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M517 Route Oracle Diagnostic',
        '',
        'M517 tests whether the p64/p96/p128 route surface contains a real',
        'adaptive-prefix frontier after M516 failed the learned-policy gate.',
        '',
        'The qrels oracles are diagnostic only; they are not deployable.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Prefixes: `{payload['config']['policy_prefixes']}`",
        f"- Policy train queries/task: `{payload['config']['policy_train_queries']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch | Prefix Hist |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    details = payload['summary']['source_details']
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (
            0 if item[0].startswith('m517') else 1,
            -float(item[1].get('ndcg_at_10', 0.0)),
        ),
    ):
        if not (source.startswith('m517') or source.startswith('m516_lora_policy')):
            continue
        detail = details.get(source, {})
        lines.append(
            f"| `{source}` | "
            f"{float(row['ndcg_at_10']):.5f} | "
            f"{float(row['recall_at_100']):.5f} | "
            f"{float(row['mrr_at_20']):.5f} | "
            f"{float(row['map_at_100']):.5f} | "
            f"{float(row['candidate_recall_at_100']):.5f} | "
            f"{float(row['touched_ratio']):.5f} | "
            f"`{detail.get('prefix_histogram', {})}` |",
        )
    lines.extend([
        '',
        '## Interpretation Rules',
        '',
        '- `m517_oracle_teacher_match_p128` is qrels-free.  If it cannot',
        '  reduce touch without hurting fixed-p128 quality, teacher-supervised',
        '  adaptive fanout is not promising for this route surface.',
        '- `m517_oracle_qrels_match_p128` is a cheating upper bound for',
        '  quality-preserving touch compression.',
        '- `m517_oracle_qrels_best_ndcg` is a cheating upper bound for whether',
        '  per-query prefix choice could improve ranking at all.',
        '',
        '## Route Training',
        '',
        f"`{payload['route_training']}`",
        '',
        '## Base Training',
        '',
        f"`{payload['base_training']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m516.m509.m508.resolve_task_roots(
        args.tasks,
        shared_root=args.shared_root,
    )
    targets = [
        m516.m509.build_direct_targets(task, root, index, args=args)
        for index, (task, root) in enumerate(task_roots)
    ]
    rows = m516.m509.build_training_rows(targets, args=args)
    if not rows:
        raise ValueError('no training rows collected')
    dense_dims = int(targets[0].doc_dense.shape[1])
    log(f'train base LoRA rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, base_training = m516.m510.train_model(
        rows,
        args=args,
        dense_dims=dense_dims,
    )
    base_state = m516.m513.trainable_state(model)
    baseline_args = m516.m514.args_for_preset(args, m516.m514.PRESETS['baseline'])
    m516.m513.restore_trainable_state(model, base_state)
    groups = m516.m512.collect_route_groups(targets, args=baseline_args)
    route_training = m516.m514.train_load_balanced_route_phase(
        args=baseline_args,
        groups=groups,
        model=model,
        targets=targets,
        tokenizer=tokenizer,
    )
    units = [
        evaluate_oracle_task(
            task,
            root,
            args=baseline_args,
            model=model,
            target=targets[index],
            task_index=index,
            tokenizer=tokenizer,
        )
        for index, (task, root) in enumerate(task_roots)
    ]
    payload = {
        'base_training': base_training,
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'model_name': args.model_name,
            'policy_prefixes': [
                args.policy_base_prefix,
                args.policy_mid_prefix,
                args.policy_high_prefix,
            ],
            'policy_teacher_docs_per_query': args.policy_teacher_docs_per_query,
            'policy_train_queries': args.policy_train_queries,
            'route_doc_limit': args.route_doc_limit,
            'route_prefixes': m516.m511.m506.parse_csv(args.route_prefixes),
            'route_teacher_docs_per_query': args.route_teacher_docs_per_query,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'route_training': route_training,
        'summary': summarize(units),
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
