#!/usr/bin/env python3
"""M518 qrels-oracle prefix imitation diagnostic.

M517 showed a large qrels-oracle adaptive fanout frontier, but the qrels-free
teacher-match oracle could not expose it.  M518 tests whether the qrels oracle
has a learnable query-shape signal at all.

The policy is trained on train-query qrels labels/objectives, but at inference
it only sees qrels-free route/query features.  This is a diagnostic, not a
deployable final method.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m516_teacher_adaptive_route_lora as m516
import research_sae_m517_route_oracle_diagnostic as m517
from research_sae_m393_mteb_tail_bm25_eval import (
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    topk_sparse,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m518-qrels-oracle-imitation')
DEFAULT_JSON_NAME = 'm518_qrels_oracle_imitation.json'
DEFAULT_REPORT_NAME = 'm518_qrels_oracle_imitation.md'


@dataclasses.dataclass(frozen=True)
class QrelsPolicySpec:
    feature_weights: tuple[float, float, float]
    high_threshold: float
    mid_threshold: float
    name: str
    touch_lambda: float
    train_map_at_100: float
    train_ndcg_at_10: float
    train_objective: float
    train_prefix_histogram: dict[str, int]
    train_recall_at_100: float
    train_touched_ratio: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--qrels-policy-top-k', type=int, default=3)
    parser.add_argument('--qrels-policy-touch-lambdas', default='0.02,0.05,0.10,0.20')
    local_args, remaining = parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *remaining]
        args = m516.parse_args()
    finally:
        sys.argv = old_argv

    if args.output_root == m516.DEFAULT_OUTPUT_ROOT:
        args.output_root = DEFAULT_OUTPUT_ROOT
    if args.json_name == m516.DEFAULT_JSON_NAME:
        args.json_name = DEFAULT_JSON_NAME
    if args.report_name == m516.DEFAULT_REPORT_NAME:
        args.report_name = DEFAULT_REPORT_NAME
    args.qrels_policy_top_k = int(local_args.qrels_policy_top_k)
    args.qrels_policy_touch_lambdas = [
        float(item)
        for item in local_args.qrels_policy_touch_lambdas.split(',')
        if item.strip()
    ]
    return args


def log(message: str) -> None:
    print(f'[m518] {message}', flush=True)


def select_policy_prefix(
    features: tuple[float, float, float],
    *,
    policy: QrelsPolicySpec,
    prefixes: tuple[int, int, int],
) -> int:
    score = m516.policy_score(features, policy.feature_weights)
    if score < policy.high_threshold:
        return prefixes[2]
    if score < policy.mid_threshold:
        return prefixes[1]
    return prefixes[0]


def aggregate_policy_choice(
    *,
    features: np.ndarray,
    per_prefix: dict[int, list[dict[str, Any]]],
    policy: QrelsPolicySpec,
    prefixes: tuple[int, int, int],
) -> tuple[list[dict[str, Any]], list[int]]:
    selected_rows = []
    selected_prefixes = []
    for row_index, feature_row in enumerate(features):
        prefix = select_policy_prefix(
            tuple(float(item) for item in feature_row.tolist()),
            policy=policy,
            prefixes=prefixes,
        )
        selected_prefixes.append(prefix)
        selected_rows.append(per_prefix[prefix][row_index])
    return selected_rows, selected_prefixes


def route_rows_for_queries(
    *,
    args: argparse.Namespace,
    doc_active: np.ndarray,
    doc_ids: Sequence[str],
    doc_sketch: np.ndarray,
    heads_by_prefix: dict[int, Any],
    materialized_rankings: dict[int, np.ndarray],
    prefixes: Sequence[int],
    qrels: dict[str, dict[str, float]],
    query_coord: np.ndarray,
    query_ids: Sequence[str],
    query_indices: np.ndarray,
    query_sketch: np.ndarray,
    query_sparse: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
) -> tuple[np.ndarray, dict[int, list[dict[str, Any]]]]:
    feature_rows = []
    per_prefix: dict[int, list[dict[str, Any]]] = {
        int(prefix): [] for prefix in prefixes
    }
    for query_index in query_indices.tolist():
        query_index = int(query_index)
        query_id = str(query_ids[query_index])
        if query_id not in qrels:
            continue
        base_candidates = heads_by_prefix[int(prefixes[0])].candidates(
            query_sparse[query_index],
        )
        feature_rows.append(m516.query_features(
            base_candidates=base_candidates,
            doc_count=len(doc_ids),
            query_sparse=query_sparse[query_index],
        ))
        for prefix in prefixes:
            candidates = heads_by_prefix[int(prefix)].candidates(
                query_sparse[query_index],
            )
            per_prefix[int(prefix)].append(m517.route_query_row(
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
    return np.asarray(feature_rows, dtype=np.float32), per_prefix


def train_qrels_policies(
    *,
    args: argparse.Namespace,
    doc_count: int,
    features: np.ndarray,
    per_prefix: dict[int, list[dict[str, Any]]],
    prefixes: tuple[int, int, int],
) -> list[QrelsPolicySpec]:
    if len(features) == 0:
        return []
    weight_grid = [
        (1.0, 0.0, 0.0),
        (0.8, 0.2, 0.0),
        (0.7, 0.2, 0.1),
        (0.6, 0.3, 0.1),
        (0.6, 0.2, 0.2),
        (0.5, 0.3, 0.2),
    ]
    candidates: list[QrelsPolicySpec] = []
    for weights in weight_grid:
        scores = np.asarray([
            m516.policy_score(tuple(row.tolist()), weights)
            for row in features
        ], dtype=np.float32)
        quantiles = sorted(set(
            float(np.quantile(scores, value))
            for value in np.linspace(0.10, 0.90, 9)
        ))
        for high_threshold in quantiles:
            for mid_threshold in quantiles:
                if high_threshold > mid_threshold:
                    continue
                selected_prefixes = []
                selected_rows = []
                for row_index, score in enumerate(scores.tolist()):
                    if score < high_threshold:
                        prefix = prefixes[2]
                    elif score < mid_threshold:
                        prefix = prefixes[1]
                    else:
                        prefix = prefixes[0]
                    selected_prefixes.append(prefix)
                    selected_rows.append(per_prefix[prefix][row_index])
                aggregate = m517.aggregate_rows(
                    selected_rows,
                    doc_count=doc_count,
                    prefix_histogram=m516.prefix_histogram(selected_prefixes),
                )
                metrics = aggregate['metrics']
                touch = float(aggregate['fanout']['mean_touched_ratio'])
                for touch_lambda in args.qrels_policy_touch_lambdas:
                    objective = (
                        float(metrics.get('ndcg_at_10', 0.0))
                        + 0.25 * float(metrics.get('recall_at_100', 0.0))
                        + 0.10 * float(metrics.get('map_at_100', 0.0))
                        - float(touch_lambda) * touch
                    )
                    candidates.append(QrelsPolicySpec(
                        feature_weights=weights,
                        high_threshold=round(float(high_threshold), 6),
                        mid_threshold=round(float(mid_threshold), 6),
                        name=f'qrels_policy_{len(candidates)}',
                        touch_lambda=float(touch_lambda),
                        train_map_at_100=round(
                            float(metrics.get('map_at_100', 0.0)),
                            5,
                        ),
                        train_ndcg_at_10=round(
                            float(metrics.get('ndcg_at_10', 0.0)),
                            5,
                        ),
                        train_objective=round(objective, 8),
                        train_prefix_histogram=m516.prefix_histogram(
                            selected_prefixes,
                        ),
                        train_recall_at_100=round(
                            float(metrics.get('recall_at_100', 0.0)),
                            5,
                        ),
                        train_touched_ratio=round(touch, 5),
                    ))
    candidates.sort(key=lambda item: (
        -item.train_objective,
        item.train_touched_ratio,
        -item.train_ndcg_at_10,
    ))
    selected: list[QrelsPolicySpec] = []
    seen: set[tuple[Any, ...]] = set()
    for policy in candidates:
        key = (
            policy.feature_weights,
            policy.high_threshold,
            policy.mid_threshold,
            tuple(sorted(policy.train_prefix_histogram.items())),
        )
        if key in seen:
            continue
        seen.add(key)
        selected.append(policy)
        if len(selected) >= int(args.qrels_policy_top_k):
            break
    return [
        dataclasses.replace(policy, name=f'qrels_policy_rank{rank}')
        for rank, policy in enumerate(selected)
    ]


def evaluate_qrels_policies(
    *,
    args: argparse.Namespace,
    doc_count: int,
    features: np.ndarray,
    per_prefix: dict[int, list[dict[str, Any]]],
    policies: Sequence[QrelsPolicySpec],
    prefixes: tuple[int, int, int],
) -> dict[str, dict[str, Any]]:
    outputs: dict[str, dict[str, Any]] = {}
    for policy in policies:
        rows, selected = aggregate_policy_choice(
            features=features,
            per_prefix=per_prefix,
            policy=policy,
            prefixes=prefixes,
        )
        source = f'm518_{policy.name}'
        outputs[source] = m517.aggregate_rows(
            rows,
            doc_count=doc_count,
            prefix_histogram=m516.prefix_histogram(selected),
        )
        outputs[source]['selected_prefix_mean'] = m516.m506d.average([
            float(item) for item in selected
        ])
        outputs[source]['policy'] = dataclasses.asdict(policy)
    return outputs


def evaluate_imitation_task(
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
    train_materialized_rankings = m516.m511.m506.dense_rankings(
        doc_matrix=subset_materialized_docs,
        query_matrix=materialized_queries,
        query_indices=policy_queries,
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
    prefixes = (
        int(args.policy_base_prefix),
        int(args.policy_mid_prefix),
        int(args.policy_high_prefix),
    )
    heads_by_prefix = {
        prefix: build_coordinate_heads(doc_sparse, prefix=prefix)
        for prefix in sorted(set(prefixes))
    }
    train_features, train_per_prefix = route_rows_for_queries(
        args=args,
        doc_active=structural.doc_active[doc_indices],
        doc_ids=subset_doc_ids,
        doc_sketch=structural.doc_sketch[doc_indices],
        heads_by_prefix=heads_by_prefix,
        materialized_rankings=train_materialized_rankings,
        prefixes=prefixes,
        qrels=qrels,
        query_coord=structural.query_coord,
        query_ids=queries.ids,
        query_indices=policy_queries,
        query_sketch=structural.query_sketch,
        query_sparse=query_sparse,
        teacher_rankings=train_teacher_rankings,
    )
    policies = train_qrels_policies(
        args=args,
        doc_count=len(subset_doc_ids),
        features=train_features,
        per_prefix=train_per_prefix,
        prefixes=prefixes,
    )
    eval_features, eval_per_prefix = route_rows_for_queries(
        args=args,
        doc_active=structural.doc_active[doc_indices],
        doc_ids=subset_doc_ids,
        doc_sketch=structural.doc_sketch[doc_indices],
        heads_by_prefix=heads_by_prefix,
        materialized_rankings=materialized_rankings,
        prefixes=prefixes,
        qrels=qrels,
        query_coord=structural.query_coord,
        query_ids=queries.ids,
        query_indices=eval_queries,
        query_sketch=structural.query_sketch,
        query_sparse=query_sparse,
        teacher_rankings=teacher_rankings,
    )
    sources = m517.evaluate_prefix_oracles(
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
    )
    sources.update(evaluate_qrels_policies(
        args=args,
        doc_count=len(subset_doc_ids),
        features=eval_features,
        per_prefix=eval_per_prefix,
        policies=policies,
        prefixes=prefixes,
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
        '# M518 Qrels-Oracle Imitation',
        '',
        'M518 trains a diagnostic prefix policy on train-qrels objectives but',
        'uses only qrels-free route/query features at heldout inference.',
        '',
        'This is not a deployable final method; it tests learnability of the',
        'M517 qrels-oracle frontier.',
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
            0 if item[0].startswith('m518') else 1,
            -float(item[1].get('ndcg_at_10', 0.0)),
        ),
    ):
        if not source.startswith(('m517', 'm518')):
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
        '## Learned Policies',
        '',
    ])
    for source, detail in sorted(details.items()):
        if source.startswith('m518_qrels_policy'):
            lines.append(f"- `{source}`: `{detail.get('policy', {})}`")
    lines.extend([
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
        evaluate_imitation_task(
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
            'qrels_policy_touch_lambdas': args.qrels_policy_touch_lambdas,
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
