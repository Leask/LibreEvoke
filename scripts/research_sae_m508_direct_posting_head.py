#!/usr/bin/env python3
"""M508 direct posting-head target shaping.

M507 showed that full route features can recover useful ranking signal, while
support-only posthoc gates cannot.  M508 moves the pressure back into the
posting/support head: train the head to preserve dense-teacher and p768
route-winner candidates directly, then evaluate whether lower prefixes improve.

This is still a materialized-dense stage-A gate.  It validates target/loss
shape before spending LoRA or RL compute on raw PPLX.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    top_indices,
    topk_sparse,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import (
    average,
    build_structural_surface,
    dense_rankings,
    evaluate_dense_source,
    evaluate_posting_route,
    parse_csv,
    resolve_task_roots,
    route_scores,
    safe_normalize,
    split_queries,
    teacher_surface,
)
from research_sae_m506b_candidate_support_head import (
    SupportGroups,
    metric,
    project_support,
    train_support_head,
)
from research_sae_m506d_adaptive_fanout import (
    args_with_prefix,
    evaluate_adaptive_route,
)
from research_sae_m507_learned_admission_gate import hand_gate_args


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m508-direct-posting-head')
DEFAULT_TASKS = 'ArguAna,FiQA2018,SCIDOCS,TRECCOVID'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M508 direct posting-head target shaping.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--variants', default='rotation_residual')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--hidden-dims', type=int, default=1024)
    parser.add_argument('--sketch-dims', type=int, default=128)
    parser.add_argument('--base-prefix', type=int, default=256)
    parser.add_argument('--mid-prefix', type=int, default=512)
    parser.add_argument('--high-prefix', type=int, default=768)
    parser.add_argument('--hand-mid-threshold', type=float, default=0.30)
    parser.add_argument('--hand-high-threshold', type=float, default=0.20)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--positive-k', type=int, default=100)
    parser.add_argument('--winner-k', type=int, default=160)
    parser.add_argument('--teacher-pool-k', type=int, default=512)
    parser.add_argument('--structural-negative-k', type=int, default=512)
    parser.add_argument('--random-negatives', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=256)
    parser.add_argument('--max-eval-queries', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--project-batch-size', type=int, default=4096)
    parser.add_argument('--learning-rate', type=float, default=4.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--support-temperature', type=float, default=0.08)
    parser.add_argument('--bce-weight', type=float, default=1.2)
    parser.add_argument('--listwise-weight', type=float, default=0.30)
    parser.add_argument('--score-weight', type=float, default=0.90)
    parser.add_argument('--anchor-weight', type=float, default=0.02)
    parser.add_argument('--balance-weight', type=float, default=0.01)
    parser.add_argument('--winner-weight', type=float, default=2.0)
    parser.add_argument('--teacher-weight', type=float, default=4.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=5080)
    parser.add_argument('--json-name', default='m508_direct_posting_head.json')
    parser.add_argument('--report-name', default='m508_direct_posting_head.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m508] {message}', flush=True)


def sample_without(
    *,
    count: int,
    excluded: set[int],
    limit: int,
    rng: np.random.Generator,
) -> list[int]:
    output: list[int] = []
    attempts = 0
    max_attempts = max(100, limit * 30)
    while len(output) < limit and attempts < max_attempts:
        value = int(rng.integers(0, count))
        attempts += 1
        if value in excluded:
            continue
        excluded.add(value)
        output.append(value)
    return output


def choose_route_winners(
    *,
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    query_index: int,
    candidates: np.ndarray,
    dense_scores: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    if len(candidates) == 0:
        return np.asarray([], dtype=np.int64)
    route_values = route_scores(
        doc_active=doc_active,
        doc_sketch=doc_sketch,
        query_coord=query_coord,
        query_sketch=query_sketch,
        query_index=query_index,
        doc_indices=candidates,
    )
    dense_rank = candidates[np.argsort(
        -dense_scores[candidates],
        kind='mergesort',
    )[:args.winner_k]]
    route_rank = candidates[np.argsort(-route_values, kind='mergesort')[:args.winner_k]]
    selected = sorted(
        set(int(index) for index in dense_rank.tolist())
        | set(int(index) for index in route_rank.tolist()),
    )
    return np.asarray(selected, dtype=np.int64)


def collect_direct_posting_groups(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    structural_doc_coord: np.ndarray,
    structural_query_coord: np.ndarray,
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    train_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> SupportGroups:
    rng = np.random.default_rng(seed)
    query_list = train_queries.tolist()
    if args.max_train_groups > 0 and len(query_list) > args.max_train_groups:
        query_list = sorted(
            rng.choice(
                np.asarray(query_list, dtype=np.int64),
                size=args.max_train_groups,
                replace=False,
            ).tolist(),
        )
    structural_sparse = topk_sparse(
        structural_doc_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    structural_queries = topk_sparse(
        structural_query_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    heads = build_coordinate_heads(structural_sparse, prefix=args.high_prefix)
    query_rows = []
    doc_rows = []
    label_rows = []
    target_rows = []
    weight_rows = []
    for query_index in query_list:
        query_index = int(query_index)
        dense_scores = doc_matrix @ query_matrix[query_index]
        teacher_docs = top_indices(dense_scores, top_k=args.teacher_pool_k)
        teacher_top = teacher_docs[:args.positive_k]
        high_candidates = heads.candidates(structural_queries[query_index])
        winners = choose_route_winners(
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            query_coord=query_coord,
            query_sketch=query_sketch,
            query_index=query_index,
            candidates=high_candidates,
            dense_scores=dense_scores,
            args=args,
        )
        positive_set = (
            set(int(index) for index in teacher_top.tolist())
            | set(int(index) for index in winners.tolist())
        )
        positive_limit = int(args.positive_k + args.winner_k)
        positives = sorted(
            positive_set,
            key=lambda index: -float(dense_scores[int(index)]),
        )[:positive_limit]
        if len(positives) < positive_limit:
            for index in teacher_docs.tolist():
                index = int(index)
                if index in positives:
                    continue
                positives.append(index)
                if len(positives) >= positive_limit:
                    break
        positive_set = set(int(index) for index in positives)
        high_pool = [
            int(index)
            for index in high_candidates.tolist()
            if int(index) not in positive_set
        ]
        if len(high_pool) > args.structural_negative_k:
            high_pool = sorted(
                high_pool,
                key=lambda index: -float(dense_scores[index]),
            )[:args.structural_negative_k]
        excluded = set(int(index) for index in teacher_docs.tolist())
        excluded.update(int(index) for index in winners.tolist())
        excluded.update(high_pool)
        random_pool = sample_without(
            count=len(doc_matrix),
            excluded=excluded,
            limit=args.random_negatives,
            rng=rng,
        )
        selected = positives + high_pool + random_pool
        teacher_set = set(int(index) for index in teacher_top.tolist())
        winner_set = set(int(index) for index in winners.tolist())
        labels = []
        weights = []
        for index in selected:
            if int(index) in positive_set:
                labels.append(1.0)
                weight = 1.0
                if int(index) in teacher_set:
                    weight += float(args.teacher_weight)
                if int(index) in winner_set:
                    weight += float(args.winner_weight)
                weights.append(weight)
            elif int(index) in high_pool:
                labels.append(0.0)
                weights.append(1.25)
            else:
                labels.append(0.0)
                weights.append(0.25)
        query_rows.append(query_index)
        doc_rows.append(np.asarray(selected, dtype=np.int64))
        label_rows.append(np.asarray(labels, dtype=np.float32))
        target_rows.append(dense_scores[selected].astype(np.float32))
        weight_rows.append(np.asarray(weights, dtype=np.float32))
    return SupportGroups(
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        labels=np.asarray(label_rows, dtype=np.float32),
        query_indices=np.asarray(query_rows, dtype=np.int64),
        targets=np.asarray(target_rows, dtype=np.float32),
        weights=np.asarray(weight_rows, dtype=np.float32),
    )


def run_task(
    task_name: str,
    task_root: Path,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    log(f'{task_name}: load rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = safe_normalize(documents.matrix)
    materialized_queries = safe_normalize(queries.matrix)
    teacher_docs = teacher_surface(args.teacher_surface, materialized_docs)
    teacher_queries = teacher_surface(args.teacher_surface, materialized_queries)
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task_name),
    )
    if args.max_eval_queries > 0 and len(eval_queries) > args.max_eval_queries:
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name) + 1)
        eval_queries = np.asarray(
            sorted(rng.choice(eval_queries, size=args.max_eval_queries, replace=False)),
            dtype=np.int64,
        )
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    log(
        f'{task_name}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train={len(train_queries)} eval={len(eval_queries)}',
    )
    structural = build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=args_with_prefix(args, args.base_prefix),
    )
    materialized_rankings = dense_rankings(
        doc_matrix=materialized_docs,
        query_matrix=materialized_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    teacher_rankings = dense_rankings(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    sources: dict[str, Any] = {
        'exact_materialized_dense': evaluate_dense_source(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=materialized_docs,
            query_matrix=materialized_queries,
            eval_queries=eval_queries,
            qrels=qrels,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            top_k=args.top_k,
        ),
        f'teacher_{args.teacher_surface}_dense': evaluate_dense_source(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            eval_queries=eval_queries,
            qrels=qrels,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            top_k=args.top_k,
        ),
        f'm508_structural_fixed_p{args.base_prefix}': evaluate_posting_route(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active,
            doc_coord=structural.doc_coord,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=args_with_prefix(args, args.base_prefix),
        ),
    }
    groups = collect_direct_posting_groups(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        structural_doc_coord=structural.doc_coord,
        structural_query_coord=structural.query_coord,
        doc_active=structural.doc_active,
        doc_sketch=structural.doc_sketch,
        query_coord=structural.query_coord,
        query_sketch=structural.query_sketch,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task_name),
    )
    training = {}
    for variant in parse_csv(args.variants):
        log(f'{task_name}: train direct posting {variant}')
        model, training_row = train_support_head(
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            structural_doc_coord=structural.doc_coord,
            structural_query_coord=structural.query_coord,
            groups=groups,
            rotation=structural.rotation,
            variant=variant,
            args=args_with_prefix(args, args.base_prefix),
        )
        training[variant] = training_row
        log(f'{task_name}: project direct posting {variant}')
        doc_support = project_support(
            model,
            teacher_docs,
            batch_size=args.project_batch_size,
        )
        query_support = project_support(
            model,
            teacher_queries,
            batch_size=args.project_batch_size,
        )
        candidate_doc_coord = (
            structural.doc_coord
            if variant.startswith('query_')
            else doc_support
        )
        for prefix in [args.base_prefix, args.mid_prefix, args.high_prefix]:
            sources[
                f'm508_{variant}_fixed_p{prefix}'
            ] = evaluate_posting_route(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_active=structural.doc_active,
                doc_coord=structural.doc_coord,
                doc_sketch=structural.doc_sketch,
                query_coord=structural.query_coord,
                query_sketch=structural.query_sketch,
                candidate_doc_coord=candidate_doc_coord,
                candidate_query_coord=query_support,
                qrels=qrels,
                eval_queries=eval_queries,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                args=args_with_prefix(args, prefix),
            )
        sources[
            f'm508_{variant}_hand_count'
        ] = evaluate_adaptive_route(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active,
            doc_coord=structural.doc_coord,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            candidate_doc_coord=candidate_doc_coord,
            candidate_query_coord=query_support,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=hand_gate_args(args),
        )
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task_name,
        'task_root': str(task_root),
        'training': training,
    }


def summarize_payload(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = {}
    unit_rows = []
    for unit in units:
        for source, row in unit['sources'].items():
            by_source.setdefault(source, []).append(row)
            unit_rows.append({
                'candidate_recall_at_100': row.get('candidate_recall_at_100', 0.0),
                'fanout': row.get('fanout', {}),
                'main_score': metric(row, 'ndcg_at_10'),
                'metrics': row.get('metrics', {}),
                'overlap_vs_teacher_at_100': row.get(
                    'overlap_vs_teacher_at_100',
                    0.0,
                ),
                'source': source,
                'task': unit['task'],
            })
    source_macro = {}
    for source, rows in sorted(by_source.items()):
        source_macro[source] = {
            'candidate_recall_at_100': average([
                float(row.get('candidate_recall_at_100', 0.0)) for row in rows
            ]),
            'main_score': average([metric(row, 'ndcg_at_10') for row in rows]),
            'overlap_vs_teacher_at_100': average([
                float(row.get('overlap_vs_teacher_at_100', 0.0)) for row in rows
            ]),
            'tasks': len(rows),
            'touched_ratio': average([
                float(row.get('fanout', {}).get('mean_touched_ratio', 0.0))
                for row in rows
            ]),
        }
    return {'source_macro': source_macro, 'unit_rows': unit_rows}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M508 Direct Posting Head',
        '',
        'M508 trains the posting/support head with direct dense-teacher and',
        'p768 route-winner targets.  This is the materialized-dense stage-A',
        'gate before LoRA/raw-PPLX training.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Prefixes: base `{payload['config']['base_prefix']}`, "
        f"mid `{payload['config']['mid_prefix']}`, "
        f"high `{payload['config']['high_prefix']}`",
        f"- Winner K: `{payload['config']['winner_k']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    source_rows: dict[str, list[dict[str, Any]]] = {}
    for unit in payload['units']:
        for source, row in unit['sources'].items():
            source_rows.setdefault(source, []).append(row)
    for source, rows in sorted(
        source_rows.items(),
        key=lambda item: -average([metric(row, 'ndcg_at_10') for row in item[1]]),
    ):
        lines.append(
            f"| `{source}` | "
            f"{average([metric(row, 'ndcg_at_10') for row in rows]):.5f} | "
            f"{average([metric(row, 'recall_at_100') for row in rows]):.5f} | "
            f"{average([metric(row, 'mrr_at_20') for row in rows]):.5f} | "
            f"{average([metric(row, 'map_at_100') for row in rows]):.5f} | "
            f"{average([float(row.get('overlap_vs_teacher_at_100', 0.0)) for row in rows]):.5f} | "
            f"{average([float(row.get('candidate_recall_at_100', 0.0)) for row in rows]):.5f} | "
            f"{average([float(row.get('fanout', {}).get('mean_touched_ratio', 0.0)) for row in rows]):.5f} |",
        )
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        for variant, row in sorted(unit['training'].items()):
            lines.append(
                f"- `{variant}` groups `{row['groups']}`, "
                f"docs/group `{row['docs_per_group']}`, device `{row['device']}`",
            )
            for key in ['loss', 'bce', 'score', 'listwise', 'anchor', 'balance']:
                lines.append(f"  - {key}: `{row[f'{key}_trace']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_roots = resolve_task_roots(args.tasks, shared_root=args.shared_root)
    units = [run_task(task, root, args=args) for task, root in task_roots]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'hand_high_threshold': args.hand_high_threshold,
            'hand_mid_threshold': args.hand_mid_threshold,
            'high_prefix': args.high_prefix,
            'mid_prefix': args.mid_prefix,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
            'variants': parse_csv(args.variants),
            'winner_k': args.winner_k,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summarize_payload(units),
        'units': units,
    }
    output_json = args.output_root / args.json_name
    output_md = args.output_root / args.report_name
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
