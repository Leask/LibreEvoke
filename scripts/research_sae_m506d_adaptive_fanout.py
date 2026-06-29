#!/usr/bin/env python3
"""M506d qrels-free adaptive fanout gate.

M506c showed that TRECCOVID's M506b failure is mostly fixed-fanout coverage,
not a semantic failure of the PPLX-root support head.  M506d keeps the same
support-head training and evaluates a simple query-time fanout controller:

    if base-prefix candidate ratio is low, use a larger prefix

The policy uses no qrels, no dataset name, and no BM25.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    score_ranking,
    topk_sparse,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import (
    K_VALUES,
    average,
    average_metric_rows,
    build_structural_surface,
    dense_rankings,
    evaluate_dense_source,
    evaluate_posting_route,
    overlap_at,
    parse_csv,
    ranking_to_score_rows,
    resolve_task_roots,
    route_scores,
    safe_normalize,
    split_queries,
    teacher_surface,
)
from research_sae_m506b_candidate_support_head import (
    collect_support_groups,
    metric,
    project_support,
    train_support_head,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m506d-adaptive-fanout')
DEFAULT_TASKS = 'ArguAna,FiQA2018,SCIDOCS,TRECCOVID'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M506d qrels-free adaptive fanout gate.',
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
    parser.add_argument('--mid-threshold', type=float, default=0.30)
    parser.add_argument('--high-threshold', type=float, default=0.20)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--positive-k', type=int, default=100)
    parser.add_argument('--teacher-pool-k', type=int, default=512)
    parser.add_argument('--structural-negative-k', type=int, default=256)
    parser.add_argument('--random-negatives', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=256)
    parser.add_argument('--max-eval-queries', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--project-batch-size', type=int, default=4096)
    parser.add_argument('--learning-rate', type=float, default=4.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--support-temperature', type=float, default=0.08)
    parser.add_argument('--bce-weight', type=float, default=1.0)
    parser.add_argument('--listwise-weight', type=float, default=0.20)
    parser.add_argument('--score-weight', type=float, default=0.75)
    parser.add_argument('--anchor-weight', type=float, default=0.02)
    parser.add_argument('--balance-weight', type=float, default=0.01)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=5064)
    parser.add_argument('--json-name', default='m506d_adaptive_fanout.json')
    parser.add_argument('--report-name', default='m506d_adaptive_fanout.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m506d] {message}', flush=True)


def args_with_prefix(args: argparse.Namespace, prefix: int) -> argparse.Namespace:
    scoped = copy.copy(args)
    scoped.prefix = prefix
    return scoped


def select_prefix(
    base_ratio: float,
    *,
    args: argparse.Namespace,
) -> int:
    if base_ratio < args.high_threshold:
        return int(args.high_prefix)
    if base_ratio < args.mid_threshold:
        return int(args.mid_prefix)
    return int(args.base_prefix)


def evaluate_adaptive_route(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_active: np.ndarray,
    doc_coord: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    candidate_doc_coord: np.ndarray,
    candidate_query_coord: np.ndarray,
    qrels: dict[str, dict[str, float]],
    eval_queries: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
    materialized_rankings: dict[int, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_sparse = topk_sparse(
        candidate_doc_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        candidate_query_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    heads_by_prefix = {
        int(prefix): build_coordinate_heads(doc_sparse, prefix=int(prefix))
        for prefix in sorted({
            int(args.base_prefix),
            int(args.mid_prefix),
            int(args.high_prefix),
        })
    }
    metric_rows = []
    fanouts = []
    base_fanouts = []
    candidate_recalls = []
    teacher_overlaps = []
    materialized_overlaps = []
    selected_prefixes = []
    doc_count = float(max(len(doc_ids), 1))
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = str(query_ids[query_index])
        if query_id not in qrels:
            continue
        base_candidates = heads_by_prefix[int(args.base_prefix)].candidates(
            query_sparse[query_index],
        )
        base_ratio = len(base_candidates) / doc_count
        prefix = select_prefix(base_ratio, args=args)
        candidates = heads_by_prefix[prefix].candidates(query_sparse[query_index])
        selected_prefixes.append(prefix)
        base_fanouts.append(base_ratio)
        fanouts.append(len(candidates) / doc_count)
        if len(candidates) == 0:
            metric_rows.append(score_ranking(
                ranking=[],
                qrels=qrels[query_id],
                k_values=K_VALUES,
            ))
            candidate_recalls.append(0.0)
            teacher_overlaps.append(0.0)
            materialized_overlaps.append(0.0)
            continue
        scores = route_scores(
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            query_coord=query_coord,
            query_sketch=query_sketch,
            query_index=query_index,
            doc_indices=candidates,
        )
        ranking_rows = ranking_to_score_rows(
            doc_ids=doc_ids,
            indices=candidates,
            scores=scores,
            top_k=args.top_k,
        )
        metric_rows.append(score_ranking(
            ranking=ranking_rows,
            qrels=qrels[query_id],
            k_values=K_VALUES,
        ))
        order = np.argsort(-scores, kind='mergesort')[:args.top_k]
        ranked_indices = candidates[order]
        teacher_top = teacher_rankings[query_index][:100]
        materialized_top = materialized_rankings[query_index][:100]
        candidate_set = set(int(index) for index in candidates.tolist())
        candidate_recalls.append(
            len(candidate_set & set(int(i) for i in teacher_top.tolist())) / 100.0,
        )
        teacher_overlaps.append(overlap_at(ranked_indices, teacher_top, 100))
        materialized_overlaps.append(overlap_at(ranked_indices, materialized_top, 100))
    prefix_histogram = {
        str(prefix): int(sum(1 for item in selected_prefixes if item == prefix))
        for prefix in sorted(set(selected_prefixes))
    }
    return {
        'candidate_recall_at_100': average(candidate_recalls),
        'fanout': {
            'mean_base_touched_ratio': average(base_fanouts),
            'mean_touched_docs': round(float(np.mean(fanouts)) * len(doc_ids), 2)
            if fanouts else 0.0,
            'mean_touched_ratio': average(fanouts),
        },
        'metrics': average_metric_rows(metric_rows),
        'overlap_vs_materialized_at_100': average(materialized_overlaps),
        'overlap_vs_teacher_at_100': average(teacher_overlaps),
        'prefix_histogram': prefix_histogram,
        'queries': len(metric_rows),
        'selected_prefix_mean': average([float(item) for item in selected_prefixes]),
    }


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
        f'm506d_structural_fixed_p{args.base_prefix}': evaluate_posting_route(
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
    groups = collect_support_groups(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        structural_doc_coord=structural.doc_coord,
        structural_query_coord=structural.query_coord,
        train_queries=train_queries,
        args=args_with_prefix(args, args.base_prefix),
        seed=args.seed + len(task_name),
    )
    training = {}
    for variant in parse_csv(args.variants):
        log(f'{task_name}: train support {variant}')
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
        log(f'{task_name}: project support {variant}')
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
        for prefix in [args.base_prefix, args.mid_prefix, args.high_prefix]:
            sources[
                f'm506d_{variant}_fixed_p{prefix}'
            ] = evaluate_posting_route(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_active=structural.doc_active,
                doc_coord=structural.doc_coord,
                doc_sketch=structural.doc_sketch,
                query_coord=structural.query_coord,
                query_sketch=structural.query_sketch,
                candidate_doc_coord=doc_support,
                candidate_query_coord=query_support,
                qrels=qrels,
                eval_queries=eval_queries,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                args=args_with_prefix(args, prefix),
            )
        sources[
            f'm506d_{variant}_adaptive_count'
        ] = evaluate_adaptive_route(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active,
            doc_coord=structural.doc_coord,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            candidate_doc_coord=doc_support,
            candidate_query_coord=query_support,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=args,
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
                'prefix_histogram': row.get('prefix_histogram', {}),
                'selected_prefix_mean': row.get('selected_prefix_mean', 0.0),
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
        '# M506d Adaptive Fanout',
        '',
        'M506d evaluates a qrels-free count-adaptive prefix policy on top of',
        'the M506b support head and fixed structural dense-tail scorer.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Prefixes: base `{payload['config']['base_prefix']}`, "
        f"mid `{payload['config']['mid_prefix']}`, "
        f"high `{payload['config']['high_prefix']}`",
        f"- Thresholds: mid `{payload['config']['mid_threshold']}`, "
        f"high `{payload['config']['high_threshold']}`",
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
    lines.extend(['', '## Per Task Adaptive Rows', ''])
    lines.append(
        '| Task | Source | NDCG@10 | Dense O@100 | Cand R@100 | Touch | Prefix Hist |',
    )
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | --- |')
    for row in payload['summary']['unit_rows']:
        if not row['source'].endswith('_adaptive_count'):
            continue
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{row['main_score']:.5f} | "
            f"{row['overlap_vs_teacher_at_100']:.5f} | "
            f"{row['candidate_recall_at_100']:.5f} | "
            f"{float(row.get('fanout', {}).get('mean_touched_ratio', 0.0)):.5f} | "
            f"`{row.get('prefix_histogram', {})}` |",
        )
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
            'high_prefix': args.high_prefix,
            'high_threshold': args.high_threshold,
            'mid_prefix': args.mid_prefix,
            'mid_threshold': args.mid_threshold,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
            'variants': parse_csv(args.variants),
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
