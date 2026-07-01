#!/usr/bin/env python3
"""M529 raw-denseout candidate dense-rerank diagnostics.

M528 showed near-perfect candidate recall but a remaining NDCG gap versus
dense.  M529 tests whether the gap is only candidate-internal ordering:

    raw denseout support -> posting candidates -> dense-score rerank

No training is performed.  Teacher rerank is an upper-bound diagnostic; self
rerank tests whether raw denseout scores are already sufficient in practice.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m506_pplx_posting_adapter as m506
import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m511_lora_route_gate as m511
import research_sae_m520_support_target_ablation as m520
import research_sae_m528_raw_denseout_route_gate as m528
from research_sae_m393_mteb_tail_bm25_eval import (
    load_matrix_rows,
    load_qrels,
    write_json,
)
from research_sae_m506d_adaptive_fanout import args_with_prefix


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m529-raw-candidate-dense-rerank')
DEFAULT_JSON_NAME = 'm529_raw_candidate_dense_rerank.json'
DEFAULT_REPORT_NAME = 'm529_raw_candidate_dense_rerank.md'


def parse_args() -> Any:
    args = m528.parse_args()
    args.output_root = (
        DEFAULT_OUTPUT_ROOT
        if args.output_root == m528.DEFAULT_OUTPUT_ROOT
        else args.output_root
    )
    args.json_name = (
        DEFAULT_JSON_NAME
        if args.json_name == m528.DEFAULT_JSON_NAME
        else args.json_name
    )
    args.report_name = (
        DEFAULT_REPORT_NAME
        if args.report_name == m528.DEFAULT_REPORT_NAME
        else args.report_name
    )
    return args


def log(message: str) -> None:
    print(f'[m529] {message}', flush=True)


def average(values: Sequence[float]) -> float:
    return round(float(sum(values) / len(values)), 5) if values else 0.0


def overlap_at(left: np.ndarray, right: np.ndarray, k: int) -> float:
    left_set = set(int(index) for index in left[:k].tolist())
    right_set = set(int(index) for index in right[:k].tolist())
    return len(left_set & right_set) / float(max(len(right_set), 1))


def evaluate_dense_rerank_candidates(
    *,
    args: Any,
    candidate_doc_coord: np.ndarray,
    candidate_query_coord: np.ndarray,
    doc_ids: Sequence[str],
    dense_doc_matrix: np.ndarray,
    dense_query_matrix: np.ndarray,
    eval_queries: np.ndarray,
    materialized_rankings: dict[int, np.ndarray],
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
    source_name: str,
    teacher_rankings: dict[int, np.ndarray],
) -> tuple[str, dict[str, Any]]:
    doc_sparse = m506.topk_sparse(
        candidate_doc_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = m506.topk_sparse(
        candidate_query_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    heads = m506.build_coordinate_heads(doc_sparse, prefix=args.prefix)
    metric_rows = []
    fanouts = []
    candidate_recalls = []
    teacher_overlaps = []
    materialized_overlaps = []
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = str(query_ids[query_index])
        if query_id not in qrels:
            continue
        candidates = heads.candidates(query_sparse[query_index])
        fanouts.append(len(candidates) / float(max(len(doc_ids), 1)))
        if len(candidates) == 0:
            metric_rows.append(m506.score_ranking(
                ranking=[],
                qrels=qrels[query_id],
                k_values=m506.K_VALUES,
            ))
            candidate_recalls.append(0.0)
            teacher_overlaps.append(0.0)
            materialized_overlaps.append(0.0)
            continue
        scores = dense_doc_matrix[candidates] @ dense_query_matrix[query_index]
        ranking_rows = m506.ranking_to_score_rows(
            doc_ids=doc_ids,
            indices=candidates,
            scores=scores,
            top_k=args.top_k,
        )
        metric_rows.append(m506.score_ranking(
            ranking=ranking_rows,
            qrels=qrels[query_id],
            k_values=m506.K_VALUES,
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
    return source_name, {
        'candidate_recall_at_100': average(candidate_recalls),
        'fanout': {
            'mean_touched_docs': round(float(np.mean(fanouts)) * len(doc_ids), 2)
            if fanouts else 0.0,
            'mean_touched_ratio': average(fanouts),
        },
        'metrics': m506.average_metric_rows(metric_rows),
        'overlap_vs_materialized_at_100': average(materialized_overlaps),
        'overlap_vs_teacher_at_100': average(teacher_overlaps),
        'queries': len(metric_rows),
    }


def evaluate_task(
    task_name: str,
    task_root: Path,
    *,
    args: Any,
    model: Any,
    target: m509.DirectTaskTargets,
    task_index: int,
    tokenizer: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = m506.safe_normalize(documents.matrix)
    materialized_queries = m506.safe_normalize(queries.matrix)
    teacher_docs = m506.teacher_surface(args.teacher_surface, materialized_docs)
    teacher_queries = m506.teacher_surface(args.teacher_surface, materialized_queries)
    train_queries, eval_queries = m506.split_queries(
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
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    doc_indices = m511.select_route_docs(
        doc_ids=documents.ids,
        eval_queries=eval_queries,
        qrels=qrels,
        query_ids=queries.ids,
        teacher_docs=teacher_docs,
        teacher_queries=teacher_queries,
        args=args,
        seed=args.seed + task_index + 529,
    )
    log(
        f'{task_name}: route docs={len(doc_indices)}/{len(documents.ids)} '
        f'eval_queries={len(eval_queries)}',
    )
    route_args = args_with_prefix(args, args.base_prefix)
    structural = m506.build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=route_args,
    )
    _pred_doc_dense, pred_doc_support, _pred_query_dense, pred_query_support = (
        m511.project_route_support(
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
    materialized_rankings = m506.dense_rankings(
        doc_matrix=subset_materialized_docs,
        query_matrix=materialized_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    teacher_rankings = m506.dense_rankings(
        doc_matrix=subset_teacher_docs,
        query_matrix=teacher_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    sources: dict[str, Any] = {
        'route_subset_materialized_dense': m506.evaluate_dense_source(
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
            m506.evaluate_dense_source(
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
    for prefix in [int(value) for value in m506.parse_csv(args.route_prefixes)]:
        prefix_args = args_with_prefix(args, prefix)
        raw_source = f'm529_raw_denseout_route_p{prefix}'
        sources[raw_source] = m506.evaluate_posting_route(
            doc_ids=subset_doc_ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active[doc_indices],
            doc_coord=structural.doc_coord[doc_indices],
            doc_sketch=structural.doc_sketch[doc_indices],
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            candidate_doc_coord=pred_doc_support,
            candidate_query_coord=pred_query_support,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=prefix_args,
        )
        source, row = evaluate_dense_rerank_candidates(
            args=prefix_args,
            candidate_doc_coord=pred_doc_support,
            candidate_query_coord=pred_query_support,
            doc_ids=subset_doc_ids,
            dense_doc_matrix=subset_teacher_docs,
            dense_query_matrix=teacher_queries,
            eval_queries=eval_queries,
            materialized_rankings=materialized_rankings,
            qrels=qrels,
            query_ids=queries.ids,
            source_name=f'm529_raw_denseout_teacher_rerank_p{prefix}',
            teacher_rankings=teacher_rankings,
        )
        sources[source] = row
        source, row = evaluate_dense_rerank_candidates(
            args=prefix_args,
            candidate_doc_coord=pred_doc_support,
            candidate_query_coord=pred_query_support,
            doc_ids=subset_doc_ids,
            dense_doc_matrix=pred_doc_support,
            dense_query_matrix=pred_query_support,
            eval_queries=eval_queries,
            materialized_rankings=materialized_rankings,
            qrels=qrels,
            query_ids=queries.ids,
            source_name=f'm529_raw_denseout_self_rerank_p{prefix}',
            teacher_rankings=teacher_rankings,
        )
        sources[source] = row
    diagnostics = {
        'doc_support_active_jaccard': m509.active_jaccard(
            pred_doc_support,
            target.doc_support[doc_indices],
            args.active_dims,
        ),
        'doc_support_cosine': m509.row_cosine(
            pred_doc_support,
            target.doc_support[doc_indices],
        ),
        'query_support_active_jaccard': m509.active_jaccard(
            pred_query_support,
            target.query_support,
            args.active_dims,
        ),
        'query_support_cosine': m509.row_cosine(
            pred_query_support,
            target.query_support,
        ),
    }
    return {
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'eval_queries': len(eval_queries),
        'route_docs': int(len(doc_indices)),
        'route_docs_total': len(documents.ids),
        'sources': sources,
        'task': task_name,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M529 Raw Candidate Dense-Rerank',
        '',
        'M529 keeps the M528 raw-denseout candidate generator and reranks those',
        'candidates with teacher dense scores and raw self denseout scores.',
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Dense O@100 | Cand R@100 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: -float(item[1].get('ndcg_at_10', 0.0)),
    ):
        lines.append(
            f"| `{source}` | "
            f"{float(row['ndcg_at_10']):.5f} | "
            f"{float(row['recall_at_100']):.5f} | "
            f"{float(row['mrr_at_20']):.5f} | "
            f"{float(row['map_at_100']):.5f} | "
            f"{float(row['overlap_vs_teacher_at_100']):.5f} | "
            f"{float(row['candidate_recall_at_100']):.5f} | "
            f"{float(row['touched_ratio']):.5f} |",
        )
    lines.extend(['', '## Config', '', f"`{payload['config']}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m509.m508.resolve_task_roots(args.tasks, shared_root=args.shared_root)
    targets = [
        m520.build_dense_signed_targets(task, root, index, args=args)
        for index, (task, root) in enumerate(task_roots)
    ]
    dense_dims = int(targets[0].doc_dense.shape[1])
    model, tokenizer, training = m528.build_identity_model(args, dense_dims)
    units = [
        evaluate_task(
            task,
            root,
            args=args,
            model=model,
            target=targets[index],
            task_index=index,
            tokenizer=tokenizer,
        )
        for index, (task, root) in enumerate(task_roots)
    ]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'route_doc_limit': args.route_doc_limit,
            'route_prefixes': m506.parse_csv(args.route_prefixes),
            'route_teacher_docs_per_query': args.route_teacher_docs_per_query,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': m511.summarize_payload(units),
        'training': training,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
