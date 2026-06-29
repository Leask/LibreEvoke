#!/usr/bin/env python3
"""M511 PPLX-LoRA posting route gate.

M510 showed that a small LoRA adapter can improve the learned support/posting
shape over the head-only PPLX route.  M511 moves the check from representation
diagnostics into the real posting route evaluator:

    text -> PPLX + LoRA support -> posting candidates -> structural scorer

The default run uses a route subset containing qrels positives and teacher
nearest neighbours.  This keeps the first gate cheap and index-consistent; it
is not reported as a full-corpus BEIR score.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m506_pplx_posting_adapter as m506
from research_sae_m393_mteb_tail_bm25_eval import (
    load_matrix_rows,
    load_qrels,
    top_indices,
    write_json,
)
from research_sae_m506d_adaptive_fanout import args_with_prefix


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m511-lora-route-gate')
DEFAULT_JSON_NAME = 'm511_lora_route_gate.json'
DEFAULT_REPORT_NAME = 'm511_lora_route_gate.md'


def parse_args() -> argparse.Namespace:
    """Parse M511-only flags, then delegate the rest to M510/M509."""

    route_parser = argparse.ArgumentParser(add_help=False)
    route_parser.add_argument('--route-doc-limit', type=int, default=4096)
    route_parser.add_argument('--route-teacher-docs-per-query', type=int, default=256)
    route_parser.add_argument('--route-prefixes', default='256,512,768')
    route_parser.add_argument('--route-full', action='store_true')
    route_parser.add_argument('--max-eval-queries', type=int, default=128)
    route_args, remaining = route_parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *remaining]
        args = m510.parse_args()
    finally:
        sys.argv = old_argv

    args.output_root = (
        DEFAULT_OUTPUT_ROOT
        if args.output_root == m509.DEFAULT_OUTPUT_ROOT
        else args.output_root
    )
    args.json_name = (
        DEFAULT_JSON_NAME
        if args.json_name in {
            'm509_pplx_direct_posting.json',
            'm510_pplx_lora_direct_posting.json',
        }
        else args.json_name
    )
    args.report_name = (
        DEFAULT_REPORT_NAME
        if args.report_name in {
            'm509_pplx_direct_posting.md',
            'm510_pplx_lora_direct_posting.md',
        }
        else args.report_name
    )
    args.route_doc_limit = 0 if route_args.route_full else route_args.route_doc_limit
    args.max_eval_queries = route_args.max_eval_queries
    args.route_teacher_docs_per_query = route_args.route_teacher_docs_per_query
    args.route_prefixes = route_args.route_prefixes
    return args


def log(message: str) -> None:
    print(f'[m511] {message}', flush=True)


def average(values: Sequence[float]) -> float:
    return round(float(sum(values) / len(values)), 5) if values else 0.0


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get('metrics', {}).get(name, 0.0))


def select_route_docs(
    *,
    doc_ids: Sequence[str],
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
    teacher_docs: np.ndarray,
    teacher_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> np.ndarray:
    if args.route_doc_limit <= 0 or args.route_doc_limit >= len(doc_ids):
        return np.arange(len(doc_ids), dtype=np.int64)

    selected: set[int] = set()
    doc_id_to_index = {str(doc_id): index for index, doc_id in enumerate(doc_ids)}
    for query_index in eval_queries.tolist():
        query_id = str(query_ids[int(query_index)])
        for doc_id in qrels.get(query_id, {}):
            if doc_id in doc_id_to_index:
                selected.add(int(doc_id_to_index[doc_id]))

    per_query = max(0, int(args.route_teacher_docs_per_query))
    if per_query > 0:
        for query_index in eval_queries.tolist():
            scores = teacher_docs @ teacher_queries[int(query_index)]
            for index in top_indices(scores, top_k=min(per_query, len(doc_ids))):
                selected.add(int(index))

    rng = np.random.default_rng(seed)
    target = max(args.route_doc_limit, len(selected))
    if len(selected) < target:
        remaining = np.setdiff1d(
            np.arange(len(doc_ids), dtype=np.int64),
            np.asarray(sorted(selected), dtype=np.int64),
            assume_unique=True,
        )
        extra_count = min(target - len(selected), len(remaining))
        if extra_count > 0:
            extra = rng.choice(remaining, size=extra_count, replace=False)
            selected.update(int(index) for index in extra.tolist())

    return np.asarray(sorted(selected), dtype=np.int64)


def project_route_support(
    *,
    model: m509.PplxDirectPostingEncoder,
    tokenizer: Any,
    doc_indices: np.ndarray,
    documents: Any,
    queries: Any,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    log(
        f'project route texts docs={len(doc_indices)} '
        f'queries={len(queries.ids)}',
    )
    doc_texts = [documents.texts[int(index)] for index in doc_indices.tolist()]
    pred_doc_dense, pred_doc_support = m509.project_texts(
        model=model,
        tokenizer=tokenizer,
        texts=doc_texts,
        query=False,
        args=args,
    )
    pred_query_dense, pred_query_support = m509.project_texts(
        model=model,
        tokenizer=tokenizer,
        texts=queries.texts,
        query=True,
        args=args,
    )
    return (
        pred_doc_dense.astype(np.float32, copy=False),
        pred_doc_support.astype(np.float32, copy=False),
        pred_query_dense.astype(np.float32, copy=False),
        pred_query_support.astype(np.float32, copy=False),
    )


def evaluate_route_task(
    task_name: str,
    task_root: Path,
    *,
    task_index: int,
    target: m509.DirectTaskTargets,
    model: m509.PplxDirectPostingEncoder,
    tokenizer: Any,
    args: argparse.Namespace,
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
    doc_indices = select_route_docs(
        doc_ids=documents.ids,
        eval_queries=eval_queries,
        qrels=qrels,
        query_ids=queries.ids,
        teacher_docs=teacher_docs,
        teacher_queries=teacher_queries,
        args=args,
        seed=args.seed + task_index + 511,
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
    pred_doc_dense, pred_doc_support, pred_query_dense, pred_query_support = (
        project_route_support(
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
    route_prefixes = [int(value) for value in m506.parse_csv(args.route_prefixes)]
    for prefix in route_prefixes:
        prefix_args = args_with_prefix(args, prefix)
        sources[f'm506_structural_candidates_p{prefix}'] = m506.evaluate_posting_route(
            doc_ids=subset_doc_ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active[doc_indices],
            doc_coord=structural.doc_coord[doc_indices],
            doc_sketch=structural.doc_sketch[doc_indices],
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=prefix_args,
        )
        sources[f'm511_lora_support_candidates_p{prefix}'] = (
            m506.evaluate_posting_route(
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
        )
    diagnostics = {
        'doc_dense_cosine': m509.row_cosine(
            pred_doc_dense,
            target.doc_dense[doc_indices],
        ),
        'doc_support_active_jaccard': m509.active_jaccard(
            pred_doc_support,
            target.doc_support[doc_indices],
            args.active_dims,
        ),
        'doc_support_cosine': m509.row_cosine(
            pred_doc_support,
            target.doc_support[doc_indices],
        ),
        'query_dense_cosine': m509.row_cosine(pred_query_dense, target.query_dense),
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
        'route_mode': 'full' if args.route_doc_limit <= 0 else 'route_subset',
        'sources': sources,
        'split': 'heldout_query_canary',
        'task': task_name,
        'target_training': target.training,
    }


def summarize_payload(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        for source, row in unit['sources'].items():
            by_source.setdefault(source, []).append(row)
    source_macro = {}
    for source, rows in sorted(by_source.items()):
        source_macro[source] = {
            'candidate_recall_at_100': average([
                float(row.get('candidate_recall_at_100', 0.0)) for row in rows
            ]),
            'map_at_100': average([metric(row, 'map_at_100') for row in rows]),
            'mrr_at_20': average([metric(row, 'mrr_at_20') for row in rows]),
            'ndcg_at_10': average([metric(row, 'ndcg_at_10') for row in rows]),
            'overlap_vs_teacher_at_100': average([
                float(row.get('overlap_vs_teacher_at_100', 0.0)) for row in rows
            ]),
            'recall_at_100': average([metric(row, 'recall_at_100') for row in rows]),
            'tasks': len(rows),
            'touched_ratio': average([
                float(row.get('fanout', {}).get('mean_touched_ratio', 0.0))
                for row in rows
            ]),
        }
    return {'source_macro': source_macro}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M511 PPLX-LoRA Route Gate',
        '',
        'M511 evaluates the M510 LoRA support output inside the real posting',
        'route/qrels evaluator.  The default mode is a route subset containing',
        'qrels positives and teacher dense nearest neighbours; it is a routing',
        'gate, not a full-corpus BEIR score.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Route mode: `{payload['config']['route_mode']}`",
        f"- Route doc limit: `{payload['config']['route_doc_limit']}`",
        f"- Prefixes: `{payload['config']['route_prefixes']}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Model: `{payload['config']['model_name']}`",
        '',
        '## Macro Route Metrics',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Dense O@100 | Cand R@100 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    source_macro = payload['summary']['source_macro']
    for source, row in sorted(
        source_macro.items(),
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
    lines.extend([
        '',
        '## Per-Task Route Metrics',
        '',
        '| Task | Route Docs | Source | NDCG@10 | R@100 | MRR@20 | '
        'MAP@100 | Cand R@100 | Touch |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for source, row in sorted(unit['sources'].items()):
            lines.append(
                f"| `{unit['task']}` | "
                f"{int(unit['route_docs'])}/{int(unit['route_docs_total'])} | "
                f"`{source}` | "
                f"{metric(row, 'ndcg_at_10'):.5f} | "
                f"{metric(row, 'recall_at_100'):.5f} | "
                f"{metric(row, 'mrr_at_20'):.5f} | "
                f"{metric(row, 'map_at_100'):.5f} | "
                f"{float(row.get('candidate_recall_at_100', 0.0)):.5f} | "
                f"{float(row.get('fanout', {}).get('mean_touched_ratio', 0.0)):.5f} |",
            )
    lines.extend([
        '',
        '## Representation Diagnostics',
        '',
        '| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | '
        'Query Support Cos | Doc Active Jaccard | Query Active Jaccard |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_support_cosine']):.5f} | "
            f"{float(row['query_support_cosine']):.5f} | "
            f"{float(row['doc_support_active_jaccard']):.5f} | "
            f"{float(row['query_support_active_jaccard']):.5f} |",
        )
    lines.extend([
        '',
        '## Training Trace',
        '',
        f"`{payload['training']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m509.m508.resolve_task_roots(args.tasks, shared_root=args.shared_root)
    targets = [
        m509.build_direct_targets(task, root, index, args=args)
        for index, (task, root) in enumerate(task_roots)
    ]
    rows = m509.build_training_rows(targets, args=args)
    if not rows:
        raise ValueError('no training rows collected')
    dense_dims = int(targets[0].doc_dense.shape[1])
    log(f'train PPLX LoRA route model rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, training = m510.train_model(
        rows,
        args=args,
        dense_dims=dense_dims,
    )
    units = [
        evaluate_route_task(
            task,
            root,
            task_index=index,
            target=targets[index],
            model=model,
            tokenizer=tokenizer,
            args=args,
        )
        for index, (task, root) in enumerate(task_roots)
    ]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'model_name': args.model_name,
            'route_doc_limit': args.route_doc_limit,
            'route_mode': 'full' if args.route_doc_limit <= 0 else 'route_subset',
            'route_prefixes': m506.parse_csv(args.route_prefixes),
            'route_teacher_docs_per_query': args.route_teacher_docs_per_query,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
            'variant': args.variant,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize_payload(units),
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
