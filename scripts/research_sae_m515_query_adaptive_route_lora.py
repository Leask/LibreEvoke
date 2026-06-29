#!/usr/bin/env python3
"""M515 query-adaptive route fanout gate.

M514 showed that load-balancing losses move coordinate load, but do not improve
the compression frontier.  M515 stops changing the training objective and tests
a query-time controller instead:

    train the M512 baseline route model once,
    evaluate fixed p64/p96/p128,
    choose p64/p96/p128 per query from the p64 touched-doc ratio.

The controller is qrels-free, BM25-free, and dataset-agnostic.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m511_lora_route_gate as m511
import research_sae_m512_route_fanout_lora as m512
import research_sae_m513_route_objective_grid as m513
import research_sae_m514_load_balanced_route_lora as m514
import research_sae_m506d_adaptive_fanout as m506d
from research_sae_m393_mteb_tail_bm25_eval import (
    load_matrix_rows,
    load_qrels,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m515-query-adaptive-route-lora')
DEFAULT_JSON_NAME = 'm515_query_adaptive_route_lora.json'
DEFAULT_REPORT_NAME = 'm515_query_adaptive_route_lora.md'


@dataclass(frozen=True)
class AdaptivePreset:
    name: str
    high_threshold: float
    mid_threshold: float


PRESETS: dict[str, AdaptivePreset] = {
    't045_055': AdaptivePreset(
        name='t045_055',
        high_threshold=0.45,
        mid_threshold=0.55,
    ),
    't050_060': AdaptivePreset(
        name='t050_060',
        high_threshold=0.50,
        mid_threshold=0.60,
    ),
    't055_065': AdaptivePreset(
        name='t055_065',
        high_threshold=0.55,
        mid_threshold=0.65,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--adaptive-presets', default='t045_055,t050_060,t055_065')
    parser.add_argument('--adaptive-base-prefix', type=int, default=64)
    parser.add_argument('--adaptive-mid-prefix', type=int, default=96)
    parser.add_argument('--adaptive-high-prefix', type=int, default=128)
    local_args, remaining = parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *remaining]
        args = m512.parse_args()
    finally:
        sys.argv = old_argv

    args.output_root = (
        DEFAULT_OUTPUT_ROOT
        if args.output_root == m512.DEFAULT_OUTPUT_ROOT
        else args.output_root
    )
    args.json_name = (
        DEFAULT_JSON_NAME
        if args.json_name == m512.DEFAULT_JSON_NAME
        else args.json_name
    )
    args.report_name = (
        DEFAULT_REPORT_NAME
        if args.report_name == m512.DEFAULT_REPORT_NAME
        else args.report_name
    )
    args.adaptive_presets = [
        item.strip()
        for item in local_args.adaptive_presets.split(',')
        if item.strip()
    ]
    unknown = [item for item in args.adaptive_presets if item not in PRESETS]
    if unknown:
        raise ValueError(f'unknown adaptive presets: {unknown}')
    args.adaptive_base_prefix = local_args.adaptive_base_prefix
    args.adaptive_mid_prefix = local_args.adaptive_mid_prefix
    args.adaptive_high_prefix = local_args.adaptive_high_prefix
    return args


def log(message: str) -> None:
    print(f'[m515] {message}', flush=True)


def adaptive_args(
    args: argparse.Namespace,
    preset: AdaptivePreset,
) -> argparse.Namespace:
    scoped = copy.copy(args)
    scoped.base_prefix = int(args.adaptive_base_prefix)
    scoped.mid_prefix = int(args.adaptive_mid_prefix)
    scoped.high_prefix = int(args.adaptive_high_prefix)
    scoped.high_threshold = preset.high_threshold
    scoped.mid_threshold = preset.mid_threshold
    return scoped


def evaluate_adaptive_route_task(
    task_name: str,
    task_root: Path,
    *,
    args: argparse.Namespace,
    model: m509.PplxDirectPostingEncoder,
    target: m509.DirectTaskTargets,
    task_index: int,
    tokenizer: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = m511.m506.safe_normalize(documents.matrix)
    materialized_queries = m511.m506.safe_normalize(queries.matrix)
    teacher_docs = m511.m506.teacher_surface(args.teacher_surface, materialized_docs)
    teacher_queries = m511.m506.teacher_surface(
        args.teacher_surface,
        materialized_queries,
    )
    train_queries, eval_queries = m511.m506.split_queries(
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
        seed=args.seed + task_index + 515,
    )
    log(
        f'{task_name}: route docs={len(doc_indices)}/{len(documents.ids)} '
        f'eval_queries={len(eval_queries)}',
    )
    route_args = m511.args_with_prefix(args, args.base_prefix)
    structural = m511.m506.build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=route_args,
    )
    pred_doc_dense, pred_doc_support, pred_query_dense, pred_query_support = (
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
    materialized_rankings = m511.m506.dense_rankings(
        doc_matrix=subset_materialized_docs,
        query_matrix=materialized_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    teacher_rankings = m511.m506.dense_rankings(
        doc_matrix=subset_teacher_docs,
        query_matrix=teacher_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    sources: dict[str, Any] = {
        'route_subset_materialized_dense': m511.m506.evaluate_dense_source(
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
            m511.m506.evaluate_dense_source(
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
    for prefix in [int(value) for value in m511.m506.parse_csv(args.route_prefixes)]:
        prefix_args = m511.args_with_prefix(args, prefix)
        sources[f'm515_lora_fixed_p{prefix}'] = (
            m511.m506.evaluate_posting_route(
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
    for preset_name in args.adaptive_presets:
        preset = PRESETS[preset_name]
        sources[f'm515_lora_adaptive_{preset.name}'] = (
            m506d.evaluate_adaptive_route(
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
                args=adaptive_args(args, preset),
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
        'sources': sources,
        'split': 'heldout_query_canary',
        'task': task_name,
        'target_training': target.training,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M515 Query-Adaptive Route LoRA',
        '',
        'M515 keeps the M512 route objective fixed and tests a qrels-free',
        'query-time fanout controller.  The controller starts at p64 and raises',
        'individual queries to p96/p128 when p64 touched-doc ratio is low.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Fixed prefixes: `{payload['config']['route_prefixes']}`",
        f"- Adaptive presets: `{payload['config']['adaptive_presets']}`",
        f"- Adaptive prefixes: `{payload['config']['adaptive_prefixes']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch | Prefix Hist |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    source_macro = payload['summary']['source_macro']
    source_details = payload['summary']['source_details']
    for source, row in sorted(
        source_macro.items(),
        key=lambda item: (
            0 if item[0].startswith('m515_lora') else 1,
            -float(item[1].get('ndcg_at_10', 0.0)),
        ),
    ):
        if not source.startswith('m515_lora'):
            continue
        detail = source_details.get(source, {})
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


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = m511.summarize_payload(units)
    source_details: dict[str, dict[str, Any]] = {}
    for unit in units:
        for source, row in unit['sources'].items():
            if 'prefix_histogram' in row:
                source_details[source] = {
                    'prefix_histogram': row.get('prefix_histogram', {}),
                    'selected_prefix_mean': row.get('selected_prefix_mean', 0.0),
                }
    base['source_details'] = source_details
    return base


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
    log(f'train base LoRA rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, base_training = m510.train_model(
        rows,
        args=args,
        dense_dims=dense_dims,
    )
    base_state = m513.trainable_state(model)
    baseline_args = m514.args_for_preset(args, m514.PRESETS['baseline'])
    m513.restore_trainable_state(model, base_state)
    groups = m512.collect_route_groups(targets, args=baseline_args)
    route_training = m514.train_load_balanced_route_phase(
        args=baseline_args,
        groups=groups,
        model=model,
        targets=targets,
        tokenizer=tokenizer,
    )
    units = [
        evaluate_adaptive_route_task(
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
            'adaptive_prefixes': [
                args.adaptive_base_prefix,
                args.adaptive_mid_prefix,
                args.adaptive_high_prefix,
            ],
            'adaptive_presets': args.adaptive_presets,
            'base_prefix': args.base_prefix,
            'model_name': args.model_name,
            'route_doc_limit': args.route_doc_limit,
            'route_prefixes': m511.m506.parse_csv(args.route_prefixes),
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
