#!/usr/bin/env python3
"""M520 support-target geometry ablation.

M519 showed that widening the route positives does not fix the PPLX-LoRA
text-to-posting encoder.  M520 moves one level earlier: keep the same LoRA
encoder, route phase, and evaluator, but replace the support target shape.

The tested targets are:

- ``m508_support``: current M508 learned support target;
- ``dense_signed``: direct row-int8 dense coordinates;
- ``structural_coord``: M506 structural rotated coordinates.

No BM25 or qrels are used during training.  Qrels remain evaluation-only in the
M511 route gate.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m511_lora_route_gate as m511
import research_sae_m512_route_fanout_lora as m512
import research_sae_m514_load_balanced_route_lora as m514
from research_sae_m393_mteb_tail_bm25_eval import load_matrix_rows, write_json
from research_sae_m506_pplx_posting_adapter import (
    build_structural_surface,
    safe_normalize,
    split_queries,
    teacher_surface,
)
from research_sae_m506d_adaptive_fanout import args_with_prefix


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m520-support-target-ablation')
DEFAULT_JSON_NAME = 'm520_support_target_ablation.json'
DEFAULT_REPORT_NAME = 'm520_support_target_ablation.md'
TARGET_MODES = ('m508_support', 'dense_signed', 'structural_coord')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--support-target-modes',
        default=','.join(TARGET_MODES),
        help='Comma-separated support target modes.',
    )
    parser.add_argument(
        '--route-load-preset',
        default='baseline',
        help='M514 route phase preset to apply before optional overrides.',
    )
    parser.add_argument(
        '--route-epochs-override',
        type=int,
        default=None,
        help='Override route phase epochs after applying the M514 preset.',
    )
    parser.add_argument(
        '--route-positive-k-override',
        type=int,
        default=None,
        help='Override route positive-k after applying the M514 preset.',
    )
    parser.add_argument(
        '--route-negative-k-override',
        type=int,
        default=None,
        help='Override route negative-k after applying the M514 preset.',
    )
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
    args.support_target_modes = [
        item.strip()
        for item in local_args.support_target_modes.split(',')
        if item.strip()
    ]
    unknown = [item for item in args.support_target_modes if item not in TARGET_MODES]
    if unknown:
        raise ValueError(f'unknown support target modes: {unknown}')
    if local_args.route_load_preset not in m514.PRESETS:
        raise ValueError(f'unknown route load preset: {local_args.route_load_preset}')
    args.route_load_preset = local_args.route_load_preset
    args.route_epochs_override = local_args.route_epochs_override
    args.route_positive_k_override = local_args.route_positive_k_override
    args.route_negative_k_override = local_args.route_negative_k_override
    return args


def log(message: str) -> None:
    print(f'[m520] {message}', flush=True)


def load_teacher_rows(
    task_name: str,
    task_root: Path,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = safe_normalize(documents.matrix)
    materialized_queries = safe_normalize(queries.matrix)
    teacher_docs = teacher_surface(args.teacher_surface, materialized_docs)
    teacher_queries = teacher_surface(args.teacher_surface, materialized_queries)
    train_queries, _eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task_name),
    )
    return {
        'documents': documents,
        'queries': queries,
        'teacher_docs': teacher_docs.astype(np.float32, copy=False),
        'teacher_queries': teacher_queries.astype(np.float32, copy=False),
        'train_queries': train_queries,
    }


def build_dense_signed_targets(
    task_name: str,
    task_root: Path,
    task_index: int,
    *,
    args: argparse.Namespace,
) -> m509.DirectTaskTargets:
    rows = load_teacher_rows(task_name, task_root, args=args)
    return m509.DirectTaskTargets(
        doc_dense=rows['teacher_docs'],
        doc_support=rows['teacher_docs'],
        doc_texts=rows['documents'].texts,
        name=task_name,
        query_dense=rows['teacher_queries'],
        query_support=rows['teacher_queries'],
        query_texts=rows['queries'].texts,
        training={
            'mode': 'dense_signed',
            'task_index': task_index,
            'target': 'teacher_surface_coordinates',
            'teacher_surface': args.teacher_surface,
        },
    )


def build_structural_coord_targets(
    task_name: str,
    task_root: Path,
    task_index: int,
    *,
    args: argparse.Namespace,
) -> m509.DirectTaskTargets:
    rows = load_teacher_rows(task_name, task_root, args=args)
    structural = build_structural_surface(
        doc_matrix=rows['teacher_docs'],
        query_matrix=rows['teacher_queries'],
        train_queries=rows['train_queries'],
        task=task_name,
        args=args_with_prefix(args, args.base_prefix),
    )
    return m509.DirectTaskTargets(
        doc_dense=rows['teacher_docs'],
        doc_support=structural.doc_coord.astype(np.float32, copy=False),
        doc_texts=rows['documents'].texts,
        name=task_name,
        query_dense=rows['teacher_queries'],
        query_support=structural.query_coord.astype(np.float32, copy=False),
        query_texts=rows['queries'].texts,
        training={
            'base_prefix': args.base_prefix,
            'mode': 'structural_coord',
            'task_index': task_index,
            'target': 'm506_structural_rotated_coordinates',
            'teacher_surface': args.teacher_surface,
        },
    )


def build_targets_for_mode(
    task_roots: Sequence[tuple[str, Path]],
    *,
    args: argparse.Namespace,
    mode: str,
) -> list[m509.DirectTaskTargets]:
    targets: list[m509.DirectTaskTargets] = []
    for index, (task, root) in enumerate(task_roots):
        log(f'{mode}: build target {task}')
        if mode == 'm508_support':
            target = m509.build_direct_targets(task, root, index, args=args)
            targets.append(dataclasses.replace(
                target,
                training={
                    **target.training,
                    'mode': mode,
                    'target': 'm508_learned_support_head',
                },
            ))
        elif mode == 'dense_signed':
            targets.append(build_dense_signed_targets(
                task,
                root,
                index,
                args=args,
            ))
        elif mode == 'structural_coord':
            targets.append(build_structural_coord_targets(
                task,
                root,
                index,
                args=args,
            ))
        else:
            raise ValueError(f'unknown mode: {mode}')
    return targets


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get('metrics', {}).get(name, 0.0))


def mode_best_row(mode_payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    candidates = [
        (source, row)
        for source, row in mode_payload['summary']['source_macro'].items()
        if source.startswith('m511_lora_support')
    ]
    if not candidates:
        return '', {}
    return max(
        candidates,
        key=lambda item: (
            float(item[1].get('ndcg_at_10', 0.0)),
            float(item[1].get('recall_at_100', 0.0)),
        ),
    )


def run_mode(
    *,
    args: argparse.Namespace,
    mode: str,
    task_roots: Sequence[tuple[str, Path]],
) -> dict[str, Any]:
    started = time.perf_counter()
    targets = build_targets_for_mode(task_roots, args=args, mode=mode)
    rows = m509.build_training_rows(targets, args=args)
    if not rows:
        raise ValueError(f'{mode}: no training rows collected')
    dense_dims = int(targets[0].doc_dense.shape[1])
    log(f'{mode}: train base LoRA rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, base_training = m510.train_model(
        rows,
        args=args,
        dense_dims=dense_dims,
    )
    scoped = m514.args_for_preset(args, m514.PRESETS[args.route_load_preset])
    if args.route_epochs_override is not None:
        scoped.route_train_epochs = args.route_epochs_override
    if args.route_positive_k_override is not None:
        scoped.route_positive_k = args.route_positive_k_override
    if args.route_negative_k_override is not None:
        scoped.route_negative_k = args.route_negative_k_override
    groups = m512.collect_route_groups(targets, args=scoped)
    route_training = m514.train_load_balanced_route_phase(
        args=scoped,
        groups=groups,
        model=model,
        targets=targets,
        tokenizer=tokenizer,
    )
    units = [
        m511.evaluate_route_task(
            task,
            root,
            task_index=index,
            target=targets[index],
            model=model,
            tokenizer=tokenizer,
            args=scoped,
        )
        for index, (task, root) in enumerate(task_roots)
    ]
    return {
        'base_training': base_training,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'mode': mode,
        'route_training': route_training,
        'summary': m511.summarize_payload(units),
        'target_training': [target.training for target in targets],
        'units': units,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M520 Support Target Ablation',
        '',
        'M520 keeps the same PPLX-LoRA encoder, M514 baseline route phase,',
        'and M511 route evaluator, but swaps the support target shape.  This',
        'tests whether recent failures are caused by route tuning or by the',
        'first-stage text-to-support target itself.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Modes: `{', '.join(payload['config']['support_target_modes'])}`",
        f"- Model revision: `{payload['config']['model_revision']}`",
        f"- Fix Mistral regex: `{payload['config']['fix_mistral_regex']}`",
        f"- Route prefixes: `{payload['config']['route_prefixes']}`",
        f"- Route doc limit: `{payload['config']['route_doc_limit']}`",
        f"- Route load preset: `{payload['config']['route_load_preset']}`",
        f"- Route epochs override: "
        f"`{payload['config']['route_epochs_override']}`",
        f"- Route positive-k override: "
        f"`{payload['config']['route_positive_k_override']}`",
        f"- Route negative-k override: "
        f"`{payload['config']['route_negative_k_override']}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        '',
        '## Best Learned Route Per Target',
        '',
        '| Target Mode | Best Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for mode_payload in payload['modes']:
        source, row = mode_best_row(mode_payload)
        if not source:
            continue
        lines.append(
            f"| `{mode_payload['mode']}` | `{source}` | "
            f"{float(row['ndcg_at_10']):.5f} | "
            f"{float(row['recall_at_100']):.5f} | "
            f"{float(row['mrr_at_20']):.5f} | "
            f"{float(row['map_at_100']):.5f} | "
            f"{float(row['candidate_recall_at_100']):.5f} | "
            f"{float(row['touched_ratio']):.5f} |",
        )
    lines.extend([
        '',
        '## Full Learned Route Matrix',
        '',
        '| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for mode_payload in payload['modes']:
        for source, row in sorted(mode_payload['summary']['source_macro'].items()):
            if not source.startswith('m511_lora_support'):
                continue
            lines.append(
                f"| `{mode_payload['mode']}` | `{source}` | "
                f"{float(row['ndcg_at_10']):.5f} | "
                f"{float(row['recall_at_100']):.5f} | "
                f"{float(row['mrr_at_20']):.5f} | "
                f"{float(row['map_at_100']):.5f} | "
                f"{float(row['candidate_recall_at_100']):.5f} | "
                f"{float(row['touched_ratio']):.5f} |",
            )
    lines.extend([
        '',
        '## Dense And Structural References',
        '',
        '| Target Mode | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for mode_payload in payload['modes']:
        for source, row in sorted(mode_payload['summary']['source_macro'].items()):
            if source.startswith('m511_lora_support'):
                continue
            lines.append(
                f"| `{mode_payload['mode']}` | `{source}` | "
                f"{float(row['ndcg_at_10']):.5f} | "
                f"{float(row['recall_at_100']):.5f} | "
                f"{float(row['mrr_at_20']):.5f} | "
                f"{float(row['map_at_100']):.5f} | "
                f"{float(row['candidate_recall_at_100']):.5f} | "
                f"{float(row['touched_ratio']):.5f} |",
            )
    lines.extend([
        '',
        '## Training Trace',
        '',
        '| Target Mode | Base Loss | Route Loss | Route Groups | Seconds |',
        '| --- | --- | --- | ---: | ---: |',
    ])
    for mode_payload in payload['modes']:
        lines.append(
            f"| `{mode_payload['mode']}` | "
            f"`{mode_payload['base_training'].get('loss_trace', [])}` | "
            f"`{mode_payload['route_training'].get('loss_trace', [])}` | "
            f"{int(mode_payload['route_training'].get('groups', 0))} | "
            f"{float(mode_payload['elapsed_seconds']):.1f} |",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m509.m508.resolve_task_roots(
        args.tasks,
        shared_root=args.shared_root,
    )
    modes = [
        run_mode(args=args, mode=mode, task_roots=task_roots)
        for mode in args.support_target_modes
    ]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'fix_mistral_regex': args.fix_mistral_regex,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'route_doc_limit': args.route_doc_limit,
            'route_epochs_override': args.route_epochs_override,
            'route_load_preset': args.route_load_preset,
            'route_negative_k_override': args.route_negative_k_override,
            'route_positive_k_override': args.route_positive_k_override,
            'route_prefixes': m511.m506.parse_csv(args.route_prefixes),
            'route_teacher_docs_per_query': args.route_teacher_docs_per_query,
            'shared_root': str(args.shared_root),
            'support_target_modes': args.support_target_modes,
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'modes': modes,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print({
        mode_payload['mode']: mode_best_row(mode_payload)
        for mode_payload in modes
    })
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
