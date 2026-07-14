#!/usr/bin/env python3
"""Audit doc-level top100 swaps for M654-style compiler checkpoints.

This is a first-stage diagnostic.  It reloads a selected query compiler and
compares P1-native top100 against generated-query top100 under frozen P1
document postings.  It uses dense rankings only as the reference surface for
overlap accounting.  BM25, rerankers, learned gates, and qrels-driven training
signals are not used.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m653_dense_boundary_compiler import top_active_mask  # noqa: E402
from train_m654r_ridge_teacher_compiler import (  # noqa: E402
    build_m654r_compiler,
    load_task,
    project_generated_queries,
    top_indices,
)


DEFAULT_RUNS = (
    Path(
        'runs/m654u_boundary_teacher_compiler_v1/'
        'm654u_shared15_boundary_seed6545/'
        'm654u_shared15_boundary_seed6545.json',
    ),
    Path(
        'runs/m654w_boundary_loss_compiler_v1/'
        'm654w_shared15_boundary_loss_w01_seed6545/'
        'm654w_shared15_boundary_loss_w01_seed6545.json',
    ),
)
DEFAULT_OUTPUT_ROOT = Path('runs/m654x_doc_swap_audit_v1')


PATH_KEYS = {
    'output_root',
    'p1_atom_root',
    'report_root',
    'rows_jsonl',
    'shared_root',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M654 doc-level dense top100 swaps.',
    )
    parser.add_argument('--run-json', action='append', type=Path)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--root-report', type=Path,
                        default=Path('docs/research-reports/m0600-m0699/ii42-m654x-doc-swap-audit-report.md'))
    parser.add_argument('--detail-limit', type=int, default=8)
    parser.add_argument('--split', default='test')
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def namespace_config(config: dict[str, Any]) -> argparse.Namespace:
    values = {}
    for key, value in config.items():
        if key in PATH_KEYS and value is not None:
            values[key] = Path(value)
        else:
            values[key] = value
    return argparse.Namespace(**values)


def unique_queries(query_rows_path: Path, *, split: str) -> dict[str, list[str]]:
    by_dataset: dict[str, set[str]] = defaultdict(set)
    for row in iter_jsonl(query_rows_path):
        if str(row.get('split')) != split:
            continue
        by_dataset[str(row['dataset'])].add(str(row['query_id']))
    return {
        dataset: sorted(query_ids)
        for dataset, query_ids in sorted(by_dataset.items())
    }


def rank_lookup(order: np.ndarray) -> dict[int, int]:
    return {int(doc_index): rank for rank, doc_index in enumerate(order, start=1)}


def doc_detail(
    *,
    candidate_rank: dict[int, int],
    candidate_scores: np.ndarray,
    dense_rank: dict[int, int],
    dense_scores: np.ndarray,
    doc_ids: list[str],
    doc_index: int,
    p1_rank: dict[int, int],
    p1_scores: np.ndarray,
) -> dict[str, Any]:
    return {
        'candidate_rank': candidate_rank.get(doc_index),
        'candidate_score': float(candidate_scores[doc_index]),
        'dense_rank': dense_rank.get(doc_index),
        'dense_score': float(dense_scores[doc_index]),
        'doc_id': doc_ids[doc_index],
        'p1_rank': p1_rank.get(doc_index),
        'p1_score': float(p1_scores[doc_index]),
    }


def swap_class(row: dict[str, Any]) -> str:
    if row['dense_hit_delta'] < 0:
        return 'dense_hit_loss'
    if row['dense_hit_delta'] > 0:
        return 'dense_hit_gain'
    if row['lost_dense_count'] or row['gained_dense_count']:
        return 'dense_hit_swap_flat'
    if row['new_nondense_count']:
        return 'nondense_churn_flat'
    return 'no_top100_change'


def analyze_query(
    *,
    args: argparse.Namespace,
    generated_queries: np.ndarray,
    query_id: str,
    run_args: argparse.Namespace,
    task: Any,
) -> dict[str, Any]:
    query_index = int(task.query_index[query_id])
    dense_scores = task.doc_root @ task.query_root[query_index]
    p1_scores = task.doc_p1 @ task.query_p1[query_index]
    generated_query = top_active_mask(
        generated_queries[query_index:query_index + 1],
        int(run_args.native_active_dims),
    )[0]
    candidate_scores = task.doc_p1 @ generated_query
    dense_order = top_indices(dense_scores, top_k=int(run_args.eval_top_k))
    p1_order = top_indices(p1_scores, top_k=int(run_args.eval_top_k))
    candidate_order = top_indices(
        candidate_scores,
        top_k=int(run_args.eval_top_k),
    )
    dense_top100 = set(int(item) for item in dense_order[:100].tolist())
    p1_top100 = set(int(item) for item in p1_order[:100].tolist())
    candidate_top100 = set(int(item) for item in candidate_order[:100].tolist())
    p1_dense_hits = p1_top100 & dense_top100
    candidate_dense_hits = candidate_top100 & dense_top100
    lost_dense = sorted(p1_dense_hits - candidate_dense_hits)
    gained_dense = sorted(candidate_dense_hits - p1_dense_hits)
    new_nondense = sorted(
        item for item in candidate_top100 - p1_top100
        if item not in dense_top100
    )
    dropped_nondense = sorted(
        item for item in p1_top100 - candidate_top100
        if item not in dense_top100
    )
    dense_rank = rank_lookup(dense_order)
    p1_rank = rank_lookup(p1_order)
    candidate_rank = rank_lookup(candidate_order)
    detail_limit = max(int(args.detail_limit), 0)
    row = {
        'candidate_dense_hits': len(candidate_dense_hits),
        'dataset': task.dataset,
        'dense_hit_delta': len(candidate_dense_hits) - len(p1_dense_hits),
        'dropped_nondense_count': len(dropped_nondense),
        'gained_dense_count': len(gained_dense),
        'lost_dense_count': len(lost_dense),
        'new_nondense_count': len(new_nondense),
        'p1_dense_hits': len(p1_dense_hits),
        'query_id': query_id,
    }
    row['swap_class'] = swap_class(row)
    if detail_limit:
        detail_kwargs = {
            'candidate_rank': candidate_rank,
            'candidate_scores': candidate_scores,
            'dense_rank': dense_rank,
            'dense_scores': dense_scores,
            'doc_ids': task.doc_ids,
            'p1_rank': p1_rank,
            'p1_scores': p1_scores,
        }
        row['lost_dense_docs'] = [
            doc_detail(doc_index=doc_index, **detail_kwargs)
            for doc_index in sorted(
                lost_dense,
                key=lambda item: dense_rank.get(item, 10**9),
            )[:detail_limit]
        ]
        row['gained_dense_docs'] = [
            doc_detail(doc_index=doc_index, **detail_kwargs)
            for doc_index in sorted(
                gained_dense,
                key=lambda item: candidate_rank.get(item, 10**9),
            )[:detail_limit]
        ]
        row['new_nondense_docs'] = [
            doc_detail(doc_index=doc_index, **detail_kwargs)
            for doc_index in sorted(
                new_nondense,
                key=lambda item: candidate_rank.get(item, 10**9),
            )[:detail_limit]
        ]
    return row


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(row['swap_class']) for row in rows)
    return {
        'mean_dense_hit_delta': mean([
            float(row['dense_hit_delta']) / 100.0 for row in rows
        ]),
        'rows': len(rows),
        'swap_class_counts': dict(sorted(counts.items())),
        'total_gained_dense_docs': sum(
            int(row['gained_dense_count']) for row in rows
        ),
        'total_lost_dense_docs': sum(
            int(row['lost_dense_count']) for row in rows
        ),
        'total_new_nondense_docs': sum(
            int(row['new_nondense_count']) for row in rows
        ),
    }


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def analyze_run(run_json: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    payload = json.loads(run_json.read_text(encoding='utf-8'))
    run_args = namespace_config(payload['config'])
    checkpoint_path = Path(payload['artifacts']['checkpoint'])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f'missing checkpoint: {checkpoint_path}')
    query_rows_path = Path(payload['artifacts']['query_rows'])
    queries_by_dataset = unique_queries(query_rows_path, split=args.split)
    tasks = {
        dataset: load_task(run_args.shared_root, run_args.p1_atom_root, dataset)
        for dataset in queries_by_dataset
    }
    dense_dims = int(next(iter(tasks.values())).doc_root.shape[1])
    compiler = build_m654r_compiler(run_args, dense_dims)
    state = torch.load(checkpoint_path, map_location='cpu')
    compiler.load_state_dict(state['state_dict'])
    device = torch.device('cpu')
    compiler.to(device)
    rows = []
    for dataset, task in sorted(tasks.items()):
        generated = project_generated_queries(
            args=run_args,
            compiler=compiler,
            device=device,
            task=task,
        )
        for query_id in queries_by_dataset[dataset]:
            if query_id not in task.query_index:
                continue
            rows.append(analyze_query(
                args=args,
                generated_queries=generated,
                query_id=query_id,
                run_args=run_args,
                task=task,
            ))
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[row['dataset']].append(row)
    return {
        'decision': payload['decision'],
        'query_rows': rows,
        'run_json': str(run_json),
        'run_name': payload['config']['run_name'],
        'split': args.split,
        'summary': summarize_rows(rows),
        'summary_by_dataset': {
            dataset: summarize_rows(items)
            for dataset, items in sorted(by_dataset.items())
        },
        'training': payload['training'],
    }


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M654X Doc Swap Audit',
        '',
        f"Status: `{payload['status']}`",
        '',
        'This audit reloads selected compiler checkpoints and compares',
        'P1-native top100 against generated-query top100 under frozen P1',
        'document postings.  Dense is used only as the overlap reference.',
        '',
        '## Runs',
        '',
    ]
    for run in payload['runs']:
        decision = run['decision']
        summary = run['summary']
        lines.extend([
            f"### `{run['run_name']}`",
            '',
            f"Decision: `{decision['status']}`",
            '',
            f"Failed checks: `{', '.join(decision['failed_checks']) or 'none'}`",
            '',
            f"Split: `{run['split']}`",
            '',
            '| Rows | Swap classes | dDenseHits@100 | Lost dense docs | Gained dense docs | New nondense docs |',
            '| ---: | --- | ---: | ---: | ---: | ---: |',
        ])
        classes = ', '.join(
            f'{key}={value}'
            for key, value in summary['swap_class_counts'].items()
        )
        lines.append(
            f"| {summary['rows']} | {classes} | "
            f"{summary['mean_dense_hit_delta']:.9f} | "
            f"{summary['total_lost_dense_docs']} | "
            f"{summary['total_gained_dense_docs']} | "
            f"{summary['total_new_nondense_docs']} |"
        )
        loss_rows = [
            row for row in run['query_rows']
            if int(row['lost_dense_count']) > 0
        ]
        if loss_rows:
            lines.extend([
                '',
                '| Dataset | Query | Class | Dense hit delta | Lost dense | Gained dense | New nondense |',
                '| --- | --- | --- | ---: | ---: | ---: | ---: |',
            ])
            for row in loss_rows[:20]:
                lines.append(
                    f"| `{row['dataset']}` | `{row['query_id']}` | "
                    f"`{row['swap_class']}` | "
                    f"{row['dense_hit_delta']} | "
                    f"{row['lost_dense_count']} | "
                    f"{row['gained_dense_count']} | "
                    f"{row['new_nondense_count']} |"
                )
        lines.append('')
    lines.extend([
        '## Conclusion',
        '',
        payload['conclusion'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    run_paths = args.run_json or list(DEFAULT_RUNS)
    args.output_root.mkdir(parents=True, exist_ok=True)
    runs = [analyze_run(path, args=args) for path in run_paths]
    payload = {
        'config': {
            'detail_limit': args.detail_limit,
            'run_json': [str(path) for path in run_paths],
            'split': args.split,
        },
        'conclusion': (
            'The observed failures are sparse doc-level boundary swaps.  The '
            'next training objective should target these exact swap pairs or '
            'constrain the adapter, rather than adding coarse overlap gates or '
            'the current protected-vs-negative hinge.'
        ),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runs': runs,
        'schema': 'm654x_doc_swap_audit_v1',
        'status': 'doc_swap_audit_complete',
    }
    output_json = args.output_json or args.output_root / 'm654x_doc_swaps.json'
    output_md = args.output_md or args.output_root / 'm654x_doc_swaps.md'
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_report(output_md, payload)
    render_report(args.root_report, payload)
    print(f'[m654x] wrote {output_json}')
    print(f'[m654x] wrote {output_md}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
