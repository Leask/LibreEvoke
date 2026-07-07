#!/usr/bin/env python3
"""Evaluate an M635 output compiler on materialized smoke tasks.

This is the missing retrieval smoke between teacher-fit and shared15/native
replay.  It evaluates generated compiler outputs directly, not a frozen-row
reranker and not a BM25 fusion.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    load_qrels,
    score_ranking,
    write_json,
)
from research_sae_m526_corpus_posting_teacher_fit import (  # noqa: E402
    m549_tail768_support_target,
)
from research_sae_m549u_official_root_compiler import (  # noqa: E402
    build_compiler,
    project_matrix,
)


DEFAULT_CHECKPOINT = Path(
    'runs/ii42-m635-p1p9-unified-output-compiler-v1/'
    'm635_p1p9_output_compiler_smoke_seed6351/'
    'm635_p1p9_output_compiler_smoke_seed6351.compiler.pt',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m635_p1p9_retrieval_smoke_v1')
DEFAULT_TASKS = 'FiQA2018,SCIDOCS,TRECCOVID,ArguAna'
K_VALUES = (10, 20, 100, 1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate M635 generated compiler outputs on smoke tasks.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--max-queries-per-task', type=int, default=0)
    parser.add_argument('--dense-anchor-alphas', default='0.01,0.025,0.05,0.10')
    parser.add_argument('--seed', type=int, default=6352)
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(',') if item.strip()]


def alpha_suffix(alpha: float) -> str:
    return f'a{int(round(alpha * 1000)):04d}'


def load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = torch.load(path, map_location='cpu')
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected checkpoint dict')
    return data


def compiler_args(config: dict[str, Any]) -> argparse.Namespace:
    return argparse.Namespace(
        active_bucket_count=int(config.get('active_bucket_count', 8)),
        active_dims=int(config.get('active_dims', 128)),
        active_lock_margin=float(config.get('active_lock_margin', 1.0e-8)),
        bucket_scale_limit=float(config.get('bucket_scale_limit', 0.2)),
        compiler_mode=str(config.get('compiler_mode', 'active_locked_tail_power')),
        delta_hidden_dims=int(config.get('delta_hidden_dims', 0)),
        delta_scale=float(config.get('delta_scale', 0.1)),
        dropout=float(config.get('dropout', 0.0)),
        init_gamma=float(config.get('init_gamma', 1.0)),
        learn_gamma=bool(config.get('learn_gamma', True)),
        tail_identity_dims=int(config.get('tail_identity_dims', 768)),
    )


def top_indices(scores: np.ndarray, *, top_k: int) -> np.ndarray:
    if len(scores) <= top_k:
        candidates = np.arange(len(scores), dtype=np.int64)
    else:
        candidates = np.argpartition(-scores, top_k - 1)[:top_k]
    ordered = candidates[np.argsort(-scores[candidates], kind='mergesort')]
    return ordered.astype(np.int64, copy=False)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms <= 0.0] = 1.0
    return (matrix / norms).astype(np.float32, copy=False)


def make_ranking(
    *,
    doc_ids: Sequence[str],
    order: np.ndarray,
    scores: np.ndarray,
) -> list[tuple[str, float]]:
    return [(doc_ids[int(index)], float(scores[int(index)])) for index in order]


def dense_overlap(left: np.ndarray, right: np.ndarray, *, k: int = 100) -> float:
    if len(left) == 0 or len(right) == 0:
        return 0.0
    return len(set(left[:k].tolist()) & set(right[:k].tolist())) / float(k)


def source_metrics(query_scores: list[dict[str, float]]) -> dict[str, float]:
    if not query_scores:
        return {
            'candidate_upper_bound': 0.0,
            'dense_overlap_at_100': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'query_count': 0,
            'recall_at_100': 0.0,
        }
    return {
        'candidate_upper_bound': float(np.mean([
            row['recall_at_1000'] for row in query_scores
        ])),
        'dense_overlap_at_100': float(np.mean([
            row.get('dense_overlap_at_100', 1.0) for row in query_scores
        ])),
        'map_at_100': float(np.mean([row['map_at_100'] for row in query_scores])),
        'mrr_at_20': float(np.mean([row['mrr_at_20'] for row in query_scores])),
        'ndcg_at_10': float(np.mean([row['ndcg_at_10'] for row in query_scores])),
        'query_count': len(query_scores),
        'recall_at_100': float(np.mean([
            row['recall_at_100'] for row in query_scores
        ])),
    }


def evaluate_task(
    *,
    args: argparse.Namespace,
    checkpoint: dict[str, Any],
    task: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    started = time.perf_counter()
    task_root = args.shared_root / task
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        doc_ids=set(documents.ids),
        query_ids=set(queries.ids),
    )
    query_indices = list(range(len(queries.ids)))
    if args.max_queries_per_task > 0:
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task))
        selected = rng.choice(
            np.asarray(query_indices, dtype=np.int64),
            size=min(args.max_queries_per_task, len(query_indices)),
            replace=False,
        )
        query_indices = sorted(int(index) for index in selected.tolist())

    config = dict(checkpoint.get('config', {}))
    compiler = build_compiler(compiler_args(config), documents.matrix.shape[1])
    compiler.load_state_dict(checkpoint['state_dict'])
    device = torch.device(args.device)
    compiler.to(device)

    doc_compiled = project_matrix(
        compiler,
        documents.matrix,
        batch_size=args.project_batch_size,
        device=device,
    )
    query_compiled = project_matrix(
        compiler,
        queries.matrix,
        batch_size=args.project_batch_size,
        device=device,
    )
    doc_m549 = m549_tail768_support_target(documents.matrix)
    query_m549 = m549_tail768_support_target(queries.matrix)
    source_vectors: dict[str, tuple[np.ndarray, np.ndarray]] = {
        'dense_root': (documents.matrix, queries.matrix),
        'm549_target': (doc_m549, query_m549),
        'm635_compiler': (doc_compiled, query_compiled),
    }
    for alpha in parse_float_csv(args.dense_anchor_alphas):
        if alpha <= 0.0 or alpha >= 1.0:
            raise ValueError('--dense-anchor-alphas must be in (0, 1)')
        source = f'm635_compiler_dense_anchor_{alpha_suffix(alpha)}'
        source_vectors[source] = (
            l2_normalize((1.0 - alpha) * doc_compiled + alpha * documents.matrix),
            l2_normalize((1.0 - alpha) * query_compiled + alpha * queries.matrix),
        )

    source_scores: dict[str, list[dict[str, float]]] = {
        source: [] for source in source_vectors
    }
    query_rows: list[dict[str, Any]] = []
    for query_index in query_indices:
        query_id = queries.ids[query_index]
        if query_id not in qrels:
            continue
        dense_scores = documents.matrix @ queries.matrix[query_index]
        dense_order = top_indices(dense_scores, top_k=args.top_k)
        for source, (doc_matrix, query_matrix) in source_vectors.items():
            query_vector = query_matrix[query_index]
            scores = doc_matrix @ query_vector
            order = top_indices(scores, top_k=args.top_k)
            ranking = make_ranking(
                doc_ids=documents.ids,
                order=order,
                scores=scores,
            )
            metrics = score_ranking(
                ranking=ranking,
                qrels=qrels[query_id],
                k_values=K_VALUES,
            )
            metrics['dense_overlap_at_100'] = (
                1.0 if source == 'dense_root'
                else dense_overlap(order, dense_order, k=100)
            )
            source_scores[source].append(metrics)
            query_rows.append({
                'candidate_upper_bound': metrics['recall_at_1000'],
                'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                'map_at_100': metrics['map_at_100'],
                'mrr_at_20': metrics['mrr_at_20'],
                'ndcg_at_10': metrics['ndcg_at_10'],
                'query_id': query_id,
                'recall_at_100': metrics['recall_at_100'],
                'source': source,
                'task': task,
            })

    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'metrics': {
            source: source_metrics(rows)
            for source, rows in source_scores.items()
        },
        'qrel_queries': len(qrels),
        'scored_queries': {
            source: len(rows) for source, rows in source_scores.items()
        },
        'task': task,
    }, query_rows


def macro(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    by_source: dict[str, list[dict[str, float]]] = {}
    for row in rows:
        for source, metrics in row['metrics'].items():
            by_source.setdefault(source, []).append(metrics)
    output = {}
    for source, source_rows in by_source.items():
        output[source] = {
            'candidate_upper_bound': float(np.mean([
                row['candidate_upper_bound'] for row in source_rows
            ])),
            'dataset_count': len(source_rows),
            'dense_overlap_at_100': float(np.mean([
                row['dense_overlap_at_100'] for row in source_rows
            ])),
            'map_at_100': float(np.mean([row['map_at_100'] for row in source_rows])),
            'mrr_at_20': float(np.mean([row['mrr_at_20'] for row in source_rows])),
            'ndcg_at_10': float(np.mean([row['ndcg_at_10'] for row in source_rows])),
            'query_count': int(sum(row['query_count'] for row in source_rows)),
            'recall_at_100': float(np.mean([
                row['recall_at_100'] for row in source_rows
            ])),
        }
    return output


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M635 / P1.9 Retrieval Smoke Matrix',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        payload['decision']['reason'],
        '',
        '## Macro',
        '',
        '| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in payload['macro'].items():
        lines.append(
            f"| `{source}` | {row['candidate_upper_bound']:.6f} | "
            f"{row['dense_overlap_at_100']:.6f} | "
            f"{row['ndcg_at_10']:.6f} | {row['map_at_100']:.6f} | "
            f"{row['recall_at_100']:.6f} | {row['mrr_at_20']:.6f} |"
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        '| Task | Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for task_row in payload['rows']:
        for source, row in task_row['metrics'].items():
            lines.append(
                f"| `{task_row['task']}` | `{source}` | "
                f"{row['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['ndcg_at_10']:.6f} | {row['map_at_100']:.6f} | "
                f"{row['recall_at_100']:.6f} | {row['mrr_at_20']:.6f} |"
            )
    lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def decide(payload: dict[str, Any]) -> dict[str, str]:
    dense = payload['macro'].get('dense_root', {})
    generated = {
        source: metrics for source, metrics in payload['macro'].items()
        if source.startswith('m635_compiler')
    }
    if not generated:
        return {
            'reason': 'No M635 compiler metrics were produced.',
            'status': 'retrieval_smoke_failed',
        }
    best_source, compiler = max(
        generated.items(),
        key=lambda item: (
            item[1].get('recall_at_100', 0.0),
            item[1].get('map_at_100', 0.0),
            item[1].get('ndcg_at_10', 0.0),
        ),
    )
    if compiler.get('dense_overlap_at_100', 0.0) < 0.99:
        return {
            'best_source': best_source,
            'reason': (
                f'{best_source} dense overlap@100 fell below the 0.99 smoke '
                'floor.'
            ),
            'status': 'dense_overlap_guard_failed',
        }
    if compiler.get('recall_at_100', 0.0) + 1.0e-12 < dense.get('recall_at_100', 0.0):
        return {
            'best_source': best_source,
            'reason': f'{best_source} Recall@100 is below dense-root smoke recall.',
            'status': 'recall_guard_failed',
        }
    return {
        'best_source': best_source,
        'reason': f'{best_source} preserves dense retrieval smoke within the gate.',
        'status': 'retrieval_smoke_passed',
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = load_checkpoint(args.checkpoint)
    rows = []
    query_rows = []
    for task in parse_csv(args.tasks):
        task_row, task_query_rows = evaluate_task(
            args=args,
            checkpoint=checkpoint,
            task=task,
        )
        rows.append(task_row)
        query_rows.extend(task_query_rows)
    payload = {
        'checkpoint': str(args.checkpoint),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'macro': macro(rows),
        'rows': rows,
        'schema': 'm635_retrieval_smoke_v1',
        'shared_root': str(args.shared_root),
        'tasks': parse_csv(args.tasks),
    }
    payload['decision'] = decide(payload)
    args.output_root.mkdir(parents=True, exist_ok=True)
    json_path = args.output_root / 'm635_retrieval_smoke_matrix.json'
    report_path = args.output_root / 'm635_retrieval_smoke_matrix.md'
    rows_path = args.output_root / 'm635_retrieval_smoke_eval_rows.jsonl'
    write_json(json_path, payload)
    render_markdown(report_path, payload)
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    return payload


def main() -> int:
    run(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
