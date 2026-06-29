#!/usr/bin/env python3
"""M502 compressed dense-surface retrieval evaluator.

M501 showed that row-wise int8 preserves dense-order and posting geometry on
sampled vectors. M502 runs the direct qrels check: exact dense versus compressed
dense surfaces on materialized retrieval tasks.

This script is read-only. It does not train or modify model weights.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    score_source,
    summarize,
    top_indices,
    write_json,
    zscore,
)
from research_sae_m500_retrieval_aware_pplx_trim import parse_csv
from research_sae_m501_final_surface_compression import (
    quantize_symmetric,
    safe_normalize,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m502-compressed-surface-retrieval')
DEFAULT_TASKS = 'FiQA2018'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate compressed dense surfaces on retrieval qrels.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--blend-alpha', type=float, default=0.10)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--report-name', default='m502_compressed_surface_retrieval.md')
    parser.add_argument('--json-name', default='m502_compressed_surface_retrieval.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m502] {message}', flush=True)


def resolve_task_roots(raw_tasks: str, *, shared_root: Path) -> list[Path]:
    roots = []
    for task in parse_csv(raw_tasks):
        root = shared_root / task
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
        roots.append(root)
    return roots


def dense_fp16(matrix: np.ndarray) -> np.ndarray:
    return safe_normalize(matrix.astype(np.float16).astype(np.float32))


def source_matrix(name: str, matrix: np.ndarray) -> np.ndarray:
    if name == 'exact_dense':
        return safe_normalize(matrix)
    if name == 'dense_fp16_output':
        return dense_fp16(matrix)
    if name == 'row_int8':
        return quantize_symmetric(matrix, qmax=127)
    if name == 'row_int4':
        return quantize_symmetric(matrix, qmax=7)
    raise ValueError(f'unknown dense source: {name}')


def build_rankings(
    *,
    doc_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_ids: Sequence[str],
    query_matrix: np.ndarray,
    query_texts: Sequence[str],
    bm25: Any | None,
    blend_alpha: float,
    source: str,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    doc_t = doc_matrix.T
    for query_index, query_id in enumerate(query_ids):
        dense_scores = query_matrix[int(query_index)] @ doc_t
        if source == 'bm25':
            if bm25 is None:
                raise ValueError('bm25 source requires bm25 index')
            scores = bm25.score_query(query_texts[int(query_index)])
        elif source.endswith('_bm25_zblend'):
            if bm25 is None:
                raise ValueError('blend source requires bm25 index')
            bm25_scores = bm25.score_query(query_texts[int(query_index)])
            scores = zscore(dense_scores) + float(blend_alpha) * zscore(bm25_scores)
        else:
            scores = dense_scores
        top = top_indices(scores, top_k=top_k)
        rankings[str(query_id)] = [
            (str(doc_ids[int(index)]), float(scores[int(index)]))
            for index in top.tolist()
        ]
    return rankings


def overlap_at_100(
    left: dict[str, list[tuple[str, float]]],
    right: dict[str, list[tuple[str, float]]],
) -> float:
    values = []
    for query_id, left_ranking in left.items():
        right_ranking = right.get(query_id, [])
        left_set = {doc_id for doc_id, _score in left_ranking[:100]}
        right_set = {doc_id for doc_id, _score in right_ranking[:100]}
        if left_set or right_set:
            values.append(len(left_set & right_set) / float(max(len(left_set), 1)))
    return round(float(np.mean(values)), 5) if values else 0.0


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'{task}: load rows and qrels')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    if not qrels:
        raise ValueError(f'{task}: no qrels')
    log(f'{task}: build bm25')
    bm25 = build_bm25(documents.texts, k1=args.bm25_k1, b=args.bm25_b)
    dense_sources = [
        'exact_dense',
        'dense_fp16_output',
        'row_int8',
        'row_int4',
    ]
    rankings_by_source: dict[str, dict[str, list[tuple[str, float]]]] = {}
    source_rows = []
    for source in dense_sources:
        log(f'{task}: rank {source}')
        doc_matrix = source_matrix(source, documents.matrix)
        query_matrix = source_matrix(source, queries.matrix)
        rankings = build_rankings(
            doc_ids=documents.ids,
            doc_matrix=doc_matrix,
            query_ids=queries.ids,
            query_matrix=query_matrix,
            query_texts=queries.texts,
            bm25=None,
            blend_alpha=args.blend_alpha,
            source=source,
            top_k=args.top_k,
        )
        rankings_by_source[source] = rankings
        row = score_source(rankings=rankings, qrels=qrels)
        row['source'] = source
        source_rows.append(row)
    log(f'{task}: rank bm25')
    bm25_rankings = build_rankings(
        doc_ids=documents.ids,
        doc_matrix=documents.matrix,
        query_ids=queries.ids,
        query_matrix=queries.matrix,
        query_texts=queries.texts,
        bm25=bm25,
        blend_alpha=args.blend_alpha,
        source='bm25',
        top_k=args.top_k,
    )
    rankings_by_source['bm25'] = bm25_rankings
    bm25_row = score_source(rankings=bm25_rankings, qrels=qrels)
    bm25_row['source'] = 'bm25'
    source_rows.append(bm25_row)
    for source in ['exact_dense', 'row_int8', 'row_int4']:
        blend_name = f'{source}_bm25_zblend'
        log(f'{task}: rank {blend_name}')
        doc_matrix = source_matrix(source, documents.matrix)
        query_matrix = source_matrix(source, queries.matrix)
        rankings = build_rankings(
            doc_ids=documents.ids,
            doc_matrix=doc_matrix,
            query_ids=queries.ids,
            query_matrix=query_matrix,
            query_texts=queries.texts,
            bm25=bm25,
            blend_alpha=args.blend_alpha,
            source=blend_name,
            top_k=args.top_k,
        )
        rankings_by_source[blend_name] = rankings
        row = score_source(rankings=rankings, qrels=qrels)
        row['source'] = blend_name
        source_rows.append(row)
    exact = rankings_by_source['exact_dense']
    for row in source_rows:
        source = str(row['source'])
        row['dense_overlap_at_100'] = overlap_at_100(
            rankings_by_source[source],
            exact,
        )
    return {
        'doc_count': len(documents.ids),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'query_count': len(queries.ids),
        'qrel_queries': len(qrels),
        'source_rows': source_rows,
        'task': task,
    }


def source_main(row: dict[str, Any]) -> float:
    metrics = row.get('metrics', {})
    return float(metrics.get('ndcg_at_10', 0.0))


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M502 Compressed Surface Retrieval',
        '',
        'M502 evaluates compressed dense surfaces with actual qrels.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- TopK: `{payload['config']['top_k']}`",
        f"- BM25 alpha: `{payload['config']['blend_alpha']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | Dense O@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    macro: dict[str, list[dict[str, Any]]] = {}
    for unit in payload['units']:
        for row in unit['source_rows']:
            macro.setdefault(str(row['source']), []).append(row)
    for source, rows in sorted(
        macro.items(),
        key=lambda item: -sum(source_main(row) for row in item[1]) / len(item[1]),
    ):
        metrics = {
            name: float(np.mean([row['metrics'].get(name, 0.0) for row in rows]))
            for name in ['ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20']
        }
        overlap = float(np.mean([row.get('dense_overlap_at_100', 0.0) for row in rows]))
        lines.append(
            f'| `{source}` | {metrics["ndcg_at_10"]:.5f} | '
            f'{metrics["map_at_100"]:.5f} | {metrics["recall_at_100"]:.5f} | '
            f'{metrics["mrr_at_20"]:.5f} | {overlap:.5f} |',
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        (
            '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
            'Dense O@100 |'
        ),
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        rows = sorted(unit['source_rows'], key=lambda row: -source_main(row))
        for row in rows:
            metrics = row['metrics']
            lines.append(
                f"| `{unit['task']}` | `{row['source']}` | "
                f"{metrics.get('ndcg_at_10', 0.0):.5f} | "
                f"{metrics.get('map_at_100', 0.0):.5f} | "
                f"{metrics.get('recall_at_100', 0.0):.5f} | "
                f"{metrics.get('mrr_at_20', 0.0):.5f} | "
                f"{row.get('dense_overlap_at_100', 0.0):.5f} |",
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    tasks = parse_csv(args.tasks)
    units = [run_task(root, args=args) for root in resolve_task_roots(
        args.tasks,
        shared_root=args.shared_root,
    )]
    payload = {
        'config': {
            'blend_alpha': args.blend_alpha,
            'shared_root': str(args.shared_root),
            'tasks': tasks,
            'top_k': args.top_k,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize([]),
        'units': units,
    }
    output_root = args.output_root
    write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    log(f'wrote {output_root / args.json_name}')
    log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
