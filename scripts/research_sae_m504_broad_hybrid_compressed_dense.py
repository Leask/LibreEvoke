#!/usr/bin/env python3
"""M504 broad hybrid validation for compressed dense surfaces.

M503 proved row-wise int8 is dense-equivalent on the 10-task materialized root.
M504 checks whether that equivalence survives BM25 z-blending.

This evaluator is read-only. Dense scoring is batched on GPU when available;
BM25 and hybrid z-blend ranking are streamed per query to avoid storing full
score matrices for all sources.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    score_ranking,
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
from research_sae_m503_broad_compressed_dense import (
    average,
    dense_overlap_at_100,
    metric,
    rank_batches,
    resolve_device,
    resolve_task_roots,
    score_rankings,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m504-broad-hybrid-compressed-dense')
DEFAULT_TASKS = (
    'ArguAna,'
    'CQADupstackGamingRetrieval,'
    'CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,'
    'FEVERHardNegatives,'
    'FiQA2018,'
    'HotpotQAHardNegatives,'
    'SCIDOCS,'
    'TRECCOVID,'
    'Touche2020Retrieval.v3'
)
K_VALUES = (10, 20, 100, 1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run broad hybrid validation for compressed dense surfaces.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--blend-alpha', type=float, default=0.10)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--json-name', default='m504_broad_hybrid_compressed_dense.json')
    parser.add_argument('--report-name', default='m504_broad_hybrid_compressed_dense.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m504] {message}', flush=True)


def source_matrix(name: str, matrix: np.ndarray) -> np.ndarray:
    if name == 'exact_dense':
        return safe_normalize(matrix)
    if name == 'row_int8':
        return quantize_symmetric(matrix, qmax=127)
    if name == 'row_int4':
        return quantize_symmetric(matrix, qmax=7)
    raise ValueError(f'unknown source: {name}')


def rankings_from_indices(
    *,
    doc_ids: Sequence[str],
    rankings: Sequence[np.ndarray],
    query_ids: Sequence[str],
) -> dict[str, list[tuple[str, float]]]:
    output: dict[str, list[tuple[str, float]]] = {}
    for query_id, indices in zip(query_ids, rankings, strict=True):
        output[str(query_id)] = [
            (str(doc_ids[int(index)]), float(len(indices) - rank))
            for rank, index in enumerate(indices.tolist())
        ]
    return output


def bm25_rankings(
    *,
    bm25_scores: Sequence[np.ndarray],
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    top_k: int,
) -> tuple[dict[str, list[tuple[str, float]]], list[np.ndarray]]:
    mapping: dict[str, list[tuple[str, float]]] = {}
    index_rankings: list[np.ndarray] = []
    for query_id, scores in zip(query_ids, bm25_scores, strict=True):
        indices = top_indices(scores, top_k=top_k)
        index_rankings.append(indices)
        mapping[str(query_id)] = [
            (str(doc_ids[int(index)]), float(scores[int(index)]))
            for index in indices.tolist()
        ]
    return mapping, index_rankings


def hybrid_rank_batches(
    *,
    alpha: float,
    bm25_scores: Sequence[np.ndarray],
    doc_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_ids: Sequence[str],
    query_matrix: np.ndarray,
    batch_size: int,
    device: torch.device,
    top_k: int,
) -> tuple[dict[str, list[tuple[str, float]]], list[np.ndarray]]:
    limit = min(int(top_k), int(doc_matrix.shape[0]))
    doc_tensor = torch.from_numpy(doc_matrix.astype(np.float32, copy=False)).to(device)
    doc_t = doc_tensor.T.contiguous()
    mapping: dict[str, list[tuple[str, float]]] = {}
    index_rankings: list[np.ndarray] = []
    for start in range(0, query_matrix.shape[0], batch_size):
        end = min(start + batch_size, query_matrix.shape[0])
        query_batch = torch.from_numpy(
            query_matrix[start:end].astype(np.float32, copy=False),
        ).to(device)
        dense_scores_batch = (query_batch @ doc_t).detach().cpu().numpy()
        del query_batch
        for offset, dense_scores in enumerate(dense_scores_batch):
            query_index = start + offset
            bm25_row = bm25_scores[int(query_index)]
            scores = zscore(dense_scores) + float(alpha) * zscore(bm25_row)
            indices = top_indices(scores, top_k=limit)
            index_rankings.append(indices)
            query_id = str(query_ids[int(query_index)])
            mapping[query_id] = [
                (str(doc_ids[int(index)]), float(scores[int(index)]))
                for index in indices.tolist()
            ]
        del dense_scores_batch
    del doc_t, doc_tensor
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return mapping, index_rankings


def score_mapping(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    rows = []
    for query_id, rels in qrels.items():
        rows.append(
            score_ranking(
                ranking=rankings.get(query_id, []),
                qrels=rels,
                k_values=K_VALUES,
            ),
        )
    names = sorted(rows[0]) if rows else []
    return {
        'metrics': {name: average([row[name] for row in rows]) for name in names},
        'queries': len(rows),
    }


def build_bm25_scores(
    *,
    bm25: Any,
    query_texts: Sequence[str],
) -> list[np.ndarray]:
    scores = []
    for query_text in query_texts:
        scores.append(bm25.score_query(query_text))
    return scores


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    device = resolve_device(args.device)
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
    log(f'{task}: cache bm25 scores')
    bm25_scores = build_bm25_scores(bm25=bm25, query_texts=queries.texts)
    source_rows = []
    exact_indices: list[np.ndarray] | None = None
    exact_mapping: dict[str, list[tuple[str, float]]] | None = None
    index_rankings_by_source: dict[str, list[np.ndarray]] = {}

    for source in ['exact_dense', 'row_int8', 'row_int4']:
        log(f'{task}: rank {source} on {device.type}')
        doc_matrix = source_matrix(source, documents.matrix)
        query_matrix = source_matrix(source, queries.matrix)
        rankings = rank_batches(
            doc_matrix=doc_matrix,
            query_matrix=query_matrix,
            batch_size=args.batch_size,
            device=device,
            top_k=args.top_k,
        )
        mapping = rankings_from_indices(
            doc_ids=documents.ids,
            rankings=rankings,
            query_ids=queries.ids,
        )
        row = score_mapping(rankings=mapping, qrels=qrels)
        if source == 'exact_dense':
            exact_indices = rankings
            exact_mapping = mapping
            overlap = 1.0
        elif exact_indices is not None:
            overlap = dense_overlap_at_100(rankings, exact_indices)
        else:
            overlap = 0.0
        row['dense_overlap_at_100'] = overlap
        row['source'] = source
        source_rows.append(row)
        index_rankings_by_source[source] = rankings
        del doc_matrix, query_matrix, mapping

    log(f'{task}: rank bm25')
    bm25_map, bm25_indices = bm25_rankings(
        bm25_scores=bm25_scores,
        doc_ids=documents.ids,
        query_ids=queries.ids,
        top_k=args.top_k,
    )
    bm25_row = score_mapping(rankings=bm25_map, qrels=qrels)
    bm25_row['dense_overlap_at_100'] = (
        dense_overlap_at_100(bm25_indices, exact_indices)
        if exact_indices is not None else 0.0
    )
    bm25_row['source'] = 'bm25'
    source_rows.append(bm25_row)
    index_rankings_by_source['bm25'] = bm25_indices

    for source in ['exact_dense', 'row_int8', 'row_int4']:
        blend_name = f'{source}_bm25_zblend'
        log(f'{task}: rank {blend_name}')
        doc_matrix = source_matrix(source, documents.matrix)
        query_matrix = source_matrix(source, queries.matrix)
        blend_map, blend_indices = hybrid_rank_batches(
            alpha=args.blend_alpha,
            bm25_scores=bm25_scores,
            doc_ids=documents.ids,
            doc_matrix=doc_matrix,
            query_ids=queries.ids,
            query_matrix=query_matrix,
            batch_size=args.batch_size,
            device=device,
            top_k=args.top_k,
        )
        row = score_mapping(rankings=blend_map, qrels=qrels)
        row['dense_overlap_at_100'] = (
            dense_overlap_at_100(blend_indices, exact_indices)
            if exact_indices is not None else 0.0
        )
        row['hybrid_overlap_at_100'] = (
            dense_overlap_at_100(
                blend_indices,
                index_rankings_by_source.get('exact_dense_bm25_zblend', blend_indices),
            )
            if source != 'exact_dense' else 1.0
        )
        row['source'] = blend_name
        source_rows.append(row)
        index_rankings_by_source[blend_name] = blend_indices
        if source == 'exact_dense':
            exact_mapping = blend_map
        del doc_matrix, query_matrix, blend_map

    if exact_mapping is None:
        raise RuntimeError(f'{task}: missing exact dense rankings')
    return {
        'doc_count': len(documents.ids),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'query_count': len(queries.ids),
        'qrel_queries': len(qrels),
        'source_rows': source_rows,
        'task': task,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M504 Broad Hybrid Compressed Dense Validation',
        '',
        'M504 validates whether row-wise int8 remains equivalent after BM25',
        'z-blending on the 10-task materialized root.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Device: `{payload['config']['device']}`",
        f"- TopK: `{payload['config']['top_k']}`",
        f"- BM25 alpha: `{payload['config']['blend_alpha']}`",
        '',
        '## Macro',
        '',
        (
            '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
            'Dense O@100 | Hybrid O@100 |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    macro: dict[str, list[dict[str, Any]]] = {}
    for unit in payload['units']:
        for row in unit['source_rows']:
            macro.setdefault(str(row['source']), []).append(row)
    for source, rows in sorted(
        macro.items(),
        key=lambda item: -average([metric(row, 'ndcg_at_10') for row in item[1]]),
    ):
        lines.append(
            f"| `{source}` | "
            f"{average([metric(row, 'ndcg_at_10') for row in rows]):.5f} | "
            f"{average([metric(row, 'map_at_100') for row in rows]):.5f} | "
            f"{average([metric(row, 'recall_at_100') for row in rows]):.5f} | "
            f"{average([metric(row, 'mrr_at_20') for row in rows]):.5f} | "
            f"{average([float(row.get('dense_overlap_at_100', 0.0)) for row in rows]):.5f} | "
            f"{average([float(row.get('hybrid_overlap_at_100', 0.0)) for row in rows]):.5f} |",
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        (
            '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
            'Dense O@100 | Hybrid O@100 |'
        ),
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        rows = sorted(
            unit['source_rows'],
            key=lambda row: -metric(row, 'ndcg_at_10'),
        )
        for row in rows:
            lines.append(
                f"| `{unit['task']}` | `{row['source']}` | "
                f"{metric(row, 'ndcg_at_10'):.5f} | "
                f"{metric(row, 'map_at_100'):.5f} | "
                f"{metric(row, 'recall_at_100'):.5f} | "
                f"{metric(row, 'mrr_at_20'):.5f} | "
                f"{float(row.get('dense_overlap_at_100', 0.0)):.5f} | "
                f"{float(row.get('hybrid_overlap_at_100', 0.0)):.5f} |",
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    tasks = parse_csv(args.tasks)
    units = [
        run_task(task_root, args=args)
        for task_root in resolve_task_roots(args.tasks, shared_root=args.shared_root)
    ]
    payload = {
        'config': {
            'batch_size': args.batch_size,
            'blend_alpha': args.blend_alpha,
            'device': str(resolve_device(args.device)),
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
