#!/usr/bin/env python3
"""M503 broad compressed-dense validation.

M502 confirmed that row-wise int8 is dense-equivalent on FiQA qrels. M503
extends the check across all visible materialized retrieval tasks without BM25.

The evaluator is GPU-batched when CUDA is available, but it is still read-only:
it only loads materialized dense embeddings and qrels.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    load_qrels,
    score_ranking,
    summarize,
    write_json,
)
from research_sae_m500_retrieval_aware_pplx_trim import parse_csv
from research_sae_m501_final_surface_compression import (
    quantize_symmetric,
    safe_normalize,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m503-broad-compressed-dense')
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
        description='Run broad qrels validation for compressed dense surfaces.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--sources', default='exact_dense,dense_fp16_output,row_int8,row_int4')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--json-name', default='m503_broad_compressed_dense.json')
    parser.add_argument('--report-name', default='m503_broad_compressed_dense.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m503] {message}', flush=True)


def resolve_device(raw: str) -> torch.device:
    if raw == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def resolve_task_roots(raw_tasks: str, *, shared_root: Path) -> list[Path]:
    roots = []
    for task in parse_csv(raw_tasks):
        root = shared_root / task
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
        roots.append(root)
    return roots


def source_matrix(name: str, matrix: np.ndarray) -> np.ndarray:
    if name == 'exact_dense':
        return safe_normalize(matrix)
    if name == 'dense_fp16_output':
        return safe_normalize(matrix.astype(np.float16).astype(np.float32))
    if name == 'row_int8':
        return quantize_symmetric(matrix, qmax=127)
    if name == 'row_int4':
        return quantize_symmetric(matrix, qmax=7)
    raise ValueError(f'unknown source: {name}')


def average(values: Sequence[float]) -> float:
    return round(float(sum(values) / len(values)), 5) if values else 0.0


def rank_batches(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    batch_size: int,
    device: torch.device,
    top_k: int,
) -> list[np.ndarray]:
    limit = min(int(top_k), int(doc_matrix.shape[0]))
    doc_tensor = torch.from_numpy(doc_matrix.astype(np.float32, copy=False)).to(device)
    doc_t = doc_tensor.T.contiguous()
    rankings: list[np.ndarray] = []
    for start in range(0, query_matrix.shape[0], batch_size):
        query_batch = torch.from_numpy(
            query_matrix[start:start + batch_size].astype(np.float32, copy=False),
        ).to(device)
        scores = query_batch @ doc_t
        values, indices = torch.topk(scores, k=limit, dim=1, largest=True, sorted=True)
        del values
        rankings.extend(indices.detach().cpu().numpy().astype(np.int64))
        del scores, indices, query_batch
    del doc_t, doc_tensor
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return rankings


def score_rankings(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    rankings: Sequence[np.ndarray],
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    rows = []
    for query_id, indices in zip(query_ids, rankings, strict=True):
        rels = qrels.get(str(query_id))
        if not rels:
            continue
        ranking = [
            (str(doc_ids[int(index)]), float(len(indices) - rank))
            for rank, index in enumerate(indices.tolist())
        ]
        rows.append(score_ranking(ranking=ranking, qrels=rels, k_values=K_VALUES))
    names = sorted(rows[0]) if rows else []
    return {
        'metrics': {name: average([row[name] for row in rows]) for name in names},
        'queries': len(rows),
    }


def dense_overlap_at_100(
    rankings: Sequence[np.ndarray],
    exact_rankings: Sequence[np.ndarray],
) -> float:
    values = []
    for left, right in zip(rankings, exact_rankings, strict=True):
        left_set = set(int(index) for index in left[:100].tolist())
        right_set = set(int(index) for index in right[:100].tolist())
        values.append(len(left_set & right_set) / float(max(len(right_set), 1)))
    return average(values)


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
    source_rows = []
    exact_rankings: list[np.ndarray] | None = None
    for source in parse_csv(args.sources):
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
        row = score_rankings(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            rankings=rankings,
            qrels=qrels,
        )
        if source == 'exact_dense':
            exact_rankings = rankings
            overlap = 1.0
        elif exact_rankings is None:
            overlap = 0.0
        else:
            overlap = dense_overlap_at_100(rankings, exact_rankings)
        row['dense_overlap_at_100'] = overlap
        row['source'] = source
        source_rows.append(row)
        del rankings, doc_matrix, query_matrix
    return {
        'doc_count': len(documents.ids),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'query_count': len(queries.ids),
        'qrel_queries': len(qrels),
        'source_rows': source_rows,
        'task': task,
    }


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get('metrics', {}).get(name, 0.0))


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M503 Broad Compressed Dense Validation',
        '',
        'M503 validates compressed dense surfaces on materialized retrieval',
        'tasks. BM25 is intentionally excluded; this is a dense-preservation',
        'gate.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Sources: `{', '.join(payload['config']['sources'])}`",
        f"- Device: `{payload['config']['device']}`",
        f"- TopK: `{payload['config']['top_k']}`",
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
        key=lambda item: -average([metric(row, 'ndcg_at_10') for row in item[1]]),
    ):
        lines.append(
            f"| `{source}` | "
            f"{average([metric(row, 'ndcg_at_10') for row in rows]):.5f} | "
            f"{average([metric(row, 'map_at_100') for row in rows]):.5f} | "
            f"{average([metric(row, 'recall_at_100') for row in rows]):.5f} | "
            f"{average([metric(row, 'mrr_at_20') for row in rows]):.5f} | "
            f"{average([float(row.get('dense_overlap_at_100', 0.0)) for row in rows]):.5f} |",
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | Dense O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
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
                f"{float(row.get('dense_overlap_at_100', 0.0)):.5f} |",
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
            'device': str(resolve_device(args.device)),
            'shared_root': str(args.shared_root),
            'sources': parse_csv(args.sources),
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
