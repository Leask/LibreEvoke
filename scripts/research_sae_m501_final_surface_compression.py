#!/usr/bin/env python3
"""M501 final dense-surface compression probe.

M500 showed that naive PPLX layer trimming is weak, while the final bf16
surface is stable. M501 asks a narrower question before touching model
weights: how much of the final dense surface can be compressed while keeping
dense retrieval order and deterministic posting geometry?

This is still a read-only diagnostic. It compresses materialized dense vectors
and evaluates retrieval-faithfulness metrics, but does not train, prune, or
rewrite the PPLX model.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    summarize,
    write_json,
)
from research_sae_m401_structural_dense_tail_distillation import build_targets
from research_sae_m500_retrieval_aware_pplx_trim import (
    evaluate_candidate,
    l2_normalize,
    parse_csv,
    parse_int_csv,
    resolve_task_roots,
    sample_indices,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m501-final-surface-compression')
DEFAULT_TASKS = 'FiQA2018'


@dataclass(frozen=True)
class Candidate:
    doc_matrix: np.ndarray
    logical_bytes_per_doc: float
    logical_bytes_per_query: float
    name: str
    query_matrix: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M501 final dense-surface compression probe.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--sample-docs', type=int, default=512)
    parser.add_argument('--sample-queries', type=int, default=128)
    parser.add_argument('--top-k-values', default='10,50,100')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--shared-dim-ks', default='128,256,384,512,768')
    parser.add_argument('--row-top-ks', default='64,128,256,384')
    parser.add_argument('--seed', type=int, default=501)
    parser.add_argument('--report-name', default='m501_final_surface_compression.md')
    parser.add_argument('--json-name', default='m501_final_surface_compression.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m501] {message}', flush=True)


def safe_normalize(matrix: np.ndarray) -> np.ndarray:
    return l2_normalize(np.nan_to_num(matrix.astype(np.float32), copy=False))


def quantize_symmetric(matrix: np.ndarray, *, qmax: int) -> np.ndarray:
    max_abs = np.max(np.abs(matrix), axis=1, keepdims=True)
    scale = np.maximum(max_abs / float(qmax), 1.0e-12)
    quantized = np.rint(matrix / scale)
    quantized = np.clip(quantized, -qmax, qmax)
    return safe_normalize(quantized.astype(np.float32) * scale)


def fixed_mask(matrix: np.ndarray, dims: np.ndarray) -> np.ndarray:
    output = np.zeros_like(matrix, dtype=np.float32)
    output[:, dims] = matrix[:, dims]
    return safe_normalize(output)


def row_topk(matrix: np.ndarray, *, keep: int, sign_only: bool = False) -> np.ndarray:
    if keep <= 0:
        return np.zeros_like(matrix, dtype=np.float32)
    if keep >= matrix.shape[1]:
        values = np.sign(matrix) if sign_only else matrix
        return safe_normalize(values)
    output = np.zeros_like(matrix, dtype=np.float32)
    indices = np.argpartition(np.abs(matrix), -keep, axis=1)[:, -keep:]
    rows = np.arange(matrix.shape[0])[:, None]
    values = np.sign(matrix[rows, indices]) if sign_only else matrix[rows, indices]
    output[rows, indices] = values
    return safe_normalize(output)


def interaction_scores(doc_matrix: np.ndarray, query_matrix: np.ndarray) -> np.ndarray:
    doc_abs = np.mean(np.abs(doc_matrix), axis=0)
    query_abs = np.mean(np.abs(query_matrix), axis=0)
    return doc_abs * query_abs


def dimension_scores(
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        'abs_mean': (
            np.mean(np.abs(doc_matrix), axis=0)
            + np.mean(np.abs(query_matrix), axis=0)
        ),
        'interaction': interaction_scores(doc_matrix, query_matrix),
        'variance': np.var(doc_matrix, axis=0) + np.var(query_matrix, axis=0),
    }


def top_dims(scores: np.ndarray, keep: int) -> np.ndarray:
    keep = min(max(keep, 1), scores.shape[0])
    return np.argpartition(scores, -keep)[-keep:]


def dense_bytes(matrix: np.ndarray) -> int:
    return int(matrix.shape[1]) * 4


def build_candidates(
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    *,
    args: argparse.Namespace,
) -> list[Candidate]:
    dims = int(doc_matrix.shape[1])
    candidates = [
        Candidate(
            doc_matrix=doc_matrix,
            logical_bytes_per_doc=float(dense_bytes(doc_matrix)),
            logical_bytes_per_query=float(dense_bytes(query_matrix)),
            name='dense_fp32',
            query_matrix=query_matrix,
        ),
        Candidate(
            doc_matrix=doc_matrix.astype(np.float16).astype(np.float32),
            logical_bytes_per_doc=float(dims * 2),
            logical_bytes_per_query=float(dims * 2),
            name='dense_fp16_output',
            query_matrix=query_matrix.astype(np.float16).astype(np.float32),
        ),
        Candidate(
            doc_matrix=quantize_symmetric(doc_matrix, qmax=127),
            logical_bytes_per_doc=float(dims + 4),
            logical_bytes_per_query=float(dims + 4),
            name='row_int8',
            query_matrix=quantize_symmetric(query_matrix, qmax=127),
        ),
        Candidate(
            doc_matrix=quantize_symmetric(doc_matrix, qmax=7),
            logical_bytes_per_doc=float((dims / 2.0) + 4),
            logical_bytes_per_query=float((dims / 2.0) + 4),
            name='row_int4',
            query_matrix=quantize_symmetric(query_matrix, qmax=7),
        ),
    ]
    shared_ks = parse_int_csv(args.shared_dim_ks)
    row_ks = parse_int_csv(args.row_top_ks)
    for score_name, scores in dimension_scores(doc_matrix, query_matrix).items():
        for keep in shared_ks:
            dims_kept = top_dims(scores, keep)
            candidates.append(
                Candidate(
                    doc_matrix=fixed_mask(doc_matrix, dims_kept),
                    logical_bytes_per_doc=float(len(dims_kept) * 4),
                    logical_bytes_per_query=float(len(dims_kept) * 4),
                    name=f'shared_{score_name}_k{len(dims_kept)}',
                    query_matrix=fixed_mask(query_matrix, dims_kept),
                ),
            )
    for keep in row_ks:
        actual = min(max(keep, 1), dims)
        candidates.append(
            Candidate(
                doc_matrix=row_topk(doc_matrix, keep=actual),
                logical_bytes_per_doc=float(actual * 6),
                logical_bytes_per_query=float(actual * 6),
                name=f'row_topk_fp32_k{actual}',
                query_matrix=row_topk(query_matrix, keep=actual),
            ),
        )
        candidates.append(
            Candidate(
                doc_matrix=quantize_symmetric(row_topk(doc_matrix, keep=actual), qmax=127),
                logical_bytes_per_doc=float((actual * 3) + 4),
                logical_bytes_per_query=float((actual * 3) + 4),
                name=f'row_topk_int8_k{actual}',
                query_matrix=quantize_symmetric(
                    row_topk(query_matrix, keep=actual),
                    qmax=127,
                ),
            ),
        )
        candidates.append(
            Candidate(
                doc_matrix=row_topk(doc_matrix, keep=actual, sign_only=True),
                logical_bytes_per_doc=float((actual * 2) + (actual / 8.0)),
                logical_bytes_per_query=float((actual * 2) + (actual / 8.0)),
                name=f'row_topk_sign_k{actual}',
                query_matrix=row_topk(query_matrix, keep=actual, sign_only=True),
            ),
        )
    return candidates


def run_task(
    task_name: str,
    task_root: Path,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    log(f'{task_name}: load materialized rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    train_queries = np.arange(len(queries.ids), dtype=np.int64)
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task_name,
    )
    rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name))
    doc_indices = sample_indices(len(documents.ids), args.sample_docs, rng)
    query_indices = sample_indices(len(queries.ids), args.sample_queries, rng)
    doc_matrix = safe_normalize(documents.matrix[doc_indices])
    query_matrix = safe_normalize(queries.matrix[query_indices])
    top_k_values = parse_int_csv(args.top_k_values)
    primary_top_key = f'top{max(top_k_values)}_overlap_vs_materialized'
    rows = []
    for candidate in build_candidates(doc_matrix, query_matrix, args=args):
        log(f'{task_name}: evaluate {candidate.name}')
        row = evaluate_candidate(
            name=candidate.name,
            doc_matrix=safe_normalize(candidate.doc_matrix),
            query_matrix=safe_normalize(candidate.query_matrix),
            teacher_doc_matrix=doc_matrix,
            teacher_query_matrix=query_matrix,
            materialized_doc_matrix=doc_matrix,
            materialized_query_matrix=query_matrix,
            targets=targets,
            doc_indices=doc_indices,
            query_indices=query_indices,
            top_k_values=top_k_values,
            args=args,
        )
        row['logical_bytes_per_doc'] = candidate.logical_bytes_per_doc
        row['logical_bytes_per_query'] = candidate.logical_bytes_per_query
        row['compression_ratio_vs_fp32_doc'] = (
            float(candidate.logical_bytes_per_doc) / float(dense_bytes(doc_matrix))
        )
        rows.append(row)
    best = max(
        rows,
        key=lambda row: (
            float(row.get(primary_top_key, 0.0)),
            float(row['score_pearson_vs_materialized']),
            -float(row['compression_ratio_vs_fp32_doc']),
        ),
    )
    return {
        'best_candidate': best['name'],
        'candidate_rows': rows,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'primary_top_key': primary_top_key,
        'sample_docs': int(len(doc_indices)),
        'sample_queries': int(len(query_indices)),
        'split': 'sample_probe',
        'subset': 'default',
        'task': task_name,
        'task_root': str(task_root),
        'vector_dims': int(doc_matrix.shape[1]),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M501 Final Dense-Surface Compression Probe',
        '',
        'M501 evaluates output-surface compression before touching PPLX',
        'weights. The teacher is the materialized PPLX dense embedding.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Samples: docs `{payload['config']['sample_docs']}`, "
        f"queries `{payload['config']['sample_queries']}`",
        f"- Shared dim K: `{payload['config']['shared_dim_ks']}`",
        f"- Row topK: `{payload['config']['row_top_ks']}`",
        '',
        '## Best Candidate Per Task',
        '',
        '| Task | Best | Dims | Seconds |',
        '| --- | --- | ---: | ---: |',
    ]
    for unit in payload['units']:
        lines.append(
            f"| `{unit['task']}` | `{unit['best_candidate']}` | "
            f"{int(unit['vector_dims'])} | "
            f"{float(unit['elapsed_seconds']):.1f} |",
        )
    lines.extend([
        '',
        '## Candidate Matrix',
        '',
        (
            '| Task | Candidate | Ratio | Bytes | Doc Cos | Query Cos | '
            'Top100 | Doc Active J | Query Active J | Pearson |'
        ),
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        top_key = str(unit.get('primary_top_key', 'top100_overlap_vs_materialized'))
        rows = sorted(
            unit['candidate_rows'],
            key=lambda row: (
                -float(row.get(top_key, 0.0)),
                -float(row['score_pearson_vs_materialized']),
                float(row['compression_ratio_vs_fp32_doc']),
                row['name'],
            ),
        )
        for row in rows:
            lines.append(
                f"| `{unit['task']}` | `{row['name']}` | "
                f"{float(row['compression_ratio_vs_fp32_doc']):.3f} | "
                f"{float(row['logical_bytes_per_doc']):.1f} | "
                f"{float(row['doc_cosine_vs_materialized']):.5f} | "
                f"{float(row['query_cosine_vs_materialized']):.5f} | "
                f"{float(row.get(top_key, 0.0)):.5f} | "
                f"{float(row['doc_posting_active_jaccard']):.5f} | "
                f"{float(row['query_posting_active_jaccard']):.5f} | "
                f"{float(row['score_pearson_vs_materialized']):.5f} |",
            )
    lines.extend([
        '',
        '## Reading',
        '',
        'Good candidates preserve Top100 overlap, Pearson, and posting active',
        'Jaccard at a lower logical byte ratio. This is only an output-surface',
        'proxy; promoted candidates still need model-side compression or QAT.',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    tasks = parse_csv(args.tasks)
    task_roots = resolve_task_roots(tasks, shared_root=args.shared_root)
    units = [
        run_task(task_name, task_root, args=args)
        for task_name, task_root in task_roots
    ]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'sample_docs': args.sample_docs,
            'sample_queries': args.sample_queries,
            'seed': args.seed,
            'shared_dim_ks': args.shared_dim_ks,
            'shared_root': str(args.shared_root),
            'tasks': tasks,
            'top_k_values': args.top_k_values,
            'row_top_ks': args.row_top_ks,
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
