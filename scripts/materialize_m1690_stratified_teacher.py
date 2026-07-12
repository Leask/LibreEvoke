#!/usr/bin/env python3
"""Materialize the fixed K=8 M1690 paired teacher surface."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from audit_m1690_full_candidate_teacher import (
    CandidateRow,
    minmax_rows,
    run_dense_scorer,
    run_sparse_scorer,
    source_signature,
    unique_documents,
)


SCHEMA = 'm1690_stratified_teacher_surface_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--artifact-summary', type=Path, required=True)
    parser.add_argument('--dense-teacher-path', type=Path, required=True)
    parser.add_argument('--sparse-teacher-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--row-limit', type=int, default=8192)
    parser.add_argument('--candidate-count', type=int, default=8)
    parser.add_argument('--source-candidate-count', type=int, default=100)
    parser.add_argument('--max-seq-length', type=int, default=512)
    parser.add_argument('--dense-batch-size', type=int, default=32)
    parser.add_argument('--sparse-batch-size', type=int, default=4)
    parser.add_argument('--score-scale', type=float, default=30.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1690')
    parser.add_argument(
        '--clearml-task',
        default='m1690-s2a-stratified-teacher-materialization',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1690-s2a-teacher] {message}', flush=True)


def stratified_indices(scores: Sequence[float], count: int) -> list[int]:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or count < 2 or len(values) < count:
        raise ValueError('invalid score-spectrum request')
    anchors = np.quantile(values, np.linspace(0.0, 1.0, count))
    remaining = set(range(len(values)))
    selected = []
    for anchor in anchors:
        index = min(
            remaining,
            key=lambda offset: (abs(float(values[offset]) - float(anchor)), offset),
        )
        selected.append(index)
        remaining.remove(index)
    return selected


def selected_row(
    row: CandidateRow,
    indices: Sequence[int],
) -> CandidateRow:
    return CandidateRow(
        source_index=row.source_index,
        query_id=row.query_id,
        query=row.query,
        document_ids=tuple(row.document_ids[index] for index in indices),
        documents=tuple(row.documents[index] for index in indices),
        cross_scores=tuple(row.cross_scores[index] for index in indices),
    )


def score_range_coverage(
    full_scores: np.ndarray,
    selected_scores: np.ndarray,
) -> float:
    full_range = np.ptp(full_scores, axis=1)
    selected_range = np.ptp(selected_scores, axis=1)
    ratios = np.ones_like(full_range, dtype=np.float64)
    active = full_range > 1.0e-8
    ratios[active] = selected_range[active] / full_range[active]
    return float(ratios.mean())


def score_entropy(
    full_scores: np.ndarray,
    selected_scores: np.ndarray,
    bins: int = 8,
) -> float:
    values = []
    for full, selected in zip(full_scores, selected_scores, strict=True):
        low = float(np.min(full))
        high = float(np.max(full))
        if high - low <= 1.0e-8:
            values.append(0.0)
            continue
        normalized = np.clip((selected - low) / (high - low), 0.0, 1.0)
        indexes = np.minimum((normalized * bins).astype(np.int64), bins - 1)
        counts = np.bincount(indexes, minlength=bins).astype(np.float64)
        probabilities = counts[counts > 0.0] / counts.sum()
        values.append(float(-np.sum(probabilities * np.log(probabilities))))
    return statistics.fmean(values)


def load_source_rows(
    path: Path,
    *,
    limit: int,
    candidate_count: int,
) -> list[CandidateRow]:
    from audit_m1690_full_candidate_teacher import load_rows

    return load_rows(
        path,
        offset=0,
        limit=limit,
        candidate_count=candidate_count,
    )


def write_surface(
    path: Path,
    rows: Sequence[CandidateRow],
    indices: np.ndarray,
    stored_scores: np.ndarray,
    ensemble_scores: np.ndarray,
    dense_scores: np.ndarray,
    sparse_scores: np.ndarray,
) -> None:
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    records = []
    for offset, row in enumerate(rows):
        records.append(
            {
                'source_index': row.source_index,
                'query_id': row.query_id,
                'query': row.query,
                'candidate_indices': indices[offset].tolist(),
                'doc_ids': list(row.document_ids),
                'docs': list(row.documents),
                'stored_scores': stored_scores[offset].tolist(),
                'ensemble_scores': ensemble_scores[offset].tolist(),
                'dense_scores': dense_scores[offset].tolist(),
                'sparse_scores': sparse_scores[offset].tolist(),
            }
        )
    table = arrow.Table.from_pylist(records)
    parquet.write_table(table, path, compression='zstd')


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover - optional service
        log(f'ClearML unavailable: {exc}')
        return None


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.candidate_count != 8:
        raise ValueError('M1690 S2A is locked to K=8')
    args.output_dir.mkdir(parents=True)
    task = init_clearml(args)

    import torch

    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    source_rows = load_source_rows(
        args.data,
        limit=args.row_limit,
        candidate_count=args.source_candidate_count,
    )
    full_scores = np.asarray(
        [row.cross_scores for row in source_rows],
        dtype=np.float32,
    )
    indices = np.asarray(
        [
            stratified_indices(row.cross_scores, args.candidate_count)
            for row in source_rows
        ],
        dtype=np.int64,
    )
    rows = [
        selected_row(row, row_indices)
        for row, row_indices in zip(source_rows, indices, strict=True)
    ]
    selected_cross = np.asarray(
        [row.cross_scores for row in rows],
        dtype=np.float32,
    )
    queries = [row.query for row in rows]
    documents, candidate_offsets = unique_documents(rows)
    log(
        f'rows={len(rows)} unique_documents={len(documents)} '
        f'candidates={selected_cross.size}'
    )

    sparse_scores, sparse_surface, sparse_runtime = run_sparse_scorer(
        args.sparse_teacher_path,
        queries=queries,
        documents=documents,
        candidate_offsets=candidate_offsets,
        device=device,
        batch_size=args.sparse_batch_size,
        max_length=args.max_seq_length,
    )
    log(f'sparse teacher complete seconds={sparse_runtime["seconds"]:.1f}')
    dense_scores, dense_runtime = run_dense_scorer(
        args.dense_teacher_path,
        queries=queries,
        documents=documents,
        candidate_offsets=candidate_offsets,
        device=device,
        batch_size=args.dense_batch_size,
        max_length=args.max_seq_length,
    )
    log(f'dense teacher complete seconds={dense_runtime["seconds"]:.1f}')

    stored_scores = minmax_rows(selected_cross, args.score_scale)
    ensemble_scores = 0.5 * (
        minmax_rows(dense_scores, args.score_scale)
        + minmax_rows(sparse_scores, args.score_scale)
    )
    surface_path = args.output_dir / 'train.parquet'
    write_surface(
        surface_path,
        rows,
        indices,
        stored_scores,
        ensemble_scores,
        dense_scores,
        sparse_scores,
    )
    checks = {
        'row_count': len(rows) == args.row_limit,
        'candidate_count': indices.shape == (args.row_limit, 8),
        'candidate_indices_unique': bool(
            all(len(set(row.tolist())) == 8 for row in indices)
        ),
        'teacher_scores_finite': bool(
            np.isfinite(stored_scores).all()
            and np.isfinite(ensemble_scores).all()
        ),
        'teacher_scores_nonconstant': bool(
            np.all(np.ptp(stored_scores, axis=1) > 0.0)
            and np.all(np.ptp(ensemble_scores, axis=1) > 0.0)
        ),
        'score_range_coverage': (
            score_range_coverage(full_scores, selected_cross) >= 0.95
        ),
    }
    payload = {
        'schema': SCHEMA,
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'artifact_summary': source_signature(args.artifact_summary),
            'dense_teacher_path': str(args.dense_teacher_path.resolve()),
            'sparse_teacher_path': str(args.sparse_teacher_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
        },
        'sample': {
            'rows': len(rows),
            'candidates_per_row': 8,
            'unique_documents': len(documents),
            'coverage': score_range_coverage(full_scores, selected_cross),
            'entropy': score_entropy(full_scores, selected_cross),
        },
        'surface': source_signature(surface_path),
        'sparse_teacher_surface': sparse_surface,
        'runtime': {
            'sparse_teacher': sparse_runtime,
            'dense_teacher': dense_runtime,
        },
        'gate': {
            'checks': checks,
            'authorize_paired_s2a': all(checks.values()),
        },
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    if task is not None:
        logger = task.get_logger()
        logger.report_scalar('selection', 'coverage', payload['sample']['coverage'], 0)
        logger.report_scalar('selection', 'entropy', payload['sample']['entropy'], 0)
        task.close()
    decision = (
        'authorize_paired_s2a'
        if payload['gate']['authorize_paired_s2a']
        else 'stop_before_paired_s2a'
    )
    log(f'decision={decision}')


if __name__ == '__main__':
    main()
