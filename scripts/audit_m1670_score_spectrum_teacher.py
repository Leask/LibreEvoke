#!/usr/bin/env python3
"""Audit score-spectrum candidate sampling for sparse distillation."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1650_teacher_observability import (
    CandidateRow,
    dense_candidate_scores,
    load_encoder,
    load_splade,
    parse_candidate,
    source_signature,
    sparse_candidate_scores,
    unique_documents,
    zscore_rows,
)
from build_m1520_ursi_codebook import TextRow
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    resolve_device,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    encode_dense_rows,
)
from research_sae_m1640_splade_engine_control import encode_sparse_rows


SCHEMA = 'm1670_score_spectrum_teacher_v1'
SOURCES = ('legacy_first3', 'cross_top3', 'cross_stratified3')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--dense-model-path', type=Path, required=True)
    parser.add_argument('--sparse-model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=1536)
    parser.add_argument('--validation-rows', type=int, default=512)
    parser.add_argument('--negatives', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1670)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dense-batch-size', type=int, default=32)
    parser.add_argument('--sparse-document-batch-size', type=int, default=8)
    parser.add_argument('--sparse-query-batch-size', type=int, default=32)
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--clearml-project', default='II42/M1670')
    parser.add_argument(
        '--clearml-task',
        default='m1670-s0-score-spectrum-teacher',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1670-s0] {message}', flush=True)


def load_rows(
    path: Path,
    *,
    rows: int,
    negatives: int,
    seed: int,
) -> list[CandidateRow]:
    candidates = []
    with path.open(encoding='utf-8') as handle:
        for source_index, line in enumerate(handle):
            candidate = parse_candidate(json.loads(line), source_index)
            if len(candidate.documents) < negatives + 1:
                continue
            candidates.append(
                CandidateRow(
                    source_index=candidate.source_index,
                    query=candidate.query,
                    documents=candidate.documents[:negatives + 1],
                    cross_scores=candidate.cross_scores[:negatives + 1],
                )
            )
    if len(candidates) < rows:
        raise ValueError(f'need {rows} rows, found {len(candidates)}')
    random.Random(seed).shuffle(candidates)
    return candidates[:rows]


def stratified_negative_indices(scores: Sequence[float], count: int) -> list[int]:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or len(values) < count:
        raise ValueError('insufficient negative scores for stratification')
    anchors = np.quantile(values, np.linspace(0.0, 1.0, count))
    remaining = set(range(len(values)))
    selected = []
    for anchor in anchors:
        index = min(
            remaining,
            key=lambda offset: (abs(values[offset] - anchor), offset),
        )
        selected.append(index + 1)
        remaining.remove(index)
    return selected


def selection_indices(cross_scores: np.ndarray, source: str) -> np.ndarray:
    if cross_scores.ndim != 2 or cross_scores.shape[1] < 4:
        raise ValueError('candidate score matrix is too small')
    output = np.empty((cross_scores.shape[0], 4), dtype=np.int64)
    output[:, 0] = 0
    for row, values in enumerate(cross_scores[:, 1:]):
        if source == 'legacy_first3':
            negatives = [1, 2, 3]
        elif source == 'cross_top3':
            negatives = [
                offset + 1
                for offset in sorted(
                    range(len(values)),
                    key=lambda index: (-float(values[index]), index),
                )[:3]
            ]
        elif source == 'cross_stratified3':
            negatives = stratified_negative_indices(values, 3)
        else:
            raise ValueError(f'unknown source: {source}')
        output[row, 1:] = negatives
    return output


def selected(matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.take_along_axis(matrix, indices, axis=1)


def top1_accuracy(scores: np.ndarray) -> float:
    return float(np.mean(np.argmax(scores, axis=1) == 0))


def pair_accuracy(scores: np.ndarray) -> float:
    comparisons = (scores[:, :1] > scores[:, 1:]).astype(np.float64)
    comparisons += 0.5 * (scores[:, :1] == scores[:, 1:])
    return float(comparisons.mean())


def range_coverage(full: np.ndarray, subset: np.ndarray) -> float:
    full_range = np.ptp(full[:, 1:], axis=1)
    subset_range = np.ptp(subset[:, 1:], axis=1)
    ratios = np.ones_like(full_range, dtype=np.float64)
    active = full_range > 1.0e-8
    ratios[active] = subset_range[active] / full_range[active]
    return float(np.mean(ratios))


def score_entropy(full: np.ndarray, subset: np.ndarray, bins: int = 8) -> float:
    values = []
    for full_row, subset_row in zip(full[:, 1:], subset[:, 1:], strict=True):
        low = float(np.min(full_row))
        high = float(np.max(full_row))
        if high - low <= 1.0e-8:
            values.append(0.0)
            continue
        normalized = np.clip((subset_row - low) / (high - low), 0.0, 1.0)
        indexes = np.minimum((normalized * bins).astype(np.int64), bins - 1)
        counts = np.bincount(indexes, minlength=bins).astype(np.float64)
        probabilities = counts[counts > 0.0] / counts.sum()
        values.append(float(-np.sum(probabilities * np.log(probabilities))))
    return statistics.fmean(values)


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if np.std(left) < 1.0e-8 or np.std(right) < 1.0e-8:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def teacher_summary(
    teacher: np.ndarray,
    *,
    dense: np.ndarray,
    sparse_scores: np.ndarray,
) -> dict[str, Any]:
    teacher_right = np.argmax(teacher, axis=1) == 0
    dense_right = np.argmax(dense, axis=1) == 0
    sparse_right = np.argmax(sparse_scores, axis=1) == 0
    sparse_errors = int((~sparse_right).sum())
    return {
        'top1_accuracy': top1_accuracy(teacher),
        'pair_accuracy': pair_accuracy(teacher),
        'sparse_errors': sparse_errors,
        'sparse_errors_recovered': int((~sparse_right & teacher_right).sum()),
        'sparse_error_recovery_ratio': (
            int((~sparse_right & teacher_right).sum())
            / max(sparse_errors, 1)
        ),
        'dense_new_errors': int((dense_right & ~teacher_right).sum()),
        'sparse_spearman_proxy': statistics.fmean(
            safe_correlation(
                np.argsort(np.argsort(teacher[row])),
                np.argsort(np.argsort(sparse_scores[row])),
            )
            for row in range(len(teacher))
        ),
    }


def source_summary(
    indices: np.ndarray,
    teachers: Mapping[str, np.ndarray],
    *,
    dense: np.ndarray,
    sparse_scores: np.ndarray,
) -> dict[str, Any]:
    dense_subset = selected(dense, indices)
    sparse_subset = selected(sparse_scores, indices)
    output = {}
    for name, matrix in teachers.items():
        subset = selected(matrix, indices)
        output[name] = {
            **teacher_summary(
                subset,
                dense=dense_subset,
                sparse_scores=sparse_subset,
            ),
            'range_coverage': range_coverage(matrix, subset),
            'entropy': score_entropy(matrix, subset),
        }
    return output


def evaluate_split(
    dense: np.ndarray,
    sparse_scores: np.ndarray,
    cross: np.ndarray,
) -> dict[str, Any]:
    old_teacher = 0.5 * (zscore_rows(dense) + zscore_rows(sparse_scores))
    tri_teacher = (
        zscore_rows(dense) + zscore_rows(sparse_scores) + zscore_rows(cross)
    ) / 3.0
    teachers = {
        'dense': dense,
        'sparse': sparse_scores,
        'cross': cross,
        'dense_sparse': old_teacher,
        'dense_sparse_cross': tri_teacher,
    }
    sources = {
        source: selection_indices(cross, source)
        for source in SOURCES
    }
    return {
        'full9': {
            name: teacher_summary(
                matrix,
                dense=dense,
                sparse_scores=sparse_scores,
            )
            for name, matrix in teachers.items()
        },
        'sources': {
            source: source_summary(
                indices,
                teachers,
                dense=dense,
                sparse_scores=sparse_scores,
            )
            for source, indices in sources.items()
        },
    }


def gate(validation: Mapping[str, Any]) -> dict[str, Any]:
    legacy = validation['sources']['legacy_first3']['dense_sparse_cross']
    stratified = validation['sources']['cross_stratified3'][
        'dense_sparse_cross'
    ]
    old_full = validation['full9']['dense_sparse']
    tri_full = validation['full9']['dense_sparse_cross']
    coverage_pass = float(stratified['range_coverage']) >= 0.85
    coverage_delta = (
        float(stratified['range_coverage'])
        - float(legacy['range_coverage'])
    )
    pair_pass = (
        float(tri_full['pair_accuracy'])
        >= float(old_full['pair_accuracy'])
    )
    authorize = coverage_pass and coverage_delta >= 0.20 and pair_pass
    return {
        'stratified_coverage_pass': coverage_pass,
        'stratified_coverage_delta': coverage_delta,
        'coverage_delta_pass': coverage_delta >= 0.20,
        'tri_teacher_pair_pass': pair_pass,
        'authorize_paired_training': authorize,
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1670 S0 Score-Spectrum Teacher Audit',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Split | Source | Teacher | Coverage | Entropy | Top1 | Pair |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for split in ('train', 'validation'):
        for source in SOURCES:
            for teacher in ('dense_sparse', 'dense_sparse_cross'):
                row = payload[split]['sources'][source][teacher]
                lines.append(
                    f'| {split} | {source} | {teacher} | '
                    f"{row['range_coverage']:.6f} | "
                    f"{row['entropy']:.6f} | "
                    f"{row['top1_accuracy']:.6f} | "
                    f"{row['pair_accuracy']:.6f} |"
                )
    lines.extend(
        [
            '',
            '## Full9 Teachers',
            '',
            '```json',
            json.dumps(payload['validation']['full9'], indent=2, sort_keys=True),
            '```',
            '',
            '## Gate',
            '',
            '```json',
            json.dumps(payload['gate'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    total_rows = args.train_rows + args.validation_rows
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.negatives != 8:
        raise ValueError('M1670 S0 is locked to eight negatives')
    args.output_dir.mkdir(parents=True)
    task = init_clearml(args)
    device = resolve_device(args.device)
    rows = load_rows(
        args.data,
        rows=total_rows,
        negatives=args.negatives,
        seed=args.seed,
    )
    queries = [
        TextRow(row_id=f'q:{row.source_index}', text=row.query)
        for row in rows
    ]
    documents, candidate_offsets = unique_documents(rows)
    log(f'rows={len(rows)} unique_documents={len(documents)}')

    dense_tokenizer, dense_model = load_encoder(args.dense_model_path, device)
    dense_queries = encode_dense_rows(
        queries,
        kind='query',
        tokenizer=dense_tokenizer,
        encoder=dense_model,
        device=device,
        batch_size=args.dense_batch_size,
        max_length=args.query_max_length,
        query_prefix=args.query_prefix,
    )
    dense_documents = encode_dense_rows(
        documents,
        kind='document',
        tokenizer=dense_tokenizer,
        encoder=dense_model,
        device=device,
        batch_size=args.dense_batch_size,
        max_length=args.document_max_length,
        query_prefix=args.query_prefix,
    )
    dense_scores = dense_candidate_scores(
        dense_queries,
        dense_documents,
        candidate_offsets,
    )
    del dense_model

    import torch

    if device.type == 'cuda':
        torch.cuda.empty_cache()
    sparse_tokenizer, sparse_model = load_splade(
        args.sparse_model_path,
        device,
    )
    sparse_queries = encode_sparse_rows(
        queries,
        tokenizer=sparse_tokenizer,
        model=sparse_model,
        device=device,
        batch_size=args.sparse_query_batch_size,
        max_length=args.query_max_length,
    ).matrix
    sparse_documents = encode_sparse_rows(
        documents,
        tokenizer=sparse_tokenizer,
        model=sparse_model,
        device=device,
        batch_size=args.sparse_document_batch_size,
        max_length=args.document_max_length,
    ).matrix
    sparse_scores = sparse_candidate_scores(
        sparse_queries,
        sparse_documents,
        candidate_offsets,
    )
    cross_scores = np.asarray(
        [row.cross_scores for row in rows],
        dtype=np.float32,
    )
    train_slice = slice(0, args.train_rows)
    validation_slice = slice(args.train_rows, total_rows)
    train = evaluate_split(
        dense_scores[train_slice],
        sparse_scores[train_slice],
        cross_scores[train_slice],
    )
    validation = evaluate_split(
        dense_scores[validation_slice],
        sparse_scores[validation_slice],
        cross_scores[validation_slice],
    )
    result_gate = gate(validation)
    decision = (
        'authorize_m1670_s1_paired_training'
        if result_gate['authorize_paired_training']
        else 'stop_before_m1670_training'
    )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'dense_model_path': str(args.dense_model_path.resolve()),
            'sparse_model_path': str(args.sparse_model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
        },
        'sample': {
            'rows': len(rows),
            'unique_documents': len(documents),
            'first_source_index': rows[0].source_index,
            'last_source_index': rows[-1].source_index,
        },
        'train': train,
        'validation': validation,
        'gate': result_gate,
    }
    selections = {
        source: selection_indices(cross_scores, source)
        for source in SOURCES
    }
    np.savez_compressed(
        args.output_dir / 'teacher_scores.npz',
        source_indices=np.asarray(
            [row.source_index for row in rows], dtype=np.int64
        ),
        candidate_offsets=candidate_offsets,
        dense_scores=dense_scores,
        sparse_scores=sparse_scores,
        cross_scores=cross_scores,
        dense_sparse_scores=(
            0.5 * (zscore_rows(dense_scores) + zscore_rows(sparse_scores))
        ),
        dense_sparse_cross_scores=(
            zscore_rows(dense_scores)
            + zscore_rows(sparse_scores)
            + zscore_rows(cross_scores)
        ) / 3.0,
        **{f'{name}_indices': value for name, value in selections.items()},
    )
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    if task is not None:
        logger = task.get_logger()
        for source in SOURCES:
            row = validation['sources'][source]['dense_sparse_cross']
            logger.report_scalar(
                'validation_coverage',
                source,
                row['range_coverage'],
                0,
            )
            logger.report_scalar(
                'validation_pair_accuracy',
                source,
                row['pair_accuracy'],
                0,
            )
        task.close()
    log(f'decision={decision}')


if __name__ == '__main__':
    main()
