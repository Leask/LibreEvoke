#!/usr/bin/env python3
"""Audit dense/sparse teacher complementarity before M1650 training."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse, stats

from build_m1520_ursi_codebook import TextRow
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    resolve_device,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    encode_dense_rows,
)
from research_sae_m1640_splade_engine_control import (
    SparseSurface,
    encode_sparse_rows,
    load_splade,
    sparse_stats,
)


SCHEMA = 'm1650_teacher_observability_v1'


@dataclass(frozen=True)
class CandidateRow:
    source_index: int
    query: str
    documents: tuple[str, ...]
    cross_scores: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--dense-model-path', type=Path, required=True)
    parser.add_argument('--sparse-model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-rows', type=int, default=4096)
    parser.add_argument('--validation-rows', type=int, default=512)
    parser.add_argument('--negatives', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1650)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dense-batch-size', type=int, default=32)
    parser.add_argument('--sparse-document-batch-size', type=int, default=8)
    parser.add_argument('--sparse-query-batch-size', type=int, default=32)
    parser.add_argument('--document-max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--clearml-project', default='II42/M1650')
    parser.add_argument(
        '--clearml-task',
        default='m1650-s1-teacher-observability',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1650-s1] {message}', flush=True)


def source_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def parse_candidate(raw: Mapping[str, Any], source_index: int) -> CandidateRow:
    negatives = raw.get('negs')
    negative_scores = raw.get('neg_scores')
    if not isinstance(negatives, list) or not isinstance(negative_scores, list):
        raise ValueError('candidate row lacks negatives or scores')
    if len(negatives) != len(negative_scores):
        raise ValueError('negative text and score lengths differ')
    return CandidateRow(
        source_index=source_index,
        query=str(raw['query']),
        documents=(str(raw['pos']), *(str(value) for value in negatives)),
        cross_scores=(
            float(raw['pos_score']),
            *(float(value) for value in negative_scores),
        ),
    )


def load_sample(
    path: Path,
    *,
    rows: int,
    negatives: int,
    seed: int,
) -> list[CandidateRow]:
    candidates = []
    with path.open(encoding='utf-8') as handle:
        for source_index, line in enumerate(handle):
            raw = json.loads(line)
            candidate = parse_candidate(raw, source_index)
            if len(candidate.documents) <= negatives:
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


def unique_documents(
    rows: Sequence[CandidateRow],
) -> tuple[list[TextRow], np.ndarray]:
    offsets: dict[str, int] = {}
    documents: list[TextRow] = []
    matrix = np.empty((len(rows), len(rows[0].documents)), dtype=np.int64)
    for row_offset, row in enumerate(rows):
        for candidate_offset, text in enumerate(row.documents):
            document_offset = offsets.get(text)
            if document_offset is None:
                document_offset = len(documents)
                offsets[text] = document_offset
                documents.append(
                    TextRow(row_id=f'd:{document_offset}', text=text)
                )
            matrix[row_offset, candidate_offset] = document_offset
    return documents, matrix


def zscore_rows(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2:
        raise ValueError('score matrix must be two-dimensional')
    means = values.mean(axis=1, keepdims=True)
    standard = values.std(axis=1, keepdims=True)
    standard[standard < 1.0e-8] = 1.0
    return (values - means) / standard


def top1_accuracy(values: np.ndarray) -> float:
    return float(np.mean(np.argmax(values, axis=1) == 0))


def pair_accuracy(values: np.ndarray) -> float:
    positive = values[:, :1]
    comparisons = (positive > values[:, 1:]).astype(np.float64)
    comparisons += 0.5 * (positive == values[:, 1:])
    return float(comparisons.mean())


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if np.std(left) < 1.0e-8 or np.std(right) < 1.0e-8:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def score_summary(
    dense: np.ndarray,
    sparse_scores: np.ndarray,
    cross: np.ndarray,
) -> dict[str, Any]:
    ensemble = 0.5 * (zscore_rows(dense) + zscore_rows(sparse_scores))
    dense_right = np.argmax(dense, axis=1) == 0
    sparse_right = np.argmax(sparse_scores, axis=1) == 0
    ensemble_right = np.argmax(ensemble, axis=1) == 0
    pearson = [
        safe_correlation(dense[row], sparse_scores[row])
        for row in range(len(dense))
    ]
    spearman = [
        safe_correlation(
            stats.rankdata(dense[row]),
            stats.rankdata(sparse_scores[row]),
        )
        for row in range(len(dense))
    ]
    sparse_errors = int((~sparse_right).sum())
    recovered = int((~sparse_right & ensemble_right).sum())
    dense_new_errors = int((dense_right & ~ensemble_right).sum())
    return {
        'rows': len(dense),
        'dense': {
            'top1_accuracy': top1_accuracy(dense),
            'pair_accuracy': pair_accuracy(dense),
        },
        'sparse': {
            'top1_accuracy': top1_accuracy(sparse_scores),
            'pair_accuracy': pair_accuracy(sparse_scores),
        },
        'ensemble': {
            'top1_accuracy': top1_accuracy(ensemble),
            'pair_accuracy': pair_accuracy(ensemble),
        },
        'stored_cross': {
            'top1_accuracy': top1_accuracy(cross),
            'pair_accuracy': pair_accuracy(cross),
        },
        'teacher_agreement': {
            'pearson_mean': statistics.fmean(pearson),
            'spearman_mean': statistics.fmean(spearman),
        },
        'complementarity': {
            'sparse_errors': sparse_errors,
            'sparse_errors_recovered': recovered,
            'sparse_error_recovery_ratio': recovered / max(sparse_errors, 1),
            'dense_new_errors': dense_new_errors,
        },
        'finite': bool(
            np.isfinite(dense).all()
            and np.isfinite(sparse_scores).all()
            and np.isfinite(ensemble).all()
        ),
    }


def teacher_gate(validation: Mapping[str, Any]) -> dict[str, Any]:
    dense_top1 = float(validation['dense']['top1_accuracy'])
    sparse_top1 = float(validation['sparse']['top1_accuracy'])
    ensemble_top1 = float(validation['ensemble']['top1_accuracy'])
    recovery = float(
        validation['complementarity']['sparse_error_recovery_ratio']
    )
    direct_improvement = ensemble_top1 > sparse_top1
    safe_recovery = recovery >= 0.05 and ensemble_top1 >= dense_top1
    authorize = bool(validation['finite']) and (
        direct_improvement or safe_recovery
    )
    return {
        'finite': bool(validation['finite']),
        'direct_sparse_teacher_improvement': direct_improvement,
        'safe_sparse_error_recovery': safe_recovery,
        'authorize_training': authorize,
    }


def dense_candidate_scores(
    query_vectors: np.ndarray,
    document_vectors: np.ndarray,
    candidate_offsets: np.ndarray,
) -> np.ndarray:
    candidates = document_vectors[candidate_offsets]
    return np.einsum('rd,rcd->rc', query_vectors, candidates)


def sparse_candidate_scores(
    queries: sparse.csr_matrix,
    documents: sparse.csr_matrix,
    candidate_offsets: np.ndarray,
) -> np.ndarray:
    output = np.empty(candidate_offsets.shape, dtype=np.float32)
    for row, offsets in enumerate(candidate_offsets):
        scores = documents[offsets] @ queries.getrow(row).T
        output[row] = scores.toarray().reshape(-1)
    return output


def surface_cost(
    queries: sparse.csr_matrix,
    documents: sparse.csr_matrix,
) -> dict[str, Any]:
    document_mean = np.asarray(documents.mean(axis=0)).reshape(-1)
    query_mean = np.asarray(queries.mean(axis=0)).reshape(-1)
    return {
        'documents': sparse_stats(SparseSurface((), documents)),
        'queries': sparse_stats(SparseSurface((), queries)),
        'document_flops': float(np.square(document_mean).sum()),
        'query_flops': float(np.square(query_mean).sum()),
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1650 S1 Teacher Observability',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Split | Teacher | Top1 | Pair accuracy |',
        '| --- | --- | ---: | ---: |',
    ]
    for split in ('train', 'validation'):
        summary = payload[split]
        for teacher in ('dense', 'sparse', 'ensemble', 'stored_cross'):
            row = summary[teacher]
            lines.append(
                f'| {split} | {teacher} | '
                f"{row['top1_accuracy']:.6f} | "
                f"{row['pair_accuracy']:.6f} |"
            )
    lines.extend(
        [
            '',
            '## Validation Complementarity',
            '',
            '```json',
            json.dumps(
                payload['validation']['complementarity'],
                indent=2,
                sort_keys=True,
            ),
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
    if args.negatives <= 0:
        raise ValueError('negatives must be positive')
    args.output_dir.mkdir(parents=True)
    task = init_clearml(args)
    device = resolve_device(args.device)
    rows = load_sample(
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
    train = score_summary(
        dense_scores[train_slice],
        sparse_scores[train_slice],
        cross_scores[train_slice],
    )
    validation = score_summary(
        dense_scores[validation_slice],
        sparse_scores[validation_slice],
        cross_scores[validation_slice],
    )
    gate = teacher_gate(validation)
    decision = (
        'authorize_m1650_s2_canary'
        if gate['authorize_training']
        else 'stop_before_m1650_training'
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
        'surface': surface_cost(sparse_queries, sparse_documents),
        'gate': gate,
    }
    np.savez_compressed(
        args.output_dir / 'teacher_scores.npz',
        source_indices=np.asarray(
            [row.source_index for row in rows], dtype=np.int64
        ),
        candidate_offsets=candidate_offsets,
        dense_scores=dense_scores,
        sparse_scores=sparse_scores,
        ensemble_scores=(
            0.5 * (zscore_rows(dense_scores) + zscore_rows(sparse_scores))
        ),
        cross_scores=cross_scores,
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
        for split_name, summary in (
            ('train', train),
            ('validation', validation),
        ):
            for teacher in ('dense', 'sparse', 'ensemble', 'stored_cross'):
                logger.report_scalar(
                    f'{split_name}_top1',
                    teacher,
                    summary[teacher]['top1_accuracy'],
                    0,
                )
        task.close()
    log(f'decision={decision}')


if __name__ == '__main__':
    main()
