#!/usr/bin/env python3
"""Audit qrels-free CLEAR-style residual score factorability."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np

from audit_m1520_ursi_posting_surface import (
    file_signature,
    load_qrels,
    load_rankings,
    mean_fields,
    quality_metrics,
)
from audit_m1720_lexical_quotient_residual import (
    load_embedded_rows,
    safe_mean,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    dense_rankings,
    ordered_ids,
    overlap,
)


SCHEMA = 'm1721_clear_residual_factorability_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--bilinear-rank', type=int, default=32)
    parser.add_argument('--sparse-topk', type=int, default=4)
    parser.add_argument('--ridge-ratio', type=float, default=1.0e-3)
    parser.add_argument('--clearml-project', default='II42/M1721')
    parser.add_argument(
        '--clearml-task',
        default='m1721a-clear-residual-factorability-shared3',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1721] {message}', flush=True)


def rankings_to_signal(
    rankings: Sequence[Sequence[str]],
    doc_index: Mapping[str, int],
    *,
    depth: int,
) -> np.ndarray:
    output = np.zeros((len(rankings), len(doc_index)), dtype=np.float32)
    for query, ranking in enumerate(rankings):
        for offset, doc_id in enumerate(ranking[:depth]):
            document = doc_index.get(doc_id)
            if document is None:
                continue
            output[query, document] = 1.0 / math.log2(offset + 2.0)
    return output


def ridge_map(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    ratio: float,
) -> tuple[np.ndarray, float]:
    if features.ndim != 2 or targets.ndim != 2:
        raise ValueError('ridge inputs must be matrices')
    if len(features) != len(targets):
        raise ValueError('ridge feature and target rows differ')
    if ratio <= 0.0:
        raise ValueError('ridge ratio must be positive')
    values = features.astype(np.float64)
    target_values = targets.astype(np.float64)
    gram = values.T @ values
    scale = float(np.trace(gram)) / max(gram.shape[0], 1)
    regularization = max(ratio * scale, 1.0e-12)
    system = gram + regularization * np.eye(gram.shape[0])
    solution = np.linalg.solve(system, values.T @ target_values)
    return solution.astype(np.float32), regularization


def rank_truncate(
    matrix: np.ndarray,
    rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if rank <= 0 or rank > min(matrix.shape):
        raise ValueError('invalid factor rank')
    left, singular, right_t = np.linalg.svd(
        matrix.astype(np.float64),
        full_matrices=False,
    )
    truncated = (
        (left[:, :rank] * singular[:rank][None, :])
        @ right_t[:rank]
    )
    return (
        truncated.astype(np.float32),
        left[:, :rank].astype(np.float32),
        singular[:rank].astype(np.float32),
        right_t[:rank].astype(np.float32),
    )


def topk_rows(matrix: np.ndarray, active: int) -> np.ndarray:
    if active <= 0:
        return np.zeros_like(matrix)
    if active >= matrix.shape[1]:
        return matrix.copy()
    selected = np.argpartition(np.abs(matrix), -active, axis=1)[:, -active:]
    output = np.zeros_like(matrix)
    rows = np.arange(len(matrix))[:, None]
    output[rows, selected] = matrix[rows, selected]
    return output


def score_fit(target: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    left = target.astype(np.float64).ravel()
    right = predicted.astype(np.float64).ravel()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    cosine = float(left @ right) / denominator if denominator else 0.0
    centered = left - float(np.mean(left))
    total = float(centered @ centered)
    error = float(np.sum((left - right) ** 2))
    r2 = 1.0 - error / total if total else 0.0
    active = left > 0.0
    active_mean = float(np.mean(right[active])) if np.any(active) else 0.0
    inactive_mean = (
        float(np.mean(right[~active])) if np.any(~active) else 0.0
    )
    return {
        'cosine': cosine,
        'r2': r2,
        'rmse': math.sqrt(error / max(len(left), 1)),
        'active_density': float(np.mean(active)),
        'predicted_active_mean': active_mean,
        'predicted_inactive_mean': inactive_mean,
        'active_margin': active_mean - inactive_mean,
    }


def singular_spectrum(matrix: np.ndarray, rank: int) -> dict[str, float]:
    singular = np.linalg.svd(
        matrix.astype(np.float64),
        full_matrices=False,
        compute_uv=False,
    )
    energy = singular * singular
    total = float(np.sum(energy))
    cumulative = np.cumsum(energy) / total if total else energy

    def effective(threshold: float) -> int:
        for index, value in enumerate(cumulative):
            if value >= threshold:
                return index + 1
        return len(cumulative)

    return {
        'rank32_energy': float(cumulative[min(rank, len(cumulative)) - 1])
        if len(cumulative)
        else 0.0,
        'effective_rank_90': float(effective(0.90)),
        'effective_rank_95': float(effective(0.95)),
    }


def matrix_rankings(
    scores: np.ndarray,
    doc_ids: Sequence[str],
    *,
    limit: int,
) -> list[list[str]]:
    indices = np.arange(len(doc_ids), dtype=np.int64)
    return [
        ordered_ids(doc_ids, indices, row, limit=limit)
        for row in scores
    ]


def evaluate_prediction(
    prediction: np.ndarray,
    *,
    teacher: np.ndarray,
    bm25_signal: np.ndarray,
    target_rankings: Sequence[Sequence[str]],
    dense_rankings_rows: Sequence[Sequence[str]],
    bm25_rankings_rows: Sequence[Sequence[str]],
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: Mapping[str, dict[str, float]],
    candidate_k: int,
) -> dict[str, Any]:
    combined = bm25_signal + np.maximum(prediction, 0.0)
    predicted_rankings = matrix_rankings(
        combined,
        doc_ids,
        limit=candidate_k,
    )
    overlaps = []
    candidate_overlaps = []
    added_recoveries = []
    quality = []
    target_quality = []
    for query_id, predicted, target, dense, bm25 in zip(
        query_ids,
        predicted_rankings,
        target_rankings,
        dense_rankings_rows,
        bm25_rankings_rows,
        strict=True,
    ):
        overlaps.append(overlap(predicted, target, 100))
        candidate_overlaps.append(overlap(predicted, target, candidate_k))
        added = set(dense[:candidate_k]) - set(bm25[:candidate_k])
        added_recoveries.append(
            len(set(predicted[:candidate_k]) & added) / max(len(added), 1)
        )
        quality.append(
            quality_metrics(predicted, set(predicted), qrels[query_id])
        )
        target_quality.append(
            quality_metrics(target, set(target), qrels[query_id])
        )
    return {
        'score_fit': score_fit(teacher, prediction),
        'target_overlap_at_100': safe_mean(overlaps),
        'target_overlap_at_1000': safe_mean(candidate_overlaps),
        'dense_minus_bm25_recovery': safe_mean(added_recoveries),
        'quality': mean_fields(quality),
        'target_quality': mean_fields(target_quality),
    }


def load_surface(
    dataset: str,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    dataset_root = args.data_root / dataset
    reference_root = args.reference_root / dataset
    doc_path = dataset_root / 'documents.jsonl'
    query_path = dataset_root / 'queries.jsonl'
    qrel_path = reference_root / 'quality_qrels.json'
    bm25_path = reference_root / 'bm25_rankings.jsonl'
    doc_ids, _doc_texts, documents = load_embedded_rows(doc_path)
    all_query_ids, _query_texts, all_queries = load_embedded_rows(query_path)
    qrels = load_qrels(qrel_path, dataset)
    selected = [
        index
        for index, query_id in enumerate(all_query_ids)
        if query_id in qrels
    ]
    query_ids = [all_query_ids[index] for index in selected]
    queries = all_queries[selected]
    bm25_map = load_rankings(bm25_path, dataset)
    bm25_rows = [bm25_map[query_id] for query_id in query_ids]
    dense_rows = dense_rankings(
        documents,
        queries,
        doc_ids,
        limit=args.candidate_k,
    )
    doc_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    dense_signal = rankings_to_signal(
        dense_rows,
        doc_index,
        depth=args.candidate_k,
    )
    bm25_signal = rankings_to_signal(
        bm25_rows,
        doc_index,
        depth=args.candidate_k,
    )
    teacher = np.maximum(dense_signal - bm25_signal, 0.0)
    target = bm25_signal + teacher
    target_rankings = matrix_rankings(
        target,
        doc_ids,
        limit=args.candidate_k,
    )
    document_map, document_regularization = ridge_map(
        documents,
        teacher.T,
        ratio=args.ridge_ratio,
    )
    query_weights = document_map.T
    document_projection = query_weights @ documents.T
    free_left, free_singular, free_right = np.linalg.svd(
        teacher.astype(np.float64),
        full_matrices=False,
    )
    rank = min(args.bilinear_rank, len(free_singular))
    free_reconstruction = (
        (free_left[:, :rank] * free_singular[:rank][None, :])
        @ free_right[:rank]
    ).astype(np.float32)
    common = {
        'teacher': teacher,
        'bm25_signal': bm25_signal,
        'target_rankings': target_rankings,
        'dense_rankings_rows': dense_rows,
        'bm25_rankings_rows': bm25_rows,
        'query_ids': query_ids,
        'doc_ids': doc_ids,
        'qrels': qrels,
        'candidate_k': args.candidate_k,
    }
    return {
        'dataset': dataset,
        'documents': documents,
        'queries': queries,
        'query_weights': query_weights,
        'input_identities': {
            'documents': file_signature(doc_path),
            'queries': file_signature(query_path),
            'qrels': file_signature(qrel_path),
            'bm25_rankings': file_signature(bm25_path),
        },
        'teacher_spectrum': singular_spectrum(teacher, args.bilinear_rank),
        'document_regularization': document_regularization,
        'free_rank32': evaluate_prediction(
            free_reconstruction,
            **common,
        ),
        'document_projection': evaluate_prediction(
            document_projection,
            **common,
        ),
        '_common': common,
    }


def sparse_bilinear_scores(
    queries: np.ndarray,
    documents: np.ndarray,
    left: np.ndarray,
    singular: np.ndarray,
    right_t: np.ndarray,
    *,
    active: int,
) -> tuple[np.ndarray, dict[str, float]]:
    root = np.sqrt(np.maximum(singular, 0.0))
    query_factors = (queries @ left) * root[None, :]
    document_factors = (documents @ right_t.T) * root[None, :]
    sparse_queries = topk_rows(query_factors, active)
    sparse_documents = topk_rows(document_factors, active)
    document_frequency = np.count_nonzero(sparse_documents, axis=0)
    return sparse_queries @ sparse_documents.T, {
        'dimensions': float(document_factors.shape[1]),
        'query_active_mean': float(
            np.mean(np.count_nonzero(sparse_queries, axis=1))
        ),
        'document_active_mean': float(
            np.mean(np.count_nonzero(sparse_documents, axis=1))
        ),
        'max_df_ratio': float(np.max(document_frequency))
        / len(documents),
        'p99_df_ratio': float(np.percentile(document_frequency, 99))
        / len(documents),
    }


def run_lodo(
    surfaces: Sequence[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    output = []
    for heldout in surfaces:
        training = [row for row in surfaces if row is not heldout]
        train_queries = np.concatenate(
            [row['queries'] for row in training],
            axis=0,
        )
        train_weights = np.concatenate(
            [row['query_weights'] for row in training],
            axis=0,
        )
        transform, query_regularization = ridge_map(
            train_queries,
            train_weights,
            ratio=args.ridge_ratio,
        )
        truncated, left, singular, right_t = rank_truncate(
            transform,
            args.bilinear_rank,
        )
        full_prediction = (
            heldout['queries'] @ transform @ heldout['documents'].T
        )
        rank_prediction = (
            heldout['queries'] @ truncated @ heldout['documents'].T
        )
        sparse_prediction, sparse_source = sparse_bilinear_scores(
            heldout['queries'],
            heldout['documents'],
            left,
            singular,
            right_t,
            active=args.sparse_topk,
        )
        common = heldout['_common']
        output.append(
            {
                'dataset': heldout['dataset'],
                'training_datasets': [row['dataset'] for row in training],
                'query_regularization': query_regularization,
                'transform_rank32_energy': float(
                    np.sum(singular.astype(np.float64) ** 2)
                    / max(
                        np.sum(
                            np.linalg.svd(
                                transform.astype(np.float64),
                                compute_uv=False,
                            )
                            ** 2
                        ),
                        1.0e-20,
                    )
                ),
                'full_bilinear': evaluate_prediction(
                    full_prediction,
                    **common,
                ),
                'rank32_bilinear': evaluate_prediction(
                    rank_prediction,
                    **common,
                ),
                'topk4_bilinear': evaluate_prediction(
                    sparse_prediction,
                    **common,
                ),
                'topk4_source': sparse_source,
            }
        )
    return output


def add_gates(
    surfaces: Sequence[dict[str, Any]],
    lodo: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    free_rows = []
    document_rows = []
    lodo_rows = []
    for surface, heldout in zip(surfaces, lodo, strict=True):
        free = surface['free_rank32']
        document = surface['document_projection']
        rank32 = heldout['rank32_bilinear']
        target_cub = rank32['target_quality']['candidate_upper_bound']
        free_row = {
            'dataset': surface['dataset'],
            'overlap_pass': free['target_overlap_at_100'] >= 0.95,
            'recovery_pass': free['dense_minus_bm25_recovery'] >= 0.90,
        }
        free_row['pass'] = free_row['overlap_pass'] and free_row[
            'recovery_pass'
        ]
        free_rows.append(free_row)
        document_row = {
            'dataset': surface['dataset'],
            'overlap_pass': document['target_overlap_at_100'] >= 0.90,
            'recovery_pass': document['dense_minus_bm25_recovery'] >= 0.90,
        }
        document_row['pass'] = document_row['overlap_pass'] and document_row[
            'recovery_pass'
        ]
        document_rows.append(document_row)
        lodo_row = {
            'dataset': surface['dataset'],
            'overlap_pass': rank32['target_overlap_at_100'] >= 0.85,
            'recovery_pass': rank32['dense_minus_bm25_recovery'] >= 0.80,
            'cosine_pass': rank32['score_fit']['cosine'] >= 0.70,
            'cub_pass': rank32['quality']['candidate_upper_bound']
            >= 0.95 * target_cub,
        }
        lodo_row['pass'] = all(
            value
            for key, value in lodo_row.items()
            if key.endswith('_pass')
        )
        lodo_rows.append(lodo_row)
    return {
        'free_rank32_capacity': {
            'dataset_passes': sum(row['pass'] for row in free_rows),
            'pass': sum(row['pass'] for row in free_rows) >= 2,
            'datasets': free_rows,
        },
        'document_observability': {
            'dataset_passes': sum(row['pass'] for row in document_rows),
            'pass': sum(row['pass'] for row in document_rows) >= 2,
            'datasets': document_rows,
        },
        'lodo_transcodability': {
            'dataset_passes': sum(row['pass'] for row in lodo_rows),
            'pass': sum(row['pass'] for row in lodo_rows) >= 2,
            'datasets': lodo_rows,
        },
    }


def decide(gates: Mapping[str, Any]) -> str:
    if not gates['free_rank32_capacity']['pass']:
        return 'stop_m1721_residual_not_compact'
    if not gates['document_observability']['pass']:
        return 'stop_m1721_document_unobservable'
    if not gates['lodo_transcodability']['pass']:
        return 'stop_m1721_lodo_unobservable'
    return 'authorize_m1722_balanced_residual_source'


def public_surface(surface: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in surface.items()
        if not key.startswith('_')
        and key not in {'documents', 'queries', 'query_weights'}
    }


def macro_lodo(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for name in ('full_bilinear', 'rank32_bilinear', 'topk4_bilinear'):
        variants = [row[name] for row in rows]
        output[name] = {
            'score_cosine': statistics.fmean(
                variant['score_fit']['cosine'] for variant in variants
            ),
            'target_overlap_at_100': statistics.fmean(
                variant['target_overlap_at_100'] for variant in variants
            ),
            'dense_minus_bm25_recovery': statistics.fmean(
                variant['dense_minus_bm25_recovery']
                for variant in variants
            ),
            'quality': mean_fields(
                [variant['quality'] for variant in variants]
            ),
        }
    return output


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1721 CLEAR-Style Residual Factorability Report',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Gates',
        '',
        '| Gate | Passes | Result |',
        '| --- | ---: | --- |',
    ]
    for name in (
        'free_rank32_capacity',
        'document_observability',
        'lodo_transcodability',
    ):
        gate = payload['gates'][name]
        lines.append(
            f"| {name} | {gate['dataset_passes']}/3 | {gate['pass']} |"
        )
    lines.extend(
        [
            '',
            '## Leave-One-Dataset-Out Result',
            '',
            '| Dataset | Variant | Score cosine | Target O@100 | '
            'Dense-BM25 recovery | NDCG@10 | MAP@100 | Recall@100 | '
            'CUB | Max DF |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in payload['lodo']:
        for name in ('full_bilinear', 'rank32_bilinear', 'topk4_bilinear'):
            variant = row[name]
            quality = variant['quality']
            max_df = (
                row['topk4_source']['max_df_ratio']
                if name == 'topk4_bilinear'
                else 1.0
            )
            lines.append(
                f"| {row['dataset']} | {name} | "
                f"{variant['score_fit']['cosine']:.6f} | "
                f"{variant['target_overlap_at_100']:.6f} | "
                f"{variant['dense_minus_bm25_recovery']:.6f} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | {max_df:.6f} |"
            )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            payload['interpretation'],
            '',
            'The free and document-projection rows are capacity diagnostics.',
            'Only the LODO row tests cross-corpus text transcodability. Qrels',
            'were used for evaluation only.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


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
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def main() -> None:
    args = parse_args()
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    names = [value.strip() for value in args.datasets.split(',') if value.strip()]
    if names != ['nfcorpus', 'scifact', 'fiqa']:
        raise ValueError('M1721 requires the locked shared3 dataset order')
    if (
        args.candidate_k != 1000
        or args.bilinear_rank != 32
        or args.sparse_topk != 4
        or args.ridge_ratio != 1.0e-3
    ):
        raise ValueError('M1721 fixed contract parameters changed')
    task = init_clearml(args)
    surfaces = []
    for dataset in names:
        log(f'loading and projecting dataset={dataset}')
        surfaces.append(load_surface(dataset, args=args))
    lodo = run_lodo(surfaces, args=args)
    gates = add_gates(surfaces, lodo)
    decision = decide(gates)
    if decision == 'authorize_m1722_balanced_residual_source':
        interpretation = (
            'The qrels-free residual is compact, observable from frozen BGE, '
            'and transfers across held-out corpora. M1722 may test a balanced '
            '4K+ deterministic posting source; no text training is yet allowed.'
        )
    elif decision == 'stop_m1721_residual_not_compact':
        interpretation = (
            'Even a free rank-32 factor cannot retain the max(BM25, dense) '
            'residual target. Stop this teacher without model training.'
        )
    elif decision == 'stop_m1721_document_unobservable':
        interpretation = (
            'The compact residual exists as a score field but document BGE '
            'vectors cannot represent it. Stop before query training.'
        )
    else:
        interpretation = (
            'Document-side residual capacity exists, but one global bilinear '
            'transform does not transfer to a held-out corpus. The teacher is '
            'relational/corpus-specific rather than a deployable shared head.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only',
        'surfaces': [public_surface(surface) for surface in surfaces],
        'lodo': lodo,
        'macro': macro_lodo(lodo),
        'gates': gates,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1721-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
