#!/usr/bin/env python3
"""Audit M1690 teachers on the complete stored candidate surface."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA = 'm1690_full_candidate_teacher_observability_v1'
GTE_CODE_REVISION = '40ced75c3017eb27626c9d4ea981bde21a2662f4'
STAGES = ('canary', 'intermediate', 'formal')


@dataclass(frozen=True)
class CandidateRow:
    source_index: int
    query_id: str
    query: str
    document_ids: tuple[str, ...]
    documents: tuple[str, ...]
    cross_scores: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--artifact-summary', type=Path, required=True)
    parser.add_argument('--student-model-path', type=Path, required=True)
    parser.add_argument('--dense-teacher-path', type=Path, required=True)
    parser.add_argument('--sparse-teacher-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, default='canary')
    parser.add_argument('--row-offset', type=int, default=0)
    parser.add_argument('--row-limit', type=int, default=64)
    parser.add_argument('--candidate-count', type=int, default=100)
    parser.add_argument('--max-seq-length', type=int, default=512)
    parser.add_argument('--dense-batch-size', type=int, default=32)
    parser.add_argument('--sparse-batch-size', type=int, default=4)
    parser.add_argument('--score-scale', type=float, default=30.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1690')
    parser.add_argument('--clearml-task', default='m1690-s1-teacher-canary')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1690-s1] {message}', flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def source_signature(path: Path) -> dict[str, Any]:
    return {
        'path': str(path.resolve()),
        'size': path.stat().st_size,
        'sha256': sha256_file(path),
    }


def load_rows(
    path: Path,
    *,
    offset: int,
    limit: int,
    candidate_count: int,
) -> list[CandidateRow]:
    import pyarrow.parquet as parquet

    if offset < 0 or limit <= 0:
        raise ValueError('row offset and limit are invalid')
    rows = []
    source_index = 0
    columns = ('source_index', 'query_id', 'query', 'doc_ids', 'docs', 'scores')
    for batch in parquet.ParquetFile(path).iter_batches(
        batch_size=256,
        columns=list(columns),
    ):
        values = batch.to_pydict()
        for row_offset in range(batch.num_rows):
            if source_index < offset:
                source_index += 1
                continue
            if len(rows) >= limit:
                return rows
            documents = tuple(str(value) for value in values['docs'][row_offset])
            document_ids = tuple(
                str(value) for value in values['doc_ids'][row_offset]
            )
            scores = tuple(float(value) for value in values['scores'][row_offset])
            lengths = {len(documents), len(document_ids), len(scores)}
            if lengths != {candidate_count}:
                raise ValueError(
                    f'candidate mismatch at parquet row {source_index}: {lengths}'
                )
            rows.append(
                CandidateRow(
                    source_index=int(values['source_index'][row_offset]),
                    query_id=str(values['query_id'][row_offset]),
                    query=str(values['query'][row_offset]),
                    document_ids=document_ids,
                    documents=documents,
                    cross_scores=scores,
                )
            )
            source_index += 1
    if len(rows) != limit:
        raise ValueError(f'requested {limit} rows, found {len(rows)}')
    return rows


def unique_documents(
    rows: Sequence[CandidateRow],
) -> tuple[list[str], np.ndarray]:
    offsets: dict[str, int] = {}
    texts: dict[str, str] = {}
    documents = []
    candidate_offsets = np.empty(
        (len(rows), len(rows[0].documents)),
        dtype=np.int64,
    )
    for row_offset, row in enumerate(rows):
        for candidate_offset, (document_id, text) in enumerate(
            zip(row.document_ids, row.documents, strict=True)
        ):
            previous = texts.get(document_id)
            if previous is not None and previous != text:
                raise ValueError(f'inconsistent text for document {document_id}')
            document_offset = offsets.get(document_id)
            if document_offset is None:
                document_offset = len(documents)
                offsets[document_id] = document_offset
                texts[document_id] = text
                documents.append(text)
            candidate_offsets[row_offset, candidate_offset] = document_offset
    return documents, candidate_offsets


def minmax_rows(values: np.ndarray, scale: float = 30.0) -> np.ndarray:
    if values.ndim != 2:
        raise ValueError('score matrix must be two-dimensional')
    minima = values.min(axis=1, keepdims=True)
    maxima = values.max(axis=1, keepdims=True)
    return (values - minima) / (maxima - minima + 1.0e-6) * scale


def softmax_rows(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def mean_kl(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference_prob = softmax_rows(reference)
    candidate_prob = softmax_rows(candidate)
    epsilon = 1.0e-12
    values = reference_prob * (
        np.log(reference_prob + epsilon) - np.log(candidate_prob + epsilon)
    )
    return float(values.sum(axis=1).mean())


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind='mergesort')
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def row_spearman(left: np.ndarray, right: np.ndarray) -> float:
    values = []
    for left_row, right_row in zip(left, right, strict=True):
        left_rank = average_ranks(left_row)
        right_rank = average_ranks(right_row)
        if np.std(left_rank) < 1.0e-8 or np.std(right_rank) < 1.0e-8:
            values.append(0.0)
        else:
            values.append(float(np.corrcoef(left_rank, right_rank)[0, 1]))
    return statistics.fmean(values)


def pairwise_agreement(reference: np.ndarray, candidate: np.ndarray) -> float:
    left, right = np.triu_indices(reference.shape[1], k=1)
    agreements = []
    for reference_row, candidate_row in zip(reference, candidate, strict=True):
        reference_sign = np.sign(reference_row[left] - reference_row[right])
        candidate_sign = np.sign(candidate_row[left] - candidate_row[right])
        agreements.append(float(np.mean(reference_sign == candidate_sign)))
    return statistics.fmean(agreements)


def scorer_metrics(
    values: np.ndarray,
    reference: np.ndarray,
    *,
    score_scale: float,
) -> dict[str, Any]:
    normalized = minmax_rows(values, score_scale)
    normalized_reference = minmax_rows(reference, score_scale)
    return {
        'top1_agreement': float(
            np.mean(np.argmax(values, axis=1) == np.argmax(reference, axis=1))
        ),
        'pairwise_agreement': pairwise_agreement(reference, values),
        'row_spearman': row_spearman(reference, values),
        'normalized_kl': mean_kl(normalized_reference, normalized),
        'finite': bool(np.isfinite(values).all()),
        'row_variance_mean': float(np.var(values, axis=1).mean()),
    }


def complementarity(
    student: np.ndarray,
    ensemble: np.ndarray,
    reference: np.ndarray,
) -> dict[str, Any]:
    reference_top = np.argmax(reference, axis=1)
    student_right = np.argmax(student, axis=1) == reference_top
    ensemble_right = np.argmax(ensemble, axis=1) == reference_top
    errors = ~student_right
    recovered = errors & ensemble_right
    new_errors = student_right & ~ensemble_right
    return {
        'student_top1_errors': int(errors.sum()),
        'student_errors_recovered': int(recovered.sum()),
        'student_error_recovery_ratio': float(
            recovered.sum() / max(int(errors.sum()), 1)
        ),
        'new_errors': int(new_errors.sum()),
        'net_recovered_rows': int(recovered.sum() - new_errors.sum()),
    }


def observability_gate(
    stage: str,
    metrics: Mapping[str, Mapping[str, Any]],
    recovery: Mapping[str, Any],
    surfaces: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    finite = all(bool(value['finite']) for value in metrics.values())
    nondegenerate = all(
        float(surface['queries']['mean_nonzero']) > 0.0
        and float(surface['documents']['mean_nonzero']) > 0.0
        for surface in surfaces.values()
    )
    integrity = finite and nondegenerate
    student = metrics['student_root']
    ensemble = metrics['ensemble']
    deltas = {
        'top1': float(ensemble['top1_agreement'] - student['top1_agreement']),
        'pairwise': float(
            ensemble['pairwise_agreement'] - student['pairwise_agreement']
        ),
        'spearman': float(ensemble['row_spearman'] - student['row_spearman']),
        'kl_reduction': float(
            student['normalized_kl'] - ensemble['normalized_kl']
        ),
    }
    dominated = (
        deltas['top1'] < 0.0
        and deltas['pairwise'] < 0.0
        and deltas['spearman'] < 0.0
        and deltas['kl_reduction'] < 0.0
    )
    formal_ordering = (
        deltas['top1'] >= 0.0
        and deltas['pairwise'] >= 0.0
        and deltas['spearman'] >= 0.0
        and deltas['kl_reduction'] >= 0.0
    )
    mechanism = (
        deltas['top1'] > 0.0
        or (
            float(recovery['student_error_recovery_ratio']) >= 0.05
            and int(recovery['new_errors'])
            <= int(recovery['student_errors_recovered'])
        )
    )
    if stage == 'canary':
        authorize = integrity
        decision = 'authorize_intermediate_observability'
    elif stage == 'intermediate':
        authorize = integrity and not dominated
        decision = 'authorize_formal_observability'
    else:
        authorize = integrity and formal_ordering and mechanism
        decision = 'authorize_paired_training'
    if not authorize:
        decision = f'stop_after_{stage}'
    return {
        'stage': stage,
        'finite': finite,
        'nondegenerate': nondegenerate,
        'integrity': integrity,
        'ensemble_deltas': deltas,
        'ensemble_pareto_dominated': dominated,
        'formal_ordering_pass': formal_ordering,
        'recovery_mechanism_pass': mechanism,
        'authorize_next_stage': authorize,
        'decision': decision,
    }


def sparse_surface_stats(matrix: Any) -> dict[str, Any]:
    nnz = np.diff(matrix.indptr)
    document_frequency = np.diff(matrix.tocsc().indptr)
    active = document_frequency[document_frequency > 0]
    means = np.asarray(matrix.mean(axis=0)).reshape(-1)
    return {
        'rows': int(matrix.shape[0]),
        'dimensions': int(matrix.shape[1]),
        'total_nonzero': int(matrix.nnz),
        'mean_nonzero': float(nnz.mean()),
        'p95_nonzero': float(np.quantile(nnz, 0.95)),
        'active_dimensions': int(len(active)),
        'max_df_ratio': float(active.max() / len(nnz)) if len(active) else 0.0,
        'flops': float(np.square(means).sum()),
    }


def load_sparse_model(path: Path, device: Any) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(
        path,
        local_files_only=True,
        torch_dtype=dtype,
    ).to(device).eval()
    return tokenizer, model


def masked_lm_logits(output: Any) -> Any:
    if hasattr(output, 'logits'):
        return output.logits
    if isinstance(output, tuple) and output:
        return output[0]
    raise TypeError(f'unsupported masked-LM output: {type(output)!r}')


def encode_sparse(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    device: Any,
    batch_size: int,
    max_length: int,
) -> Any:
    import torch
    from scipy import sparse

    indices = []
    values = []
    indptr = [0]
    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset:offset + batch_size]
            encoded = tokenizer(
                list(batch),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt',
            ).to(device)
            logits = masked_lm_logits(model(**encoded))
            logits.relu_().log1p_()
            mask = encoded['attention_mask'].unsqueeze(-1).bool()
            logits.masked_fill_(~mask, 0.0)
            pooled = logits.amax(dim=1).float().cpu()
            pooled[:, tokenizer.all_special_ids] = 0.0
            for row in pooled:
                active = torch.nonzero(row > 0.0, as_tuple=False).flatten()
                indices.append(active.numpy().astype(np.int32, copy=False))
                values.append(
                    row[active].numpy().astype(np.float32, copy=False)
                )
                indptr.append(indptr[-1] + len(active))
    all_indices = np.concatenate(indices) if indices else np.empty(0, np.int32)
    all_values = np.concatenate(values) if values else np.empty(0, np.float32)
    matrix = sparse.csr_matrix(
        (all_values, all_indices, np.asarray(indptr, dtype=np.int64)),
        shape=(len(texts), int(model.config.vocab_size)),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return matrix


def sparse_candidate_scores(
    queries: Any,
    documents: Any,
    candidate_offsets: np.ndarray,
) -> np.ndarray:
    output = np.empty(candidate_offsets.shape, dtype=np.float32)
    for row, offsets in enumerate(candidate_offsets):
        scores = documents[offsets] @ queries.getrow(row).T
        output[row] = scores.toarray().reshape(-1)
    return output


def run_sparse_scorer(
    model_path: Path,
    *,
    queries: Sequence[str],
    documents: Sequence[str],
    candidate_offsets: np.ndarray,
    device: Any,
    batch_size: int,
    max_length: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    import torch

    start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    tokenizer, model = load_sparse_model(model_path, device)
    query_matrix = encode_sparse(
        queries,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    document_matrix = encode_sparse(
        documents,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    scores = sparse_candidate_scores(
        query_matrix,
        document_matrix,
        candidate_offsets,
    )
    surfaces = {
        'queries': sparse_surface_stats(query_matrix),
        'documents': sparse_surface_stats(document_matrix),
    }
    runtime = {
        'seconds': time.monotonic() - start,
        'peak_cuda_bytes': (
            int(torch.cuda.max_memory_allocated()) if device.type == 'cuda' else 0
        ),
    }
    del model, query_matrix, document_matrix
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return scores, surfaces, runtime


def load_dense_model(path: Path, device: Any) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    model = AutoModel.from_pretrained(
        path,
        trust_remote_code=True,
        code_revision=GTE_CODE_REVISION,
        torch_dtype=dtype,
    ).to(device).eval()
    return tokenizer, model


def encode_dense(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    device: Any,
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    import torch

    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            encoded = tokenizer(
                list(texts[offset:offset + batch_size]),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt',
            ).to(device)
            output = model(**encoded)[0][:, 0]
            output = torch.nn.functional.normalize(output, p=2, dim=1)
            vectors.append(output.float().cpu())
    return torch.cat(vectors).numpy().astype(np.float32, copy=False)


def run_dense_scorer(
    model_path: Path,
    *,
    queries: Sequence[str],
    documents: Sequence[str],
    candidate_offsets: np.ndarray,
    device: Any,
    batch_size: int,
    max_length: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    import torch

    start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    tokenizer, model = load_dense_model(model_path, device)
    query_vectors = encode_dense(
        queries,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    document_vectors = encode_dense(
        documents,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    scores = np.empty(candidate_offsets.shape, dtype=np.float32)
    for row, offsets in enumerate(candidate_offsets):
        scores[row] = document_vectors[offsets] @ query_vectors[row]
    runtime = {
        'seconds': time.monotonic() - start,
        'peak_cuda_bytes': (
            int(torch.cuda.max_memory_allocated()) if device.type == 'cuda' else 0
        ),
    }
    del model, query_vectors, document_vectors
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return scores, runtime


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


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1690 Full-Candidate Teacher Observability',
        '',
        f"Decision: **{payload['gate']['decision']}**",
        '',
        '| Scorer | Top1 agreement | Pair agreement | Spearman | KL |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name in ('student_root', 'dense_teacher', 'sparse_teacher', 'ensemble'):
        row = payload['metrics'][name]
        lines.append(
            f'| {name} | {row["top1_agreement"]:.6f} | '
            f'{row["pairwise_agreement"]:.6f} | '
            f'{row["row_spearman"]:.6f} | '
            f'{row["normalized_kl"]:.6f} |'
        )
    lines.extend(
        [
            '',
            '## Complementarity',
            '',
            '```json',
            json.dumps(payload['complementarity'], indent=2, sort_keys=True),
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
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.candidate_count < 2:
        raise ValueError('candidate count must be at least two')
    args.output_dir.mkdir(parents=True)
    task = init_clearml(args)

    import torch

    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    rows = load_rows(
        args.data,
        offset=args.row_offset,
        limit=args.row_limit,
        candidate_count=args.candidate_count,
    )
    queries = [row.query for row in rows]
    documents, candidate_offsets = unique_documents(rows)
    cross_scores = np.asarray(
        [row.cross_scores for row in rows],
        dtype=np.float32,
    )
    log(
        f'stage={args.stage} rows={len(rows)} '
        f'unique_documents={len(documents)} candidates={cross_scores.size}'
    )

    student_scores, student_surface, student_runtime = run_sparse_scorer(
        args.student_model_path,
        queries=queries,
        documents=documents,
        candidate_offsets=candidate_offsets,
        device=device,
        batch_size=args.sparse_batch_size,
        max_length=args.max_seq_length,
    )
    log(f'student complete seconds={student_runtime["seconds"]:.1f}')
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

    ensemble_scores = 0.5 * (
        minmax_rows(dense_scores, args.score_scale)
        + minmax_rows(sparse_scores, args.score_scale)
    )
    scores = {
        'student_root': student_scores,
        'dense_teacher': dense_scores,
        'sparse_teacher': sparse_scores,
        'ensemble': ensemble_scores,
    }
    metrics = {
        name: scorer_metrics(
            matrix,
            cross_scores,
            score_scale=args.score_scale,
        )
        for name, matrix in scores.items()
    }
    recovery = complementarity(
        student_scores,
        ensemble_scores,
        cross_scores,
    )
    surfaces = {
        'student_root': student_surface,
        'sparse_teacher': sparse_surface,
    }
    gate = observability_gate(args.stage, metrics, recovery, surfaces)
    payload = {
        'schema': SCHEMA,
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'artifact_summary': source_signature(args.artifact_summary),
            'student_model_path': str(args.student_model_path.resolve()),
            'dense_teacher_path': str(args.dense_teacher_path.resolve()),
            'sparse_teacher_path': str(args.sparse_teacher_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
        },
        'sample': {
            'rows': len(rows),
            'candidates_per_row': args.candidate_count,
            'candidate_scores': int(cross_scores.size),
            'unique_documents': len(documents),
            'first_source_index': rows[0].source_index,
            'last_source_index': rows[-1].source_index,
        },
        'metrics': metrics,
        'complementarity': recovery,
        'surfaces': surfaces,
        'runtime': {
            'student_root': student_runtime,
            'sparse_teacher': sparse_runtime,
            'dense_teacher': dense_runtime,
        },
        'gate': gate,
    }
    np.savez_compressed(
        args.output_dir / 'teacher_scores.npz',
        source_indices=np.asarray([row.source_index for row in rows]),
        cross_scores=cross_scores,
        student_scores=student_scores,
        sparse_teacher_scores=sparse_scores,
        dense_teacher_scores=dense_scores,
        ensemble_scores=ensemble_scores,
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
        for name, values in metrics.items():
            for metric_name in (
                'top1_agreement',
                'pairwise_agreement',
                'row_spearman',
                'normalized_kl',
            ):
                logger.report_scalar(
                    metric_name,
                    name,
                    float(values[metric_name]),
                    0,
                )
        task.close()
    log(f'decision={gate["decision"]}')


if __name__ == '__main__':
    main()
