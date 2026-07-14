#!/usr/bin/env python3
"""Build one frozen M1914 Granite surface for an unseen M1934 corpus."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from scipy import sparse


SCHEMA = 'm1934_granite_unseen_transfer_surface_v1'
PARTIAL_SCHEMA = 'm1934_granite_unseen_transfer_partial_v1'
TRAIN_SCHEMA = 'm1914_granite_fixed_support_calibrator_v1'
MODEL_REVISION = 'ad82b1fd09541c998c8d45045d601c51fdb8a9b7'
VOCABULARY_SIZE = 50_265
DOCUMENT_ACTIVE_DIMS = 192
QUERY_ACTIVE_DIMS = 50
MAX_LENGTH = 512


@dataclass(frozen=True)
class TextRow:
    row_id: str
    text: str


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'sha256': digest.hexdigest(),
        'size': stat.st_size,
    }


def iter_text_rows(
    path: Path,
    *,
    dataset: str,
    kind: str,
    allow_empty: bool = False,
) -> Iterator[TextRow]:
    if kind not in {'d', 'q'}:
        raise ValueError(f'unsupported row kind: {kind}')
    prefix = f'beir15:{dataset}:{kind}:'
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            row_id = str(payload.get('id') or payload.get('query_id') or '')
            text = str(
                payload.get('text') or payload.get('text_content') or ''
            ).strip()
            if not row_id:
                raise ValueError(f'{path}:{line_number}: missing row ID')
            if not text and not allow_empty:
                raise ValueError(f'{path}:{line_number}: empty row text')
            yield TextRow(row_id=row_id.removeprefix(prefix), text=text)


def load_qrels(path: Path, dataset: str) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    raw = payload.get('qrels', payload) if isinstance(payload, dict) else None
    if not isinstance(raw, dict):
        raise ValueError(f'{path}: qrels must be an object')
    query_prefix = f'beir15:{dataset}:q:'
    document_prefix = f'beir15:{dataset}:d:'
    return {
        str(query_id).removeprefix(query_prefix): {
            str(document_id).removeprefix(document_prefix): float(relevance)
            for document_id, relevance in values.items()
        }
        for query_id, values in raw.items()
    }


def load_calibrator(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    summary = json.loads(
        (root / 'summary.json').read_text(encoding='utf-8')
    )
    if summary.get('schema') != TRAIN_SCHEMA:
        raise ValueError('invalid M1914 calibration summary')
    if summary.get('decision') != 'authorize_complete_fiqa_fixed_support_replay':
        raise ValueError('M1914 calibration is not authorized')
    artifact_name = summary.get('selected_artifact')
    if not artifact_name:
        raise ValueError('M1914 selected calibrator is missing')
    artifact = np.load(root / artifact_name)
    branch = str(artifact['branch'].item())
    if branch != summary.get('selected_branch'):
        raise ValueError('M1914 selected branch mismatch')
    term_log_scale = artifact['term_log_scale'].astype(np.float32)
    if term_log_scale.shape != (VOCABULARY_SIZE,):
        raise ValueError('M1914 term scale shape mismatch')
    return summary, {
        'branch': branch,
        'gamma_document': float(artifact['gamma_document']),
        'gamma_query': float(artifact['gamma_query']),
        'score_scale': float(artifact['score_scale']),
        'term_log_scale': term_log_scale,
    }


def transform_surface(
    matrix: sparse.csr_matrix,
    *,
    gamma: float,
    term_log_scale: np.ndarray,
    global_scale: float,
) -> sparse.csr_matrix:
    if not 0.5 <= gamma <= 2.0:
        raise ValueError('M1914 gamma is outside the contract')
    if not np.isfinite(term_log_scale).all():
        raise ValueError('M1914 term scales are not finite')
    if float(np.abs(term_log_scale).max(initial=0.0)) > 1.000001:
        raise ValueError('M1914 term scales exceed the contract')
    if not np.isfinite(global_scale) or global_scale <= 0.0:
        raise ValueError('M1914 global scale is invalid')
    transformed = matrix.copy().astype(np.float32)
    original_indices = transformed.indices.copy()
    original_indptr = transformed.indptr.copy()
    term_scale = np.exp(0.5 * term_log_scale[transformed.indices])
    transformed.data = (
        np.power(transformed.data, gamma, dtype=np.float32)
        * term_scale
        * global_scale
    ).astype(np.float32, copy=False)
    transformed.eliminate_zeros()
    if not np.array_equal(transformed.indices, original_indices):
        raise RuntimeError('M1914 transform changed support indices')
    if not np.array_equal(transformed.indptr, original_indptr):
        raise RuntimeError('M1914 transform changed row support')
    return transformed


def load_model(model_path: Path, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    model = (
        AutoModelForMaskedLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
        )
        .to(device)
        .eval()
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


def batched(rows: Sequence[TextRow], size: int) -> Iterator[list[TextRow]]:
    for offset in range(0, len(rows), size):
        yield list(rows[offset : offset + size])


@torch.inference_mode()
def encode_sparse_rows(
    rows: Sequence[TextRow],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int,
    active_dims: int,
    progress_every: int,
) -> sparse.csr_matrix:
    row_indices: list[np.ndarray] = []
    row_values: list[np.ndarray] = []
    indptr = [0]
    completed = 0
    for batch in batched(rows, batch_size):
        encoded = tokenizer(
            [row.text for row in batch],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt',
        )
        inputs = {key: value.to(device) for key, value in encoded.items()}
        logits = model(**inputs).logits
        mask = inputs['attention_mask'].unsqueeze(-1).to(logits.dtype)
        pooled = logits.mul(mask).relu_().log1p_().amax(dim=1)
        values, indices = torch.topk(pooled, k=active_dims, dim=1)
        for row_value, row_index in zip(
            values.float().cpu(),
            indices.cpu(),
            strict=True,
        ):
            keep = row_value > 0.0
            dimensions = row_index[keep].numpy().astype(np.int32, copy=False)
            impacts = row_value[keep].numpy().astype(np.float32, copy=False)
            order = np.argsort(dimensions)
            row_indices.append(dimensions[order])
            row_values.append(impacts[order])
            indptr.append(indptr[-1] + int(keep.sum()))
        completed += len(batch)
        if completed % progress_every < len(batch) or completed == len(rows):
            print(
                f'[m1934-surface] encoded={completed}/{len(rows)} '
                f'active_dims={active_dims}',
                flush=True,
            )
    matrix = sparse.csr_matrix(
        (
            np.concatenate(row_values)
            if row_values
            else np.empty(0, dtype=np.float32),
            np.concatenate(row_indices)
            if row_indices
            else np.empty(0, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(rows), VOCABULARY_SIZE),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return matrix


def sparse_statistics(matrix: sparse.csr_matrix) -> dict[str, float | int]:
    row_nonzeros = np.diff(matrix.indptr)
    frequencies = np.diff(matrix.tocsc().indptr)
    return {
        'active_vocabulary': int(np.count_nonzero(frequencies)),
        'max_df_ratio': float(frequencies.max() / matrix.shape[0]),
        'mean_nonzero': float(row_nonzeros.mean()),
        'nonzeros': int(matrix.nnz),
        'p95_nonzero': float(np.quantile(row_nonzeros, 0.95)),
        'rows': matrix.shape[0],
        'vocabulary': matrix.shape[1],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--calibration-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--document-batch-size', type=int, default=8)
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--progress-every', type=int, default=1000)
    return parser.parse_args()


def prepare_staging(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {output_dir}')
    staging = output_dir.with_name(f'{output_dir.name}.partial')
    marker = staging / 'partial.json'
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding='utf-8'))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f'unowned M1934 staging: {staging}') from exc
        if (
            payload.get('schema') != PARTIAL_SCHEMA
            or payload.get('target') != str(output_dir.resolve())
        ):
            raise RuntimeError(f'invalid M1934 staging marker: {marker}')
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {
                'schema': PARTIAL_SCHEMA,
                'target': str(output_dir.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
        + '\n',
        encoding='utf-8',
    )
    return staging


def validate_args(args: argparse.Namespace) -> None:
    if not args.dataset.strip():
        raise ValueError('dataset must not be empty')
    if args.candidate_k != 1000:
        raise ValueError('M1934 candidate-k is locked to 1000')
    if args.document_batch_size <= 0 or args.query_batch_size <= 0:
        raise ValueError('batch sizes must be positive')
    if args.progress_every <= 0:
        raise ValueError('progress-every must be positive')
    for path in (
        args.model_path / 'config.json',
        args.model_path / 'model.safetensors',
        args.documents,
        args.queries,
        args.qrels,
        args.calibration_root / 'summary.json',
        args.calibration_root / 'selected_calibrator.npz',
    ):
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(path)


def save_surface(
    output_dir: Path,
    *,
    dataset: str,
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    document_ids: list[str],
    query_ids: list[str],
    qrels: dict[str, dict[str, float]],
    quality: dict[str, float],
    inputs: dict[str, Any],
    calibration_summary: dict[str, Any],
) -> None:
    sparse.save_npz(
        output_dir / f'{dataset}.documents.npz',
        documents,
        compressed=True,
    )
    sparse.save_npz(
        output_dir / f'{dataset}.queries.npz',
        queries,
        compressed=True,
    )
    (output_dir / f'{dataset}.document_ids.txt').write_text(
        '\n'.join(document_ids) + '\n',
        encoding='utf-8',
    )
    (output_dir / f'{dataset}.query_ids.txt').write_text(
        '\n'.join(query_ids) + '\n',
        encoding='utf-8',
    )
    (output_dir / f'{dataset}.quality_qrels.json').write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    payload = {
        'calibration': calibration_summary,
        'candidate_k': 1000,
        'dataset': dataset,
        'inputs': inputs,
        'model_revision': MODEL_REVISION,
        'qrels_usage': 'evaluation_only_after_frozen_transform',
        'quality': quality,
        'schema': SCHEMA,
        'selection_surface': 'm1914_query_disjoint_msmarco_teacher_rows',
        'support_changed': False,
        'surface': {
            'documents': sparse_statistics(documents),
            'queries': sparse_statistics(queries),
        },
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    validate_args(args)
    dataset = args.dataset.strip()
    calibration_summary, calibrator = load_calibrator(args.calibration_root)
    documents = list(iter_text_rows(
        args.documents,
        dataset=dataset,
        kind='d',
        allow_empty=True,
    ))
    all_queries = list(iter_text_rows(
        args.queries,
        dataset=dataset,
        kind='q',
    ))
    qrels = load_qrels(args.qrels, dataset)
    queries = [row for row in all_queries if row.row_id in qrels]
    if not documents or not queries:
        raise ValueError(f'empty M1934 dataset: {dataset}')
    print(
        f'[m1934-surface] dataset={dataset} documents={len(documents)} '
        f'queries={len(queries)}',
        flush=True,
    )

    device = torch.device(args.device)
    tokenizer, model = load_model(args.model_path, device)
    document_surface = encode_sparse_rows(
        documents,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.document_batch_size,
        active_dims=DOCUMENT_ACTIVE_DIMS,
        progress_every=args.progress_every,
    )
    query_surface = encode_sparse_rows(
        queries,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.query_batch_size,
        active_dims=QUERY_ACTIVE_DIMS,
        progress_every=args.progress_every,
    )
    calibrated_documents = transform_surface(
        document_surface,
        gamma=calibrator['gamma_document'],
        term_log_scale=calibrator['term_log_scale'],
        global_scale=1.0,
    )
    calibrated_queries = transform_surface(
        query_surface,
        gamma=calibrator['gamma_query'],
        term_log_scale=calibrator['term_log_scale'],
        global_scale=calibrator['score_scale'],
    )
    document_ids = [row.row_id for row in documents]
    query_ids = [row.row_id for row in queries]
    staging = prepare_staging(args.output_dir)
    save_surface(
        staging,
        dataset=dataset,
        documents=calibrated_documents,
        queries=calibrated_queries,
        document_ids=document_ids,
        query_ids=query_ids,
        qrels=qrels,
        quality={},
        inputs={
            'documents': file_signature(args.documents),
            'qrels': file_signature(args.qrels),
            'queries': file_signature(args.queries),
        },
        calibration_summary=calibration_summary,
    )
    (staging / 'partial.json').unlink()
    staging.rename(args.output_dir)
    print(
        f'[m1934-surface] complete dataset={dataset} '
        f'postings={calibrated_documents.nnz}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
