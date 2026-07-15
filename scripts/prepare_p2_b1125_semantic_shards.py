#!/usr/bin/env python3
"""Build a resumable, sharded M1914 semantic surface for P2.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch
from scipy import sparse


SCRIPT_DIR = Path(__file__).resolve().parent

from prepare_m1934_granite_transfer_surface import (  # noqa: E402
    DOCUMENT_ACTIVE_DIMS,
    MAX_LENGTH,
    MODEL_REVISION,
    QUERY_ACTIVE_DIMS,
    SCHEMA as LEGACY_SCHEMA,
    TRAIN_SCHEMA,
    VOCABULARY_SIZE,
    TextRow,
    encode_sparse_rows,
    file_signature,
    iter_text_rows,
    load_calibrator,
    load_model,
    load_qrels,
    transform_surface,
)


SCHEMA = 'p2_b1125_m1914_semantic_shards_v1'
STATE_SCHEMA = 'p2_b1125_m1914_semantic_shard_state_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--calibration-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--document-batch-size', type=int, default=4)
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--document-shard-size', type=int, default=20_000)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--progress-every', type=int, default=2_000)
    return parser.parse_args()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    os.replace(temporary, path)


def sha256_text(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def chunks(
    rows: Iterable[TextRow],
    size: int,
) -> Iterator[list[TextRow]]:
    pending: list[TextRow] = []
    for row in rows:
        pending.append(row)
        if len(pending) == size:
            yield pending
            pending = []
    if pending:
        yield pending


def sparse_statistics_from_shards(
    shard_paths: Sequence[Path],
) -> dict[str, float | int]:
    frequencies = np.zeros(VOCABULARY_SIZE, dtype=np.int64)
    row_lengths: list[np.ndarray] = []
    rows = 0
    nonzeros = 0
    for path in shard_paths:
        matrix = sparse.load_npz(path).tocsr()
        if matrix.shape[1] != VOCABULARY_SIZE:
            raise ValueError(f'unexpected semantic width: {path}')
        lengths = np.diff(matrix.indptr).astype(np.int32, copy=False)
        row_lengths.append(lengths)
        rows += matrix.shape[0]
        nonzeros += matrix.nnz
        np.add.at(frequencies, matrix.indices, 1)
    if rows <= 0:
        raise ValueError('semantic shards contain no rows')
    lengths = np.concatenate(row_lengths)
    return {
        'active_vocabulary': int(np.count_nonzero(frequencies)),
        'max_df_ratio': float(frequencies.max(initial=0) / rows),
        'mean_nonzero': float(nonzeros / rows),
        'nonzeros': int(nonzeros),
        'p95_nonzero': float(np.quantile(lengths, 0.95)),
        'rows': int(rows),
        'vocabulary': VOCABULARY_SIZE,
    }


def expected_contract(
    args: argparse.Namespace,
    calibration_summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        'calibration_schema': calibration_summary.get('schema'),
        'calibration_selected_artifact': calibration_summary.get(
            'selected_artifact',
        ),
        'calibration_selected_branch': calibration_summary.get(
            'selected_branch',
        ),
        'dataset': args.dataset,
        'document_active_dims': DOCUMENT_ACTIVE_DIMS,
        'document_batch_size': args.document_batch_size,
        'document_shard_size': args.document_shard_size,
        'inputs': {
            'documents': file_signature(args.documents),
            'qrels': file_signature(args.qrels),
            'queries': file_signature(args.queries),
        },
        'legacy_surface_schema': LEGACY_SCHEMA,
        'max_length': MAX_LENGTH,
        'model_revision': MODEL_REVISION,
        'query_active_dims': QUERY_ACTIVE_DIMS,
        'query_batch_size': args.query_batch_size,
        'schema': SCHEMA,
        'training_schema': TRAIN_SCHEMA,
        'vocabulary_size': VOCABULARY_SIZE,
    }


def validate_args(args: argparse.Namespace) -> None:
    if not args.dataset.strip():
        raise ValueError('dataset must not be empty')
    for value, name in (
        (args.document_batch_size, 'document-batch-size'),
        (args.query_batch_size, 'query-batch-size'),
        (args.document_shard_size, 'document-shard-size'),
        (args.progress_every, 'progress-every'),
    ):
        if value <= 0:
            raise ValueError(f'--{name} must be positive')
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


def shard_paths(output_dir: Path, shard_index: int) -> tuple[Path, Path]:
    stem = f'documents-{shard_index:06d}'
    return (
        output_dir / 'documents' / f'{stem}.npz',
        output_dir / 'documents' / f'{stem}.ids.txt',
    )


def verify_completed_shards(
    output_dir: Path,
    state: dict[str, Any],
) -> int:
    completed = 0
    for expected_index, shard in enumerate(state.get('shards', [])):
        if int(shard.get('index', -1)) != expected_index:
            raise ValueError('semantic shard indexes are not contiguous')
        matrix_path = output_dir / shard['matrix']
        ids_path = output_dir / shard['ids']
        if file_signature(matrix_path) != shard['matrix_signature']:
            raise ValueError(f'stale semantic shard matrix: {matrix_path}')
        if file_signature(ids_path) != shard['ids_signature']:
            raise ValueError(f'stale semantic shard IDs: {ids_path}')
        row_count = int(shard['row_count'])
        if sparse.load_npz(matrix_path).shape != (
            row_count,
            VOCABULARY_SIZE,
        ):
            raise ValueError(f'invalid semantic shard shape: {matrix_path}')
        completed += row_count
    if completed != int(state.get('completed_documents', 0)):
        raise ValueError('semantic shard completed row count mismatch')
    return completed


def open_state(
    args: argparse.Namespace,
    contract: dict[str, Any],
) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'documents').mkdir(exist_ok=True)
    state_path = args.output_dir / 'state.json'
    if not state_path.exists():
        state = {
            'completed_documents': 0,
            'contract': contract,
            'schema': STATE_SCHEMA,
            'shards': [],
        }
        atomic_write_json(state_path, state)
        return state
    state = json.loads(state_path.read_text(encoding='utf-8'))
    if state.get('schema') != STATE_SCHEMA:
        raise ValueError(f'unowned semantic shard state: {state_path}')
    if state.get('contract') != contract:
        raise ValueError(f'stale semantic shard state: {state_path}')
    verify_completed_shards(args.output_dir, state)
    return state


def write_shard(
    output_dir: Path,
    *,
    shard_index: int,
    rows: Sequence[TextRow],
    matrix: sparse.csr_matrix,
) -> dict[str, Any]:
    matrix_path, ids_path = shard_paths(output_dir, shard_index)
    matrix_temporary = matrix_path.with_suffix('.npz.partial')
    ids_temporary = ids_path.with_suffix('.txt.partial')
    with matrix_temporary.open('wb') as handle:
        sparse.save_npz(handle, matrix, compressed=True)
    ids = [row.row_id for row in rows]
    ids_temporary.write_text('\n'.join(ids) + '\n', encoding='utf-8')
    os.replace(matrix_temporary, matrix_path)
    os.replace(ids_temporary, ids_path)
    return {
        'first_id': ids[0],
        'ids': str(ids_path.relative_to(output_dir)),
        'ids_sha256': sha256_text(ids),
        'ids_signature': file_signature(ids_path),
        'index': shard_index,
        'last_id': ids[-1],
        'matrix': str(matrix_path.relative_to(output_dir)),
        'matrix_signature': file_signature(matrix_path),
        'nonzeros': int(matrix.nnz),
        'row_count': len(rows),
    }


def document_iterator(
    args: argparse.Namespace,
    *,
    skip: int,
) -> Iterator[TextRow]:
    rows = iter_text_rows(
        args.documents,
        dataset=args.dataset,
        kind='d',
        allow_empty=True,
    )
    for index, row in enumerate(rows):
        if index < skip:
            continue
        yield row


def prepare_queries(
    args: argparse.Namespace,
    *,
    calibrator: dict[str, Any],
    tokenizer: Any,
    model: Any,
    device: torch.device,
) -> dict[str, Any]:
    qrels = load_qrels(args.qrels, args.dataset)
    queries = [
        row
        for row in iter_text_rows(
            args.queries,
            dataset=args.dataset,
            kind='q',
        )
        if row.row_id in qrels
    ]
    if not queries:
        raise ValueError(f'{args.dataset}: no evaluable queries')
    matrix = encode_sparse_rows(
        queries,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.query_batch_size,
        active_dims=QUERY_ACTIVE_DIMS,
        progress_every=args.progress_every,
    )
    matrix = transform_surface(
        matrix,
        gamma=calibrator['gamma_query'],
        term_log_scale=calibrator['term_log_scale'],
        global_scale=calibrator['score_scale'],
    )
    matrix_path = args.output_dir / 'queries.npz'
    ids_path = args.output_dir / 'query_ids.txt'
    qrels_path = args.output_dir / 'quality_qrels.json'
    with matrix_path.with_suffix('.npz.partial').open('wb') as handle:
        sparse.save_npz(handle, matrix, compressed=True)
    os.replace(matrix_path.with_suffix('.npz.partial'), matrix_path)
    query_ids = [row.row_id for row in queries]
    ids_path.write_text('\n'.join(query_ids) + '\n', encoding='utf-8')
    qrels_path.write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return {
        'ids': str(ids_path.relative_to(args.output_dir)),
        'ids_signature': file_signature(ids_path),
        'matrix': str(matrix_path.relative_to(args.output_dir)),
        'matrix_signature': file_signature(matrix_path),
        'nonzeros': int(matrix.nnz),
        'qrels': str(qrels_path.relative_to(args.output_dir)),
        'qrels_signature': file_signature(qrels_path),
        'rows': len(query_ids),
    }


def main() -> int:
    args = parse_args()
    validate_args(args)
    calibration_summary, calibrator = load_calibrator(
        args.calibration_root,
    )
    contract = expected_contract(args, calibration_summary)
    manifest_path = args.output_dir / 'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('contract') != contract:
            raise ValueError(f'stale semantic shard manifest: {manifest_path}')
        print(
            f'[p2-semantic] reuse dataset={args.dataset} '
            f"documents={manifest['documents']['statistics']['rows']}",
            flush=True,
        )
        return 0

    state = open_state(args, contract)
    completed = verify_completed_shards(args.output_dir, state)
    device = torch.device(args.device)
    tokenizer, model = load_model(args.model_path, device)
    for rows in chunks(
        document_iterator(args, skip=completed),
        args.document_shard_size,
    ):
        shard_index = len(state['shards'])
        print(
            f'[p2-semantic] dataset={args.dataset} shard={shard_index} '
            f'start={completed} rows={len(rows)}',
            flush=True,
        )
        matrix = encode_sparse_rows(
            rows,
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=args.document_batch_size,
            active_dims=DOCUMENT_ACTIVE_DIMS,
            progress_every=args.progress_every,
        )
        matrix = transform_surface(
            matrix,
            gamma=calibrator['gamma_document'],
            term_log_scale=calibrator['term_log_scale'],
            global_scale=1.0,
        )
        shard = write_shard(
            args.output_dir,
            shard_index=shard_index,
            rows=rows,
            matrix=matrix,
        )
        state['shards'].append(shard)
        completed += len(rows)
        state['completed_documents'] = completed
        atomic_write_json(args.output_dir / 'state.json', state)
        print(
            f'[p2-semantic] committed shard={shard_index} '
            f'completed={completed}',
            flush=True,
        )
    if completed <= 0:
        raise ValueError(f'{args.dataset}: no documents')

    queries = prepare_queries(
        args,
        calibrator=calibrator,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )
    shard_matrix_paths = [
        args.output_dir / shard['matrix'] for shard in state['shards']
    ]
    manifest = {
        'contract': contract,
        'documents': {
            'shards': state['shards'],
            'statistics': sparse_statistics_from_shards(shard_matrix_paths),
        },
        'queries': queries,
        'qrels_usage': 'evaluation_only_after_frozen_transform',
        'schema': SCHEMA,
        'selection_surface': 'm1914_query_disjoint_msmarco_teacher_rows',
        'support_changed': False,
    }
    atomic_write_json(manifest_path, manifest)
    (args.output_dir / 'state.json').unlink()
    print(
        f'[p2-semantic] complete dataset={args.dataset} '
        f'documents={completed} shards={len(state["shards"])}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
