#!/usr/bin/env python3
"""Verify deterministic M549U JSONL encoder output.

This checks the deployable JSONL wrapper output against two surfaces:

1. self-consistency: output embedding equals applying the canonical M549U
   tail compiler to the emitted root_embedding;
2. teacher parity: emitted root/support remain close to materialized M549
   dense-root rows for matching ids.

No qrels, BM25, ranking labels, or training are used here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from research_sae_m526_corpus_posting_teacher_fit import (
    M549_TAIL_GAMMA,
    M549_TAIL_IDENTITY_DIMS,
    active_recall,
    l2_normalize,
    m549_tail768_support_target,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Verify M549U encoded JSONL against root/support targets.',
    )
    parser.add_argument('--encoded', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--tail-gamma', type=float, default=M549_TAIL_GAMMA)
    parser.add_argument(
        '--tail-identity-dims',
        type=int,
        default=M549_TAIL_IDENTITY_DIMS,
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_teacher(path: Path) -> dict[str, np.ndarray]:
    rows: dict[str, np.ndarray] = {}
    for row in iter_jsonl(path):
        row_id = str(row.get('id') or row.get('record_id'))
        vector = row.get('embedding')
        if not isinstance(vector, list) or not vector:
            continue
        rows[row_id] = np.asarray(vector, dtype=np.float32)
    if not rows:
        raise ValueError(f'no teacher embeddings found: {path}')
    return rows


def load_encoded(path: Path) -> list[dict[str, Any]]:
    rows = list(iter_jsonl(path))
    if not rows:
        raise ValueError(f'no encoded rows found: {path}')
    return rows


def active_indices(vector: np.ndarray, active_dims: int) -> list[int]:
    count = min(active_dims, vector.shape[0])
    indices = np.argpartition(np.abs(vector), -count)[-count:]
    order = np.argsort(-np.abs(vector[indices]))
    return indices[order].astype(int).tolist()


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0:
        return 0.0
    left = l2_normalize(left)
    right = l2_normalize(right)
    return float(np.mean(np.sum(left * right, axis=1)))


def max_abs(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0:
        return 0.0
    return float(np.max(np.abs(left - right)))


def normalized_max_abs(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0:
        return 0.0
    left = l2_normalize(left)
    right = l2_normalize(right)
    return max_abs(left, right)


def stack(rows: list[np.ndarray]) -> np.ndarray:
    if not rows:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack(rows).astype(np.float32, copy=False)


def verify(args: argparse.Namespace) -> dict[str, Any]:
    teacher = load_teacher(args.teacher)
    encoded_rows = load_encoded(args.encoded)
    ids: list[str] = []
    root_rows: list[np.ndarray] = []
    output_rows: list[np.ndarray] = []
    self_target_rows: list[np.ndarray] = []
    teacher_root_rows: list[np.ndarray] = []
    teacher_support_rows: list[np.ndarray] = []
    active_mismatches = []
    missing_teacher = []
    metadata_errors = []

    for row in encoded_rows:
        row_id = str(row.get('id'))
        if row_id not in teacher:
            missing_teacher.append(row_id)
            continue
        root = row.get('root_embedding')
        embedding = row.get('embedding')
        if not isinstance(root, list) or not isinstance(embedding, list):
            raise ValueError(f'{row_id}: missing root_embedding or embedding')
        root_vector = np.asarray(root, dtype=np.float32)
        output_vector = np.asarray(embedding, dtype=np.float32)
        self_target = m549_tail768_support_target(root_vector[None, :])[0]
        active = row.get('active_indices')
        expected_active = active_indices(output_vector, args.active_dims)
        if isinstance(active, list) and [int(item) for item in active] != expected_active:
            active_mismatches.append(row_id)
        metadata = (row.get('metadata') or {}).get('m549u') or {}
        if metadata.get('compiler_name') != 'tail768_1p025625':
            metadata_errors.append(f'{row_id}: compiler_name')
        if int(metadata.get('tail_identity_dims') or 0) != args.tail_identity_dims:
            metadata_errors.append(f'{row_id}: tail_identity_dims')
        if abs(float(metadata.get('tail_gamma') or 0.0) - args.tail_gamma) > 1.0e-7:
            metadata_errors.append(f'{row_id}: tail_gamma')
        ids.append(row_id)
        root_rows.append(root_vector)
        output_rows.append(output_vector)
        self_target_rows.append(self_target)
        teacher_root_rows.append(teacher[row_id])
        teacher_support_rows.append(
            m549_tail768_support_target(teacher[row_id][None, :])[0],
        )

    root_matrix = stack(root_rows)
    output_matrix = stack(output_rows)
    self_target_matrix = stack(self_target_rows)
    teacher_root_matrix = stack(teacher_root_rows)
    teacher_support_matrix = stack(teacher_support_rows)
    summary = {
        'active_mismatches': len(active_mismatches),
        'encoded_rows': len(encoded_rows),
        'matched_rows': len(ids),
        'metadata_errors': len(metadata_errors),
        'missing_teacher': len(missing_teacher),
        'root_vs_teacher_active_recall': active_recall(
            root_matrix,
            teacher_root_matrix,
            args.active_dims,
        ),
        'root_vs_teacher_cosine': row_cosine(root_matrix, teacher_root_matrix),
        'root_vs_teacher_normalized_max_abs': normalized_max_abs(
            root_matrix,
            teacher_root_matrix,
        ),
        'root_vs_teacher_max_abs': max_abs(root_matrix, teacher_root_matrix),
        'self_support_active_recall': active_recall(
            output_matrix,
            self_target_matrix,
            args.active_dims,
        ),
        'self_support_cosine': row_cosine(output_matrix, self_target_matrix),
        'self_support_max_abs': max_abs(output_matrix, self_target_matrix),
        'support_vs_teacher_active_recall': active_recall(
            output_matrix,
            teacher_support_matrix,
            args.active_dims,
        ),
        'support_vs_teacher_cosine': row_cosine(
            output_matrix,
            teacher_support_matrix,
        ),
        'support_vs_teacher_normalized_max_abs': normalized_max_abs(
            output_matrix,
            teacher_support_matrix,
        ),
        'support_vs_teacher_max_abs': max_abs(
            output_matrix,
            teacher_support_matrix,
        ),
    }
    return {
        'active_mismatch_ids': active_mismatches[:20],
        'config': {
            'active_dims': args.active_dims,
            'encoded': str(args.encoded),
            'tail_gamma': args.tail_gamma,
            'tail_identity_dims': args.tail_identity_dims,
            'teacher': str(args.teacher),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'matched_ids': ids,
        'metadata_error_examples': metadata_errors[:20],
        'missing_teacher_ids': missing_teacher[:20],
        'summary': summary,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M549U Encoded JSONL Verification',
        '',
        '## Summary',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key in sorted(summary):
        value = summary[key]
        if isinstance(value, float):
            lines.append(f'| `{key}` | {value:.10f} |')
        else:
            lines.append(f'| `{key}` | {value} |')
    lines.extend([
        '',
        '## Config',
        '',
        '```json',
        json.dumps(payload['config'], indent=2, sort_keys=True),
        '```',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    payload = verify(args)
    write_json(args.output_json, payload)
    write_markdown(args.output_md, payload)
    print(json.dumps(payload['summary'], sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
