#!/usr/bin/env python3
"""Apply a fixed, qrels-free impact floor to a sparse checkpoint surface."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_KEYS = {'data', 'indices', 'indptr', 'shape', 'format'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.05)
    parser.add_argument('--manifest-output', type=Path, required=True)
    return parser.parse_args()


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return {
        'path': str(path),
        'sha256': digest.hexdigest(),
        'size': path.stat().st_size,
    }


def load_csr(path: Path) -> dict[str, np.ndarray[Any, Any]]:
    with np.load(path, allow_pickle=False) as payload:
        missing = REQUIRED_KEYS.difference(payload.files)
        if missing:
            raise ValueError(f'{path}: missing CSR keys: {sorted(missing)}')
        arrays = {key: payload[key].copy() for key in REQUIRED_KEYS}
    shape = arrays['shape']
    if shape.shape != (2,):
        raise ValueError(f'{path}: invalid shape metadata')
    rows = int(shape[0])
    if arrays['indptr'].shape != (rows + 1,):
        raise ValueError(f'{path}: invalid indptr length')
    if int(arrays['indptr'][-1]) != len(arrays['data']):
        raise ValueError(f'{path}: indptr/data mismatch')
    if len(arrays['indices']) != len(arrays['data']):
        raise ValueError(f'{path}: indices/data mismatch')
    return arrays


def prune_csr(
    arrays: dict[str, np.ndarray[Any, Any]],
    *,
    threshold: float,
) -> dict[str, np.ndarray[Any, Any]]:
    if threshold < 0.0:
        raise ValueError('threshold must be non-negative')
    keep = arrays['data'] > threshold
    cumulative = np.empty(len(keep) + 1, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(keep, dtype=np.int64, out=cumulative[1:])
    indptr = cumulative[arrays['indptr']]
    return {
        'data': arrays['data'][keep],
        'indices': arrays['indices'][keep],
        'indptr': indptr.astype(arrays['indptr'].dtype, copy=False),
        'shape': arrays['shape'],
        'format': arrays['format'],
    }


def matrix_stats(arrays: dict[str, np.ndarray[Any, Any]]) -> dict[str, Any]:
    rows = int(arrays['shape'][0])
    columns = int(arrays['shape'][1])
    nonzero = len(arrays['data'])
    frequencies = np.bincount(arrays['indices'], minlength=columns)
    return {
        'columns': columns,
        'max_df_ratio': float(frequencies.max(initial=0)) / max(rows, 1),
        'mean_nonzero': float(nonzero) / max(rows, 1),
        'nonzero': nonzero,
        'rows': rows,
    }


def save_csr(path: Path, arrays: dict[str, np.ndarray[Any, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = load_csr(args.input)
    pruned = prune_csr(source, threshold=args.threshold)
    save_csr(args.output, pruned)
    payload = {
        'schema': 'm1920_fixed_impact_floor_v1',
        'decision': 'prepared_qrels_free_fixed_impact_surface',
        'threshold': args.threshold,
        'input': file_signature(args.input),
        'output': file_signature(args.output),
        'before': matrix_stats(source),
        'after': matrix_stats(pruned),
    }
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return payload


def main() -> int:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
