#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from typing import Any


AUTO_FILE_FORMAT = 'auto'
VALID_FILE_FORMATS = ('auto', 'hdf5', 'fbin', 'u8bin', 'i8bin')
HDF5_BASE_KEY = 'train'
HDF5_QUERY_KEY = 'test'
BIGANN_DTYPES: dict[str, Any] = {
    'fbin': 'float32',
    'u8bin': 'uint8',
    'i8bin': 'int8',
}


def ensure_source_file(path: Path | None, option_name: str) -> Path:
    if path is None:
        raise ValueError(f'{option_name} is required for vector source input')
    if not path.exists():
        raise FileNotFoundError(f'{option_name} does not exist: {path}')
    return path


def detect_file_format(path: Path, requested: str) -> str:
    if requested != AUTO_FILE_FORMAT:
        return requested
    suffix = path.suffix.lower()
    if suffix in {'.hdf5', '.h5'}:
        return 'hdf5'
    if suffix == '.fbin':
        return 'fbin'
    if suffix == '.u8bin':
        return 'u8bin'
    if suffix == '.i8bin':
        return 'i8bin'
    raise ValueError(
        f'cannot infer file format from {path}; '
        'pass --base-format/--query-format explicitly'
    )


def load_bigann_binary_matrix(
    path: Path,
    file_format: str,
    limit: int,
) -> Any:
    import numpy as np

    dtype = BIGANN_DTYPES[file_format]
    with path.open('rb') as handle:
        header = np.frombuffer(handle.read(8), dtype='<i4', count=2)
    if len(header) != 2:
        raise ValueError(f'invalid {file_format} header in {path}')
    total, dim = int(header[0]), int(header[1])
    if total <= 0 or dim <= 0:
        raise ValueError(f'invalid {file_format} shape in {path}: {total}x{dim}')
    rows = min(limit, total)
    matrix = np.memmap(
        path,
        dtype=dtype,
        mode='r',
        offset=8,
        shape=(total, dim),
    )
    return np.asarray(matrix[:rows], dtype=np.float32)


def load_hdf5_matrix(
    path: Path,
    dataset_key: str,
    limit: int,
) -> Any:
    try:
        import h5py
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            'Preparing HDF5 vector fixtures requires h5py.'
        ) from exc
    with h5py.File(path, 'r') as handle:
        if dataset_key not in handle:
            raise KeyError(f'HDF5 dataset key not found: {dataset_key}')
        dataset = handle[dataset_key]
        rows = min(limit, int(dataset.shape[0]))
        matrix = np.asarray(dataset[:rows], dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f'HDF5 dataset must be 2D: {path}:{dataset_key}')
    return matrix


def load_vector_matrix(
    path: Path,
    file_format: str,
    limit: int,
    hdf5_key: str,
) -> Any:
    if file_format == 'hdf5':
        return load_hdf5_matrix(path, hdf5_key, limit)
    return load_bigann_binary_matrix(path, file_format, limit)
