"""Read only explicitly allowed rows of an uncompressed scipy CSR NPZ."""

import os
import struct
import zipfile

import numpy as np
from scipy import sparse


def _member(f, entry):
    # ZipExtFile buffers past the requested interval. Use the local header
    # solely to locate the stored NPY; no payload read-ahead is allowed.
    if entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1:
        raise ValueError('Expected uncompressed local cache')
    f.seek(entry.header_offset)
    header = f.read(30)
    if header[:4] != b'PK\x03\x04':
        raise ValueError('Bad zip signature')
    name, extra = struct.unpack_from('<HH', header, 26)
    if f.read(name) != entry.filename.encode():
        raise ValueError('Different member')
    base = f.seek(extra, os.SEEK_CUR)
    if np.lib.format.read_magic(f) != (1, 0):
        raise ValueError('Expected NPY 1.0')
    shape, _, dtype = np.lib.format.read_array_header_1_0(f)
    start = f.tell()
    if (len(shape) != 1 or dtype.kind not in 'ifu'
            or start + shape[0] * dtype.itemsize != base + entry.file_size):
        raise ValueError('Bad vector metadata')

    def read(a, b):
        if not 0 <= a <= b <= shape[0]:
            raise ValueError('Address outside vector')
        block = os.pread(f.fileno(), (b - a) * dtype.itemsize, start + a * dtype.itemsize)
        return np.frombuffer(block, dtype=dtype, count=b - a)

    return read


def fit_rows(path, ids, limit):
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu' or ids.min() < 0
            or ids.max() >= limit or len(set(ids)) != len(ids)):
        raise ValueError('Non-FIT request')
    with path.open('rb', buffering=0) as f, zipfile.ZipFile(f) as archive:
        if (len(archive.infolist()) != 5 or np.load(archive.open('format.npy')).item() != b'csr'):
            raise ValueError('Wrong sparse layout')
        rows, cols = np.load(archive.open('shape.npy'))
        if not 0 < limit <= rows or cols <= 0:
            raise ValueError('Wrong FIT size')
        ptr, keys, data = [_member(f, archive.getinfo(k + '.npy'))
                           for k in ('indptr', 'indices', 'data')]
        bounds = [tuple(map(int, ptr(int(i), int(i) + 2))) for i in ids]
        k = np.concatenate([keys(a, b) for a, b in bounds])
        v = np.concatenate([data(a, b) for a, b in bounds])
    offset = np.cumsum([0] + [b - a for a, b in bounds])
    q = sparse.csr_matrix((v, k, offset), shape=(len(ids), int(cols)))
    q.check_format(full_check=True)
    if not q.has_canonical_format or not np.isfinite(v).all() or not np.all(v > 0.):
        raise ValueError('Invalid query rows')
    return q
