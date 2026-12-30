"""Exact heterogeneous posting layout, for isolated CPU replay only."""

import ctypes
from pathlib import Path
import subprocess

import numpy as np

from l1_encode import check
from l2_tile_audit import FLAGS, WIDTH, check_sparse, directory

ARMS = ('Heap', 'Tile16', 'Mixed')


def pack(index, offsets, local, values):
    """Choose by bytes, never by labels, query traffic or retrieval scores."""
    n, v = index.shape
    tiles = (n + WIDTH - 1) // WIDTH
    sizes = np.diff(index.indptr)
    hot = sizes >= 2 * (tiles + 1)
    slot = np.empty(v, dtype='i4')
    slot[hot] = np.arange(hot.sum(), dtype='i4')
    short = sizes[~hot]
    start = np.cumsum(short, dtype='i8') - short
    slot[~hot] = -(start + 1)
    selected = np.repeat(hot, sizes)
    grid = offsets.reshape(v, tiles + 1)[hot]
    skipped = index.indptr[:-1][hot] - np.cumsum(sizes[hot], dtype='i8') + sizes[hot]
    grid -= skipped[:, None].astype('i4')
    if len(grid):
        check(grid[0, 0] == 0 and grid[-1, -1] == selected.sum(), 'Hot bounds')
        np.testing.assert_array_equal(grid[1:, 0], grid[:-1, -1])
        np.testing.assert_array_equal(grid[:, -1] - grid[:, 0], sizes[hot])
    arrays = (index.indptr, slot, grid.ravel(), local[selected], values[selected],
              index.indices[~selected], values[~selected])
    expected = 4 * (2 * v + 1) + np.minimum(4 * sizes.astype('i8') + 4 * (tiles + 1), 6 * sizes.astype('i8')).sum()
    check(sum(x.nbytes for x in arrays) == expected, 'Layout size')
    return arrays


def validate(index, arrays):
    ptr, slot, offsets, local, half, plain, values = arrays
    np.testing.assert_array_equal(ptr, index.indptr)
    n, v = index.shape
    tiles = (n + WIDTH - 1) // WIDTH
    check(len(slot) == v and len(local) == len(half) and len(plain) == len(values)
          and len(local) + len(plain) == index.nnz, 'Payload')
    grid = offsets.reshape(-1, tiles + 1)
    dense = slot >= 0
    np.testing.assert_array_equal(slot[dense], np.arange(len(grid)))
    check(np.all(np.diff(grid, axis=1) >= 0), 'Directory')
    # Reconstruct in bounded column groups, independent of the packer's offset formula.
    for j in range(0, v, 512):
        take = np.arange(j, min(j + 512, v))
        for hot in (False, True):
            ids = take[dense[take] == hot]
            if not len(ids):
                continue
            counts = ptr[ids + 1] - ptr[ids]
            at = np.repeat(ptr[ids] - (counts.cumsum() - counts), counts) + np.arange(counts.sum())
            if hot:
                rows = grid[slot[ids]]
                expect = np.diff(rows, axis=1)
                np.testing.assert_array_equal(expect.sum(1), counts)
                base = np.repeat(np.tile(np.arange(tiles) * WIDTH, len(ids)), expect.ravel())
                a, b = rows[0, 0], rows[-1, -1]
                np.testing.assert_array_equal(index.indices[at], base + local[a:b])
                np.testing.assert_array_equal(index.data[at], half[a:b])
            else:
                pos = -1 - slot[ids]
                np.testing.assert_array_equal(pos[1:], pos[:-1] + counts[:-1])
                a, b = pos[0], pos[-1] + counts[-1]
                np.testing.assert_array_equal(index.indices[at], plain[a:b])
                np.testing.assert_array_equal(index.data[at], values[a:b])


def layouts(q, index):
    check_sparse(q, index)
    check(index.shape[0] >= 100, 'Top 100')
    ptr, loc = directory(index)
    h = index.data.astype('f2')
    mixed = pack(index, ptr, loc, h)
    validate(index, mixed)
    return ((index.indptr, index.indices, h), (ptr, loc, h), mixed)


def native(tmp):
    target = tmp / 'layout.so'
    subprocess.run(['g++', *FLAGS, str(Path(__file__).with_suffix('.cc')), '-o', str(target)], check=True)
    library = ctypes.CDLL(str(target))

    def vec(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))

    i, h, f, u = (vec(t) for t in ('i4', 'f2', 'f4', 'u2'))
    number = ctypes.c_int
    engines = (library.absolute_tile, library.local_tile, library.mixed_tile)
    spec = ([i, i, h], [i, u, h], [i, i, i, u, h, i, h, i])
    for fn, cols in zip(engines, spec, strict=True):
        fn.argtypes = [number, number, number, i, f, *cols, f, i]
        fn.restype = ctypes.c_int64
    return engines


def execute(engine, arm, n, keys, weights, data, work):
    check(arm in range(3) and WIDTH < n < 2 ** 31, 'Arm or rows')
    check(len(keys) == len(weights) and len(keys) <= len(work[0]), 'Query shape')
    check(len(work[1]) == n and len(work[2]) >= 100 and all(a.flags.writeable for a in work), 'Scratch')
    stride = (n + WIDTH - 1) // WIDTH + 1 if arm == 1 else 1
    terms = len(data[0]) // stride - int(arm != 1)
    check(not len(keys) or (keys.min() >= 0 and keys.max() < terms), 'Key')
    tail = work if arm == 2 else work[1:]
    return engine[arm](n, n if arm == 0 else WIDTH, len(keys), keys, weights, *data, *tail)
