"""Audit an archived document stream. No query/text loader or model invocation."""

import hashlib
import io

import numpy as np

from l3_df_sample_run import CODES, DATA, N, file, parent
from l3_stream import ATOMS, TILE, Semantic
from l3_supply import require


class Fingerprint:
    """Independent of input boundaries. Never serialize keys or row hashes."""

    def __init__(self):
        self.hashes = [hashlib.sha256() for _ in range(3)]
        self.df = np.zeros(ATOMS, dtype=np.int64)
        self.n = 0

    def update(self, sizes, atoms, values):
        require(values.dtype == np.float16 and len(atoms) == len(values) == sizes.sum()
                and sizes.min() > 0 and sizes.max() <= 192, 'Row population')
        require(atoms.min() >= 0 and atoms.max() < ATOMS and atoms.dtype.kind in 'iu', 'Keys')
        rows = (sizes.astype('<i4'), atoms.astype('<u2'), values.view('<u2'))
        for h, row in zip(self.hashes, rows, strict=True):
            h.update(np.ascontiguousarray(row))
        self.n += len(sizes)
        self.df += np.bincount(atoms.astype(np.int32), minlength=ATOMS)

    def summary(self):
        return dict(rows=self.n, nnz=int(self.df.sum()), df=hashlib.sha256(self.df.astype('<i8')).hexdigest(),
                    **dict(zip(('sizes', 'atoms', 'impacts'), [h.hexdigest() for h in self.hashes], strict=True)))


def verify(index, original, guard):
    """Return to row order by sorting coordinates rather than transposing."""
    back = Fingerprint()
    retained = 0
    for i, tile in enumerate(index.tiles):
        guard()
        n = min(TILE, index.n - i * TILE)
        ptr, ids, half = tile
        require(ptr.dtype == np.int32 and ptr.shape == (ATOMS + 1,)
                and ptr[0] == 0 and ptr[-1] == len(ids) == len(half)
                and (ptr[1:] >= ptr[:-1]).all(), 'Local ranges')
        require(ids.ndim == half.ndim == 1 and ids.dtype == np.uint16 and ids.max() < n
                and half.dtype == np.float16
                and all(not x.flags.writeable for x in tile), 'Tile layout')
        keys = np.repeat(np.arange(ATOMS, dtype=np.uint16), np.diff(ptr))
        same = keys[1:] == keys[:-1]
        require(np.all(ids[1:][same] > ids[:-1][same]), 'Column order')
        order = np.lexsort((keys, ids))
        back.update(np.bincount(ids, minlength=n), keys[order], half[order])
        retained += sum(x.nbytes for x in tile)
    require(back.summary() == original.summary() and back.n == index.n
            and np.array_equal(index.frequencies(), original.df), 'Round trip')
    require(retained == 4 * int(original.df.sum()) + len(index.tiles) * 4 * (ATOMS + 1), 'Payload')
    return dict(**back.summary(), tiles=len(index.tiles), payload_bytes=retained)


def bounds(start, shape, a, b):
    require(start.ndim == 0 and start.dtype.kind in 'iu' and start.item() == a
            and shape.shape == (2,) and shape.dtype.kind in 'iu'
            and tuple(shape) == (b - a, ATOMS), 'Shard bounds')


def source(folder, files, original, guard):
    ticks = [0, 32, 256, *range(4096, N, 4096), N]
    names = [f'document-{a:06d}.npz' for a in ticks[:-1]]
    require(set(names) == {k for k in files if k.startswith('document-')}, 'Document list')
    for name, a, b in zip(names, ticks[:-1], ticks[1:], strict=True):
        guard()
        raw = file(folder, name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == files[name], 'Shard bytes')
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            bounds(z['start'], z['shape'], a, b)
            ptr, keys, half = z['indptr'], z['indices'], z['data']
        require(len(ptr) == b - a + 1, 'Shard count')
        original.update(np.diff(ptr), keys, half)
        yield a, ptr, keys, half
        require(original.n == b, 'Ingested rows')
        if b in (32, 256, N):
            print('Matched input', b, int(original.df.sum()), flush=True)


def audit(root, guard):
    folder, record = parent(root / 'results', 'j6402', CODES)
    require(record['parent'] == DATA and record['stage'] == 'L2.64b-answer-encoding'
            and record['document']['n'] == N and record['document']['nnz'] == 72568343, 'Origin')
    original = Fingerprint()
    # Here the authenticated archive defines ordinal order. It does not
    # certify a PID join to any lexical index; this audit has no such join.
    index = Semantic(source(folder, record['files'], original, guard), N, order=CODES)
    require(int(original.df.sum()) == record['document']['nnz'], 'Document count')
    result = verify(index, original, guard)
    require(result['payload_bytes'] < 640 * 2 ** 20, 'Index budget')
    require(parent(root / 'results', 'j6402', CODES)[1] == record, 'Parent changed')
    return dict(**result, parent=CODES, scored=False, trained=False)
