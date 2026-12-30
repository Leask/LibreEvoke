"""Optional CPU experiment: exact TRAIN multi-head joins, not a product path."""

import ctypes as ct
from hashlib import sha256
from pathlib import Path

import numpy as np

from l3_stream import ATOMS, MIN_QUERY, TILE
from l3_supply import require
from l3_train_readout import bounds, lexical_parts


HALF = np.arange(0x7c00, dtype=np.uint16).view(np.float16).astype(np.float64)
HALF.flags.writeable = False


def library(path, pin):
    file = Path(path)
    require(file.is_absolute() and file.resolve() == file and file.is_file()
            and sha256(file.read_bytes()).hexdigest() == pin, 'Unreviewed local library')
    kernel = ct.CDLL(str(file)).accumulate
    layout = np.ctypeslib.ndpointer
    read = ('C_CONTIGUOUS', 'ALIGNED')
    ids = layout(np.int32, 1, flags=read)
    bits = layout(np.uint16, 1, flags=read)
    kernel.argtypes = [ct.c_int] * 5 + [
        ids, bits, bits, layout(np.float64, 1, (0x7c00,), read), ids,
        layout(np.float64, 2, flags=read),
        layout(np.float64, 2, flags=(*read, 'WRITEABLE')),
    ]
    kernel.restype = ct.c_int64
    # Uncontracted multiply rounds a quarter ULP away before the tie at two.
    ptr = np.full(ATOMS + 1, 3, np.int32)
    ptr[:2] = [0, 2]
    local = np.array([0, 1, 0], np.uint16)
    bits = np.array([.75, 2., 1.25], np.float16).view(np.uint16)
    for heads in (1, 43):
        q = np.ones((2, heads))
        q[1] = np.nextafter(1., 2.)
        result = np.zeros((2, heads + 2))
        count = kernel(2, heads, 2, ATOMS, 3, ptr, local, bits, HALF,
                       np.arange(2, dtype=np.int32), q, result)
        require(count == 3 and (result[:, :heads] == 2.).all()
                and not result[:, heads:].any(), 'Rounding witness')
    return kernel


def blocks(kernel, index, keys, weights, lexical, terms, scale, *, lexical_order):
    """For prevalidated immutable Semantic tiles only. Never changes source arrays."""
    keys, q = np.asarray(keys), np.asarray(weights)
    require(index.n == lexical.post.shape[0] and lexical_order == index.order
            and len(index.tiles) == (index.n + TILE - 1) // TILE, 'Document order')
    require(keys.ndim == 1 and keys.dtype.kind in 'iu' and 0 < len(keys) <= 64
            and keys[0] >= 0 and keys[-1] < ATOMS and np.all(keys[1:] > keys[:-1]),
            'Active IDs')
    require(q.dtype == np.float64 and q.ndim == 2 and 1 <= len(q) <= 43
            and q.shape[1] == len(keys) and np.isfinite(q).all()
            and q.min() >= MIN_QUERY, 'Head weights')
    ids = np.ascontiguousarray(keys, dtype=np.int32)
    factors = q.T.copy()
    cols = lexical_parts(lexical, terms, scale)
    batch = TILE * 4
    for start in range(0, index.n, batch):
        end = min(index.n, start + batch)
        scores = np.zeros((end - start, len(q) + 2))
        sem = lex = 0
        for pos in range(start, end, TILE):
            ptr, local, impact = index.tiles[pos // TILE]
            target = scores[pos - start:pos - start + TILE]
            n = len(local)
            require(ptr.shape == (ATOMS + 1,) and impact.dtype == np.float16
                    and impact.shape == local.shape == (n,) and n <= len(target) * 192,
                    'Tile layout')
            count = kernel(len(target), len(q), len(ids), ATOMS, n, ptr, local,
                           impact.view(np.uint16), HALF, ids, factors, target)
            require(count >= 0, 'Invalid posting or rounding mode')
            sem += count
        # Keep the frozen component copy and lexical arithmetic unchanged.
        scores[:, -2] = scores[:, 0]
        for positions, counts, raw, mixed in cols:
            a, b = bounds(positions, start, end)
            if a == b:
                continue
            rows = positions[a:b]
            tf = counts[a:b].astype(np.float64)
            tf = (2.2 * tf / (tf + lexical.norm[rows])).astype(np.float16)
            require(np.isfinite(tf).all() and np.all(tf > 0), 'Lexical impact')
            value = tf.astype(np.float64)
            at = rows - start
            scores[at, :-2] += (value * mixed)[:, None]
            scores[at, -1] += value * raw
            lex += int(b - a)
        require(np.isfinite(scores).all() and scores.min() >= 0., 'Score overflow')
        yield start, scores, sem, lex
