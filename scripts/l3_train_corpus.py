"""Canonical frozen document rows for L3.3. No query or grading API."""

from hashlib import sha256
import os

import numpy as np

from l3_stream import checked
from l3_supply import require


BLOCK = 2048
TOTAL = 2303643


def reuse(cache, token, keys, impacts):
    if token in cache:
        old = cache[token]
        require(np.array_equal(keys, old[0]) and np.array_equal(impacts, old[1]),
                'Conflicting encoder outputs')
    else:
        cache[token] = keys.copy(), impacts.copy()


def document_codes(tokens, cache, predict):
    """Keep positions, including exact duplicates. Encode only uncached inputs."""
    require(0 < len(tokens) <= BLOCK and all(tokens), 'Document block')
    pending = list(dict.fromkeys(row for row in tokens if row not in cache))
    local = {}
    for start in range(0, len(pending), 8):
        batch = pending[start:start + 8]
        out = predict(batch)
        require(out['keys'].shape == out['weights'].shape == (len(batch), 192),
                'Encoder shape')
        for token, k, v in zip(batch, out['keys'], out['weights'], strict=True):
            local[token] = k, v
    pairs = [cache[t] if t in cache else local[t] for t in tokens]
    k, v = (np.stack(x) for x in zip(*pairs, strict=True))
    require(k.shape == v.shape == (len(tokens), 192) and k.dtype.kind in 'iu'
            and k.min() >= 0 and k.max() < 32768 and np.all(k[:, 1:] > k[:, :-1])
            and np.all(np.isfinite(v)) and v.min() >= 0, 'D192 slots')
    live = v > 0
    ptr = np.empty(len(tokens) + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(live.sum(1), out=ptr[1:])
    _, _, posted = checked(0, ptr, k[live], v[live], 0)
    return dict(ptr=ptr, keys=k[live].astype(np.uint16), weights=posted), len(pending)


def bind(tokens):
    digest = sha256()
    for row in tokens:
        digest.update(len(row).to_bytes(4, 'little'))
        digest.update(row)
    return digest.hexdigest()


def verify(arrays, start, count):
    require(set(arrays) == {'ptr', 'keys', 'weights'}
            and arrays['ptr'].dtype == np.int32
            and arrays['keys'].dtype == np.uint16
            and arrays['weights'].dtype == np.float16
            and len(arrays['ptr']) == count + 1, 'Shard schema')
    checked(start, arrays['ptr'], arrays['keys'], arrays['weights'], start)


def persist(path, arrays, start, count):
    verify(arrays, start, count)
    with path.open('xb') as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    with np.load(path, allow_pickle=False) as f:
        stored = dict(f)
    verify(stored, start, count)
    require(all(stored[k].tobytes() == v.tobytes() for k, v in arrays.items()),
            'Shard readback')
    return sha256(path.read_bytes()).hexdigest()
