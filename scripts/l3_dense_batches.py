"""Paired scheduling screen; only the original character path supplies vectors."""

from hashlib import sha256
import math
import time

import numpy as np

from l3_dense_inventory import BLOCK, samples
from l3_supply import require


def windows(n):
    require(n >= BLOCK, 'Document population')
    start = 0
    for end in (32, 256, *range(BLOCK, n, BLOCK), n):
        yield start, end
        start = end


def lengths(values, n):
    x = np.asarray(values)
    require(x.shape == (n,) and x.dtype.kind in 'iu'
            and 0 < x.min() and x.max() < 2 ** 31, 'Length keys')
    return x


def measure(texts, encode, sync, predict=None, clock=time.monotonic):
    """Time length preparation too. The encoder always gets the original text."""
    n = len(texts)
    require(0 < n <= BLOCK and all(isinstance(t, str) and t for t in texts), 'Inputs')
    sync()
    before = clock()
    sizes = [len(t) for t in texts] if predict is None else predict(texts)
    keys = lengths(sizes, n)
    order = np.argsort(keys, kind='stable')
    vectors = np.empty((n, 4096), dtype=np.float32)
    for start in range(0, n, 4):
        batch = order[start:start + 4]
        values = encode([texts[j] for j in batch], 'document')
        require(values.dtype == np.float32 and values.shape == (len(batch), 4096),
                'Embedding format')
        vectors[batch] = values
    sync()
    elapsed = clock() - before
    require(math.isfinite(elapsed) and elapsed > 0., 'Timing')
    norms = np.linalg.norm(vectors, axis=1)
    require(np.isfinite(vectors).all() and np.all(np.abs(norms - 1.) <= 1.e-5),
            'Document normalization')
    return vectors, keys, order, elapsed


def drift(reference, trial):
    require(reference.dtype == trial.dtype == np.float32
            and reference.shape == trial.shape and reference.ndim == 2, 'Pair')
    bits = reference.view(np.uint32) != trial.view(np.uint32)
    different = int(bits.any(axis=1).sum())
    if not different:
        return dict(changed=0, cosine=1., maximum=0.)
    a = reference.astype(np.float64)
    b = trial.astype(np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = ((a * b).sum(axis=1) / norms).min()
    return dict(changed=different, cosine=float(cosine), maximum=float(np.abs(a - b).max()))


def evidence(result, actual):
    vector, _, order, seconds = result
    padded = sum(len(group) * int(actual[group].max())
                 for group in (order[i:i + 4] for i in range(0, len(order), 4)))
    return dict(seconds=seconds, padded=padded, output=sha256(vector).hexdigest(),
                order=sha256(order.astype('<i4')).hexdigest())


def paired(index, start, texts, actual, encode, sync, predict, *, clock=time.monotonic):
    """Pass predict=None after a veto. Never export challenger vectors."""
    require(len(texts) == BLOCK and 0 <= index < 16, 'Pilot block')
    actual = lengths(actual, BLOCK)
    first = bool(index % 2) and predict is not None

    def trial():
        values = measure(texts, encode, sync, predict, clock)
        require(np.array_equal(values[1], actual), 'Token length witness')
        return values

    alt = trial() if first else None
    ref = measure(texts, encode, sync, clock=clock)
    if predict is not None and not first:
        alt = trial()
    inputs = sha256()
    for text in texts:
        inputs.update(sha256(text.encode()).digest())
    row = dict(start=start, inputs=inputs.hexdigest(), count=BLOCK, token_first=first,
               chars=evidence(ref, actual), tokens=None, difference=None)
    if alt is not None:
        row.update(tokens=evidence(alt, actual), difference=drift(ref[0], alt[0]))
    return ref[0], row


def screen(rows, total):
    starts = samples(total)
    require(starts[0] >= BLOCK and len(rows) == len(starts), 'Window coverage')
    wins, paired_count = 0, 0
    veto = False
    ref, alt = [0., 0.], [0., 0.]
    for i, (row, start) in enumerate(zip(rows, starts, strict=True)):
        require(row['start'] == start and row['count'] == BLOCK, 'Window order')
        has_trial = not veto
        require(row['token_first'] is (has_trial and i % 2 == 1)
                and (row['tokens'] is not None) == has_trial
                and (row['difference'] is not None) == has_trial, 'Pair schedule')
        t = row['chars']['seconds']
        require(math.isfinite(t) and t > 0., 'Character seconds')
        ref[i % 2] += t
        if has_trial:
            v = row['tokens']['seconds']
            require(math.isfinite(v) and v > 0., 'Token seconds')
            alt[i % 2] += v
            wins += int(v < t)
            paired_count += 1
            changed = row['difference']['changed']
            require(type(changed) is int and 0 <= changed <= BLOCK
                    and (changed == 0) == (row['chars']['output'] == row['tokens']['output']),
                    'Numerical witness')
            veto = changed > 0
    remaining = total - BLOCK * len(rows)
    gain = None if veto else 1. - sum(alt) / sum(ref)
    review = (not veto and wins >= 12 and sum(alt) <= .95 * sum(ref)
              and all(b <= a for a, b in zip(ref, alt, strict=True)))
    return dict(reference_seconds=sum(ref), pairs=paired_count, faster=wins,
                veto=veto, saving=gain, review=review, remaining=remaining,
                buffered_compute_hours=1.35 * sum(ref) * remaining / (BLOCK * len(rows) * 3600))
