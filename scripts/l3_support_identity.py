"""Post-hoc query share replacements, conditional on the L3.21b readout."""

from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

import l3_support_run as run
from l3_support import exposure, measure, sparse, wins
from l3_supply import require


TOTAL = 2 ** 32
PRIMARY = '50c373939629df27e37aa43250fae93b9f49f9bbb2dcb5adb24098bd7bce73e4'


def nearest(num, den):
    """Round nonnegative integer ratios to nearest integer, ties to even."""
    require(np.all(den > 0) and np.all(num >= 0), 'Ratio')
    v, rem = num // den, num % den
    other = den - rem
    return v + ((rem > other) | ((rem == other) & (v % 2 == 1)))


def shifts(query, docs):
    k = np.diff(query.indptr)
    require(np.all(k == 64) and query.shape[0] <= 629, 'Active keys')
    count = np.bincount(query.indices, minlength=query.shape[1])
    key = query.indices
    repeats = count[key]
    df = np.diff(docs.tocsc().indptr).astype(np.int64)[key]
    # Python integers avoid overflow at the FP16 to share conversion.
    mass = np.repeat(query.sum(axis=1).A1, k)
    share = nearest(query.data.astype(object) * TOTAL, mass.astype(object)).astype(np.int64)
    require(np.all((share > 0) & (share <= TOTAL)), 'Share')
    hist = np.zeros(query.shape[1], dtype=np.int64)
    np.add.at(hist, key, share)
    together = nearest(hist[key], repeats)
    alone = repeats == 1
    loo = nearest(hist[key] - share, np.maximum(repeats - 1, 1))
    loo[alone] = TOTAL // 64
    hybrid = np.where(alone, share, loo)
    idf = np.rint(TOTAL * np.log((docs.shape[0] + 1) / (df + .5))).astype(np.int64)
    controls = dict(rounded=share, lookup=loo, retain=hybrid, inclusive=together, rarity=idf)
    return controls, df, alone


def population(q, d, mask, df):
    rows = np.repeat(np.arange(q.shape[0]), 64)
    presence = d.sign()
    pair_hits = np.zeros(2, dtype=np.int64)
    for i, keys in enumerate(q.indices.reshape(-1, 64)):
        subset = keys[mask[64 * i:64 * (i + 1)]]
        for j in (0, 1):
            pos = 2 * i + j
            ids = presence.indices[presence.indptr[pos]:presence.indptr[pos + 1]]
            pair_hits[j] += np.any(np.isin(subset, ids))
    shares = q.data / np.repeat(q.sum(axis=1).A1, 64)
    return dict(keys=len(np.unique(q.indices[mask])), slots=int(mask.sum()),
                mass=float(shares[mask].sum() / q.shape[0]), work=int(df[mask].sum()),
                touched=len(np.unique(rows[mask])), pair_hits=pair_hits.tolist())


def validate(q, d, values, matrix):
    # An independent text-at-a-time dictionary traversal on both known items.
    for i in range(q.shape[0]):
        sl = slice(q.indptr[i], q.indptr[i + 1])
        mapping = dict(zip(q.indices[sl].tolist(), values[sl].tolist(), strict=True))
        for j in (2 * i, 2 * i + 1):
            row = slice(d.indptr[j], d.indptr[j + 1])
            score = sum(mapping.get(int(k), 0) * int(u)
                        for k, u in zip(d.indices[row], d.data[row], strict=True))
            require(score == int(matrix[i, j]), 'Independent aligned score')


def exact_product(q, d, values):
    """Split a wide coefficient before the dot, never a rounded product."""
    require(values.shape == q.data.shape and values.dtype == np.int64
            and values.min() > 0 and int(values.max()) < 2 ** 45, 'Positive units')
    size = int(np.diff(q.indptr).max())
    upper = int(values.max()) * int(d.data.max()) * size
    adjusted = q.copy()
    if upper < 2 ** 63:
        adjusted.data[:] = values
        return (adjusted @ d.T).toarray(), upper
    base = 2 ** 15
    require((base - 1) * int(d.data.max()) * size < 2 ** 63, 'Split range')
    out = np.zeros((q.shape[0], d.shape[0]), dtype=object)
    for offset in (30, 15, 0):
        adjusted.data[:] = (values >> offset) & (base - 1)
        out *= base
        out += (adjusted @ d.T).toarray()
    return out, upper


def order_scores(scores):
    if int(scores.max()) < 2 ** 63:
        return scores.astype(np.int64, copy=False)
    # Compress only after exact integer comparisons, preserving every tie.
    return np.stack([np.unique(row, return_inverse=True)[1] for row in scores])


def study(query, documents, primary):
    q, d = sparse(query), sparse(documents)
    controls, df, alone = shifts(q, d)
    count = len(documents[0])
    masks = dict(single=alone, absent=df == 0, low=df * 100 <= count,
                 medium=(df * 100 > count) & (df * 10 <= count), high=df * 10 > count)
    audit = {key: population(q, d, mask, df) for key, mask in masks.items()}
    total = sum(audit[k]['work'] for k in ('low', 'medium', 'high'))
    require(total == primary['stats']['visits'][0], 'Work accounting')
    flat = wins((q.sign() @ d.T).toarray())
    native = wins((q @ d.T).toarray())
    require(measure(native) == primary['scores']['native']['estimate']
            and measure(flat) == primary['scores']['flat_q']['estimate'], 'Reversal audit')
    out = {}
    for name, values in controls.items():
        exact, upper = exact_product(q, d, values)
        validate(q, d, values, exact)
        scores = order_scores(exact)
        h = wins(scores)
        diff = native - h
        out[name] = dict(estimate=measure(h), native_minus=measure(diff),
                         minus_flat=measure(h - flat), changed=int(np.count_nonzero(diff)),
                         own_changes=[int(np.sum(diff.diagonal() == g))
                                      for g in (-1, -.5, 0, .5, 1)],
                         e=exposure(scores, None, 0), c=exposure(scores, None, 1),
                         upper=upper, actual=int(exact.max()),
                         compressed=int(exact.max()) >= 2 ** 63,
                         scores=sha256(scores.tobytes()).hexdigest())
    return dict(total=measure(native - flat), audit=audit, controls=out)


def replay(folder, source):
    """Run the original measurement and verify its complete readout before studying it."""
    start = time.monotonic()
    first, query, documents = run.collect(folder, source, 629)
    for k in ('elapsed_s', 'peak_bytes'):
        del first[k]
    actual = sha256(json.dumps(first, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(actual == PRIMARY, 'Primary not reproduced')
    result = study(query, documents, first['result'])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        rss *= 1024
    elapsed = time.monotonic() - start
    require(elapsed < 420 and rss < 6 * 2 ** 30, 'Resource envelope')
    return dict(primary=actual, result=result, elapsed_s=elapsed, peak_bytes=rss)


if __name__ == '__main__':
    print(json.dumps(replay(Path(sys.argv[1]), Path(sys.argv[2])),
                     sort_keys=True, allow_nan=False))
