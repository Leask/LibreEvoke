"""Measure changes under disjoint, equally sized reference draws."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import check
from l156_response import stats
from l1132_anchorbank import replay

SEED = 113301
N = 3840
BASE = ('lexical', 'hard_grid', 'hard', 'soft')
INTERNAL = ('internal_i', 'internal_j')
EXTERNAL = ('external_a', 'external_b')
ARMS = BASE + INTERNAL + EXTERNAL


def sample(pool, i, n=N):
    check(len(pool) == len(np.unique(pool)) and len(pool) >= 2 * n, 'Reference pool')
    draw = np.random.default_rng([SEED, i]).choice(pool, 2 * n, replace=False)
    return np.sort(draw[:n]), np.sort(draw[n:])


def external():
    src = Path('../anchorbank-v1132')
    spec = json.loads((src / 'results/fit.json').read_text())['scores']['info']
    out = {}
    for k, bank in zip(EXTERNAL, 'ab', strict=True):
        f = src / ('data/fit-' + bank + '-document.npz')
        x = replay(f, spec[bank + '-document'])
        check(x.shape[0] == 8192, 'Bank')
        ix = np.arange(N)
        out[k] = stats(x, ix), dict(slots=int(x[ix].nnz), source=spec[bank + '-document']['matrix'])
    return out


def local(d, keys, take, fold):
    ids = np.unique(keys[~take, 1])
    out = {}
    for k, ix in zip(INTERNAL, sample(ids, fold), strict=True):
        check(not np.intersect1d(ix, keys[take, 1]).size, 'Target document')
        source = sha256(ix.astype('<i8').tobytes()).hexdigest()
        out[k] = stats(d, ix), dict(slots=int(d[ix].nnz), source=source)
    return out


def drift(rows, first, second):
    a, b = rows[:, ::2], rows[:, 1::2]
    left = first[a] - first[b]
    right = second[a] - second[b]
    delta = left - right
    check(np.isfinite(delta).all(), 'Missing comparison')
    moved = (left > 0.).all(1) != (right > 0.).all(1)
    return dict(switched=int(moved.sum()), n=len(rows), rms=float(np.sqrt(np.mean(delta ** 2))))


def changes(db, paired, scores, mask):
    out = {}
    for task, ix in [('dual', db['dual']), ('agree', paired['agree'][0]), ('ordinary', db['ordinary'])]:
        rows = ix[mask[ix[:, 0]]]
        check(mask[rows].all(), 'Split')
        out[task] = {k: drift(rows, scores[i], scores[j])
                     for k, (i, j) in [('internal', INTERNAL), ('external', EXTERNAL)]}
    return out
