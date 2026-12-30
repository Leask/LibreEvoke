"""Independent L2.88 readout before the fixed L3.0 diagnostic.

No new arms, stored per-query results, changes to the pinned producer,
or model calls. Execution requires the separately authenticated reference.
"""

import json
import math

import numpy as np

from l3_graded import evaluate
from l3_supply import require


SPARSE = ('Hybrid', 'Semantic', 'Lexical', 'Token', 'Band')
DENSE = ('WeMM', 'WeMM_BM25')
ARMS = SPARSE + DENSE
JOINT = 'e1c304a314ec0d0811e11db126ce17b4d96a54a40a89686238d59f43cc05f97b'


def rebuild(post, keys, weights, token, band):
    """Replay every nonzero in key order; no batched sparse multiply.

    Add lexical terms directly into each accumulator. Adding a single
    pre-summed lexical channel can change floating-point tie membership.
    """
    sem = len(token)
    require(0 < sem <= len(keys) and len(keys) == len(weights) and token.shape == band.shape
            and (np.diff(keys) > 0).all() and keys[0] >= 0 and keys[-1] < post.shape[0], 'Support')
    require(all(np.isfinite(x).all() and x.min() > 0 for x in (weights, token, band)), 'Weights')
    out = {k: np.zeros(post.shape[1]) for k in SPARSE}
    for i, key in enumerate(keys):
        start, stop = post.indptr[key:key + 2]
        docs = post.indices[start:stop]
        impacts = post.data[start:stop]
        base = weights[i] * impacts
        out['Hybrid'][docs] += base
        if i < sem:
            out['Semantic'][docs] += base
            out['Token'][docs] += token[i] * impacts
            out['Band'][docs] += band[i] * impacts
        else:
            for k in ('Token', 'Band', 'Lexical'):
                out[k][docs] += base
    return out


def four(row, truth, sparse):
    ids, labels, chosen = truth
    require(set(labels) == {1, 3} and not np.any(chosen), 'Binary FIT labels')
    # L2 stores its binary grades as 1 and 3. Do not treat 1 as a weak hit.
    grades = np.where(labels == 3, 3, 0)
    blocks = ((j, row[j:j + 65536]) for j in range(0, len(row), 65536))
    v = evaluate(blocks, len(row), ids, grades, sparse=sparse)
    pos, neg = row[ids[grades == 3]], row[ids[grades == 0]]
    beats = np.count_nonzero(pos[:, None] > neg)
    ties = np.count_nonzero(pos[:, None] == neg)
    strict = (2 * beats + ties) / (2 * len(pos) * len(neg))
    return np.array([v['binary10'], v['recall100'], v['judged10'], strict])


def replay(q, token, post, truth, cosines, slots, tables, scale, shifts, *, width):
    n, m = len(truth), post.shape[1]
    require(set(tables) == set(ARMS) and all(t.shape == (n, 4) for t in tables.values()), 'Arm tables')
    require(n > 0 and m > 0 and q.shape == token.shape == (n, post.shape[0])
            and all(x.format == 'csr' and x.has_canonical_format and x.dtype == np.float64
                    for x in (q, token, post)), 'Sparse layout')
    require(np.isfinite(post.data).all() and (post.data > 0).all(), 'Posting values')
    require(cosines.ndim == 2 and cosines.shape[0] == n and cosines.dtype == np.float64
            and slots.shape == (m,) and slots.dtype.kind in 'iu' and slots.min() >= 0
            and slots.max() < cosines.shape[1] and np.isfinite(scale) and scale > 0., 'Dense layout')
    require(shifts.shape == (n, width), 'Band layout')
    np.testing.assert_array_equal(q.indices, token.indices)
    np.testing.assert_array_equal(q.indptr, token.indptr)
    errors = {k: np.zeros(4) for k in ARMS}
    energies = [[], []]
    for i, label in enumerate(truth):
        a, b = q.indptr[i:i + 2]
        weights, keys = q.data[a:b], q.indices[a:b]
        np.testing.assert_array_equal(weights[width:], token.data[a + width:b])
        values = rebuild(post, keys, weights, token.data[a:a + width], weights[:width] * (1. + shifts[i]))
        dense = cosines[i, slots]
        lex = values['Lexical']
        values.update(WeMM=dense, WeMM_BM25=dense + scale * lex)
        for bucket, vector in zip(energies, (dense, lex), strict=True):
            bucket.append(float(np.var(vector)) * m)
        for name in ARMS:
            observed = four(values[name], label, name in SPARSE)
            diff = abs(observed - tables[name][i])
            require(np.all(diff <= 1.e-12), 'Score mismatch: ' + name + ' row ' + str(i))
            errors[name] = np.maximum(errors[name], diff)
    energy = list(map(math.fsum, energies))
    require(all(math.isfinite(e) and e > 0. for e in energy), 'Zero or nonfinite energy')
    np.testing.assert_allclose(math.sqrt(energy[0] / energy[1]), scale, rtol=1.e-12, atol=0.)
    return dict(topics=n, documents=m, checked=n * len(ARMS) * 4, energy=energy,
                max_abs_error={k: v.tolist() for k, v in errors.items()})


def verify(pin):
    """Caller holds the CPU-only lock and verified all package hashes."""
    from l2_fiqa_run import parent
    from l2_projection_link import SOURCE
    from l2_reference_wait import SCORE_RUN, package
    from l3_joint_run import CODE, prepare

    require(CODE.name == 'j3002' and package(CODE) == JOINT and SCORE_RUN == 'd8804', 'Stage')
    q, token, post, truth, scores, slots, _, _, tables, _, scale, group, draws = prepare(pin)
    require(q.shape[0] == 531 and post.shape[1] == 297265 and len(set(group)) == 243
            and draws.shape == (4096, 243), 'Population')
    loc, _ = parent('w8505', SOURCE)
    with np.load(loc / 'retrieval.npz', allow_pickle=False) as data:
        shifts = data['shift_Band'].reshape(531, 64)
    summary = replay(q, token, post, truth, scores, slots, tables, scale, shifts, width=64)
    folder, _ = parent(SCORE_RUN, pin)
    calibration = json.loads((folder / 'calibration.json').read_bytes())
    np.testing.assert_allclose(summary['energy'], [calibration[k] for k in ('dense_energy', 'lexical_energy')],
                               rtol=1.e-12, atol=0.)
    return summary
