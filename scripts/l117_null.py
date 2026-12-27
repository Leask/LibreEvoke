"""Expected B dual wins under exact marginally matched query permutations."""

import numpy as np

from l1_encode import check


def expected(hits, row, code, step):
    """Permute a step once per query, not once per appearance or side."""
    n = np.bincount(code)
    counts = np.bincount(3 * code + step, minlength=3 * len(n)).reshape(-1, 3)
    a, b = code[row].reshape(-1, 2).T
    check((row[::2] != row[1::2]).all(), 'Identical queries')
    left, right = hits[::2], hits[1::2]
    first = (left * counts[a]).sum(1)
    second = (right * counts[b]).sum(1)
    same = a == b
    # Inside a stratum, subtract assigning the same source record twice.
    duplicate = ((left & right) * counts[a]).sum(1)
    prob = (first * second - same * duplicate) / (n[a] * (n[b] - same))
    check(((prob >= 0.) & (prob <= 1.)).all(), 'Permutation error')
    mixed = (counts > 0).sum(1) > 1
    return prob, int(mixed[code[row]].sum())


def strata(row, size, eligible):
    degree = np.bincount(row, minlength=len(size))
    _, code = np.unique(np.column_stack([degree, size, eligible]), axis=0, return_inverse=True)
    return code.ravel()


def placebos(hits, row, size, eligible, step):
    check(not step[~eligible].any(), 'Action outside eligibility')
    code = strata(row, size, eligible)
    active = step > 0
    return dict(joint=expected(hits, row, code, step),
                gate=expected(hits, row, code, 2 * active),
                half_gate=expected(hits, row, code, active.astype(int)),
                dose=expected(hits, row, strata(row, size, active), step))
