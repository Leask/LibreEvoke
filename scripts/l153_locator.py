"""Map first peak token offsets onto a frozen document's atom IDs."""

import re

import numpy as np

from l1_encode import check
from l149_role import CUES

UNMAPPED = 3
MISSING = 4


def locate(text, prefix, offsets):
    words = list(re.finditer(r'\w+', text))
    cue = min((i for i, w in enumerate(words) if w[0].casefold() in CUES), default=len(words))
    pos = np.full(len(text), -1, int)
    for i, w in enumerate(words):
        pos[w.start():w.end()] = i
    out = np.full(len(offsets), UNMAPPED, dtype=np.uint8)
    for k, (start, end) in enumerate(offsets):
        if start < prefix and end <= prefix:
            continue
        span = pos[max(0, start - prefix):max(0, end - prefix)]
        hit = span[span >= 0]
        if hit.size and hit[0] == hit[-1]:
            out[k] = 2 if hit[0] > cue else int(hit[0] >= 3)
    return out


def align(old, new, vote):
    check(old.shape == new.shape and new.nnz == len(vote), 'Shape')
    check(old.has_canonical_format and new.has_canonical_format, 'Order')
    check((np.diff(new.indptr) > 0).all(), 'Empty replay')

    def keys(x):
        r = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
        return r * x.shape[1] + x.indices

    a, b = keys(old), keys(new)
    i = np.searchsorted(b, a).clip(max=len(b) - 1)
    return np.where(b[i] == a, vote[i], MISSING).astype(np.uint8)


def stats(doc, role):
    check(len(role) == doc.nnz and (role <= MISSING).all(), 'Role count')
    mass = np.bincount(role, doc.data.astype(float), minlength=5)
    portion = mass / mass.sum()
    hit = float((role != MISSING).mean())
    ok = hit >= .99 and portion[:3].sum() >= .65 and portion[2] >= .01
    return dict(coverage=hit, fraction=portion.tolist(), mapped=float(portion[:3].sum()),
                n=doc.shape[0], slots=int(doc.nnz), eligible=bool(ok))
