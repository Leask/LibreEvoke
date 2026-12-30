"""Document-only FIT subset during the final, separately admitted WeMM seal.

No topic/grade mapping. A slot is an encoder input, not a distinct corpus
position. The caller authenticates all upstream terminals and owns both locks.
"""

from typing import NamedTuple

import numpy as np

from l3_dense_inventory import BLOCK, inspect
from l3_supply import require
from l3_supply_run import encode, sha
from l3_wemm_stream import blocks


LIMIT = 256 * 5
WIDTH = 4096


class Request(NamedTuple):
    anchor: str
    mapping: str
    slots: tuple

    def digest(self):
        return sha(encode(['L3.4j-slots', self]))


def request(ref, ids):
    values = tuple(ids)
    require(0 < len(values) <= LIMIT and all(type(i) is int for i in values)
            and tuple(sorted(set(values))) == values
            and 0 <= values[0] <= values[-1] < ref.spec.unique, 'Slot allowlist')
    return Request(ref.anchor, sha(encode(ref.mapping)), values)


def subset_pin(summary_pin, selection, vectors):
    require(vectors.shape == (len(selection.slots), WIDTH)
            and vectors.flags.c_contiguous and vectors.dtype.str == '<f4',
            'Projection shape')
    return sha(encode(['L3.4j-projection', summary_pin, selection.digest(), sha(vectors)]))


def seal_selected(ref, segments, selection, expected, guard):
    """Alternative to seal(), not a second pass. Only return after complete EOF."""
    guard()
    require(selection.digest() == expected and selection == request(ref, selection.slots)
            and inspect(ref.plan, ref.spec) == ref.mapping, 'Slot request')
    slots = np.asarray(selection.slots, dtype='<i4')
    n = ref.spec.unique
    out = np.empty((len(slots), WIDTH), dtype='<f4')
    seen = taken = 0
    hashes = []
    # blocks() replays physical inputs, sidecars, files, signed vectors,
    # alias ownership and the three pieces of the first logical block.
    for start, x in blocks(ref, segments, guard):
        require(start == seen < n and x.shape == (min(BLOCK, n - start), WIDTH)
                and x.dtype.str == '<f4' and x.flags.c_contiguous, 'Document block')
        hashes.append(sha(x))
        seen += len(x)
        end = int(slots.searchsorted(seen))
        if end > taken:
            out[taken:end] = x[slots[taken:end] - start]
            taken = end
    guard()
    require(segments and seen == n and taken == len(slots)
            and selection.digest() == expected, 'Projection completeness')
    summary = dict(anchor=ref.anchor, tail=segments[-1].pin, order=ref.spec.order,
                   slots=n, rows=ref.spec.rows, vectors=hashes)
    require(np.isfinite(out).all() and np.all(abs(np.linalg.norm(out, axis=1) - 1.) <= 1e-5),
            'Projection norms')
    out.flags.writeable = False
    return summary, out, subset_pin(sha(encode(summary)), selection, out)
