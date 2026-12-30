"""Exact positive-score prefix filtering, for offline sparse TRAIN trials only."""

import ctypes as ct
from hashlib import sha256
from pathlib import Path

import numpy as np

from l3_graded import LIMIT, readout
from l3_rank_trace import CUT, ranks
from l3_stream import TILE
from l3_supply import require
from l3_train_readout import cutoff, merge


def library(path, pin):
    file = Path(path)
    require(file.is_absolute() and file.resolve() == file and file.is_file()
            and sha256(file.read_bytes()).hexdigest() == pin, 'Unreviewed local library')
    kernel = ct.CDLL(str(file)).compact
    layout = np.ctypeslib.ndpointer
    read = ('C_CONTIGUOUS', 'ALIGNED')
    write = (*read, 'WRITEABLE')
    count = layout(np.int32, 1, flags=write)
    kernel.argtypes = [
        ct.c_int, ct.c_int, layout(np.float64, 2, flags=read),
        layout(np.float64, 1, flags=read), layout(np.float64, 2, flags=write),
        count, count, count,
    ]
    kernel.restype = ct.c_int
    return kernel


class Frontier:
    def __init__(self, kernel, width, capacity):
        require(3 <= width <= 45 and capacity > 0, 'Frontier dimensions')
        self.kernel = kernel
        self.width = width
        self.capacity = capacity
        self.heads = [(np.empty(0), 0) for _ in range(width)]
        self.eligible = np.zeros(width, dtype=np.int64)
        self.submitted = self.equal = 0
        self.buffer = np.empty(4 * TILE * width)

    def ingest(self, scores):
        require(scores.ndim == 2 and scores.shape[1] == self.width
                and 0 < len(scores) <= 4 * TILE and scores.dtype == np.float64,
                'Sparse score shape')
        bound = np.array([h[0] if len(h) == self.capacity else 0.
                          for h, _ in self.heads])
        out = self.buffer[:scores.size].reshape(self.width, len(scores))
        kept, same, live = np.empty((3, self.width), dtype=np.int32)
        data = np.require(scores, requirements=('C', 'A'))
        require(self.kernel(len(data), self.width, data, bound, out, kept, same, live)
                == 1, 'Invalid sparse score')
        self.eligible += live
        self.submitted += int(kept.sum())
        self.equal += int(same.sum())
        for j, (head, spill) in enumerate(self.heads):
            # Equal scores fit only in spill. merge resets it if the cutoff rises.
            spill += int(same[j])
            if kept[j]:
                head, spill = merge(head, spill, out[j, :kept[j]], self.capacity)
            self.heads[j] = head, spill


def summarize(kernel, stream, n, ids, grades, *, trace=False, audit=None):
    """Mirror the frozen stream contract; only change how the frontier is built."""
    ids, grades = np.asarray(ids), np.asarray(grades)
    require(type(n) is int and n > 0 and ids.ndim == 1 and len(ids) > 0
            and ids.dtype.kind in 'iu' and ids.min() >= 0 and ids.max() < n
            and len(np.unique(ids)) == len(ids), 'Judgment ordinals')
    require(grades.shape == ids.shape and grades.dtype.kind in 'iu'
            and grades.min() >= 0 and grades.max() <= 3, 'Grades')
    order = ids.argsort()
    ids, grades = ids[order].astype(np.intp), grades[order]
    capacity = max(LIMIT, len(ids) + CUT) if trace else LIMIT
    at = found = sem = lex = 0
    for start, scores, v, u in stream:
        require(type(start) is int and start == at and scores.ndim == 2
                and at + len(scores) <= n and min(v, u) >= 0, 'Block coverage')
        if not at:
            width = scores.shape[1]
            state = Frontier(kernel, width, capacity)
            tracked = np.empty((len(ids), width))
        state.ingest(scores)
        at += len(scores)
        end = int(ids.searchsorted(at))
        tracked[found:end] = scores[ids[found:end] - start]
        found = end
        sem, lex = sem + v, lex + u
    require(at == n and found == len(ids), 'Incomplete scores')
    eligible = state.eligible.tolist()
    require(len(set(eligible[:-2])) == 1, 'Unexpected hybrid support drift')
    result = []
    for j, (unsorted, spill) in enumerate(state.heads):
        head = np.sort(unsorted)[::-1]
        metrics = readout(head, spill, tracked[:, j], grades, True)
        if trace:
            metrics['trace'] = ranks(head, spill, tracked[:, j], ids, grades, True)
        ties = {str(k): cutoff(head, spill, k) for k in (10, 50, 100, LIMIT)}
        result.append(dict(**metrics, eligible=eligible[j], ties=ties,
                           semantic_visits=sem if j != width - 1 else 0,
                           lexical_visits=lex if j != width - 2 else 0))
    if audit is not None:
        audit.update(positive=sum(eligible), submitted=state.submitted, equal=state.equal)
    return result
