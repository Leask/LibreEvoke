"""Private TRAIN FIT coefficient: source projection and independent audit.

No CLI, model loading, unseen queries, score-based selection or persistence.
External custodians supply verified parents, files and separate terminal pins.
"""

from itertools import combinations
import math
from typing import NamedTuple

import numpy as np

from l3_dense_binding import Binding, FIT, bind, frame, measure
from l3_dense_inventory import inspect
from l3_query_frame import calibration_panel, check
from l3_query_frozen import encoder_key
from l3_query_grading import DOCUMENTS, QUESTIONS, parents
from l3_query_slots import WIDTH, request, subset_pin
from l3_query_vectors import pin
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_terminal import LEXICAL
from l3_visibility_run import records
from l3_wemm_stream import teacher_key


class Grid(NamedTuple):
    origin: str
    source: str
    binding: Binding

    def digest(self):
        x = self.binding
        arrays = (x.positions, x.slots, x.lexical)
        for a, dtype in zip(arrays, ('<i4', '<i4', '<f8'), strict=True):
            require(a.dtype.str == dtype and a.shape == (FIT, 5)
                    and a.flags.c_contiguous, 'Display shape')
        require(len(x.topics) == len(set(x.topics)) == FIT
                and len(np.unique(x.positions)) == FIT * 5, 'Display identities')
        return sha(encode(['L3.4j-grid', self.origin, self.source, x.topics,
                           *map(sha, arrays)]))

    def selection(self, ref):
        x = self.binding
        require(x.positions.min() >= 0 and x.positions.max() < ref.spec.rows
                and np.array_equal(ref.plan.slot[x.positions], x.slots), 'PID to slot')
        return request(ref, np.unique(x.slots).tolist())


def project(load, ref, lexical, tokenizer, probe, guard):
    """Only original ta3103 prefixes, no label files or new student forwards."""
    guard()
    draw, _ = parents(load('ta3103', 'receipt.json'), load('f3001', 'receipt.json'))
    spec = ref.spec
    require(draw['parents']['tf'] == LEXICAL and spec.rows == DOCUMENTS
            and draw['sources']['collection.tsv'] == spec.digest
            and draw['order']['documents'] == spec.order
            and inspect(ref.plan, spec) == ref.mapping, 'Document lineage')
    fit = frame(draw, load('ta3103', 'roles.json'), load('ta3103', 'inputs.json'),
                QUESTIONS, DOCUMENTS)
    panel = calibration_panel(draw, fit, load('source', 'qrels.train.tsv'),
                              load('source', 'queries.train.tsv'))
    check(panel)
    questions = dict(zip(panel.topics, panel.questions, strict=True))
    target = {p for row in fit.positions for p in row}
    docs = dict(records(ref.source, 0, spec.rows, spec.digest, spec.order, wanted=target))
    guard()
    binding = bind(fit, questions, docs, ref.plan, lexical, probe, tokenizer=tokenizer)
    grid = Grid(panel.origin, panel.pin, binding)
    selection = grid.selection(ref)
    for a in binding[1:]:
        a.flags.writeable = False
    guard()
    return panel, grid, selection


class Pins(NamedTuple):
    parents: str  # prior package, source, tokenizer and runtime approvals
    grid: str
    request: str
    seal: str
    projection: str
    query: str
    encoder: str

    def digest(self):
        require(all(type(v) is str and len(v) == 64 and len(bytes.fromhex(v)) == 32
                    for v in self), 'FIT pins')
        return sha(encode(['L3.4j-inputs', self]))


def _independent(grid, q, selection, docs, primary, guard):
    # Resolve the displayed positions by lookup, not a sorted-array join.
    lookup = {s: d for s, d in zip(selection.slots, docs, strict=True)}
    raw = np.empty((FIT, 5), dtype='<f8')
    precise = np.empty_like(raw)
    x = grid.binding
    for i in range(FIT):
        if i % 32 == 0:
            guard()
        for j, key in enumerate(x.slots[i]):
            d = lookup[int(key)]
            raw[i, j] = np.einsum('i,i->', q[i], d, dtype=np.float64, optimize=False)
            # A product of two finite binary32 coordinates fits in binary64.
            precise[i, j] = math.fsum(np.multiply(q[i], d, dtype=np.float64))

    def energy(channel):
        return math.fsum((a - b) ** 2 for row in channel for a, b in combinations(row, 2)) / 5.

    error = float(np.abs(precise - raw).max())
    require(error <= 1e-12 and sha(raw) == primary['dense_sha256']
            and sha(x.lexical) == primary['bm25_sha256'], 'Display score replay')
    d, b = energy(precise), energy(x.lexical)
    require(d > 0. and b > 0., 'Reference energies')
    beta = math.sqrt(d / b)
    for key, value in [('dense_energy', d), ('bm25_energy', b), ('beta', beta)]:
        require(math.isclose(value, primary[key], abs_tol=1e-12, rel_tol=1e-10),
                'Independent coefficient')
    return dict(max_dot_error=error, dense_energy=d, bm25_energy=b, beta=beta)


def receipt(pins, expected, ref, grid, query, meta, docs, guard):
    """Emit canonical private bytes. No approval follows from a self-hash."""
    guard()
    require(pins.digest() == expected and grid.digest() == pins.grid, 'FIT identity')
    selection = grid.selection(ref)
    require(selection.digest() == pins.request
            and subset_pin(pins.seal, selection, docs) == pins.projection, 'FIT documents')
    require(encoder_key(meta) == pins.encoder and
            teacher_key(meta['upstream_warmup']) == teacher_key(ref.teacher), 'WeMM contract')
    require(query.source == grid.source and pin(query) == pins.query and
            query.vectors.shape == (FIT, WIDTH) and len(query.lengths) == FIT and
            all(type(k) is int and 0 < k <= 1024 for k in query.lengths) and
            .998 <= query.floor <= 1.00001, 'FIT query')
    slots = np.asarray(selection.slots, dtype='<i4')
    q = query.vectors
    primary = measure(grid.binding, grid.binding.topics, q, sha(q), slots, docs, sha(docs))
    audit = _independent(grid, q, selection, docs, primary, guard)
    guard()
    return encode(dict(version='L3.4j', origin=grid.origin, order=ref.spec.order,
                       inputs=expected, seal=pins.seal, encoder=pins.encoder,
                       topics=FIT, positions=FIT * 5, slots=len(slots),
                       primary=primary, audit=audit)) + b'\n'


def verify(raw, *args):
    """Separate verifier replays from authenticated inputs, never from beta."""
    require(type(raw) is bytes and receipt(*args) == raw, 'Calibration replay')
    return sha(raw)
