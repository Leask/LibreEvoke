"""Private WeMM query handoff. The supervisor authenticates the scope and exit.

Never infer a source or approval from the artifact being checked. No path
discovery, launch, grading, document reading or calibration fitting here.
"""

from hashlib import sha256
import json
from typing import NamedTuple

import numpy as np

from l3_dense_teacher import Teacher
from l3_query_frame import SIZES, check
from l3_query_frozen import approved, encoder_key
from l3_query_vectors import Dense, _unit, dense, pin, teacher_inputs
from l3_supply import require
from l3_supply_run import encode, sha
from l3_wemm_stream import teacher_key


VERSION = 'L3.4q'
# Sorted union of the pinned 9B tokenizer's added tokens and the media markers.
MARKERS = 'dd436e9dad5516e13de82a7250a91abe1e34172adbdb50b0f23f41d3090ccc0f'


def development_grant(role, document, calibration, frozen):
    """Shared gate for the source custodian and both development encoders."""
    require(role in ('depth', 'general'), 'Development only')
    require(type(document) is str and len(document) == 64
            and len(bytes.fromhex(document)) == 32, 'Document identity')
    require(calibration is not None and frozen is not None, 'Frozen calibration')
    raw, inputs, seal, order = frozen
    row = approved(raw, accepted=calibration, inputs=inputs, seal=seal, order=order)
    # Reconstruct encoder_key from the independent document pin before
    # opening a development panel or instantiating the GPU teacher.
    key = sha(encode(['query', 'processor(text=text)', MARKERS, document]))
    require(row['encoder'] == key, 'Calibration teacher')
    return row


class Scope(NamedTuple):
    role: str
    source: str  # independently approved projected panel
    document: str  # teacher_key of the accepted document reference
    calibration: str | None  # approved coefficient receipt, development only

    def authorize(self, frozen):
        require(self.role in SIZES and all(
            type(k) is str and len(k) == 64 and len(bytes.fromhex(k)) == 32
            for k in (self.source, self.document)), 'Teacher scope')
        if self.role == 'fit':
            require(self.calibration is None and frozen is None, 'FIT only')
            return None
        return development_grant(self.role, self.document, self.calibration, frozen)

    def bind(self, panel, row):
        check(panel)
        require(panel.role == self.role and panel.pin == self.source
                and (row is None or panel.origin == row['origin']), 'Teacher panel')

    def encoder(self, meta, row):
        key = encoder_key(meta)
        require(teacher_key(meta['upstream_warmup']) == self.document
                and meta['markers'] == MARKERS and (row is None or key == row['encoder']),
                'Teacher lineage')
        return key


class Transcript:
    """Frame one event per processor window and per actual forward call."""

    def __init__(self, scope, encoder):
        self.state = sha256(encode([VERSION, scope, encoder]))
        self.calls = 0

    def window(self, texts, lengths):
        self.state.update(encode(['check', texts, lengths]))

    def forward(self, texts, role, rows):
        require(role == 'query' and 1 <= len(texts) <= 4, 'Query batch')
        _unit(rows, len(texts))
        self.state.update(encode([role, texts, sha(rows.tobytes())]))
        self.calls += 1


def capture(scope, read_panel, model, guard, *, frozen=None):
    """GPU worker. Only the caller's single, authorized role may be projected."""
    guard()
    row = scope.authorize(frozen)
    panel = read_panel()
    scope.bind(panel, row)
    teacher, markers, meta = teacher_inputs(model)
    require(sha(encode(sorted(markers))) == MARKERS, 'Teacher markers')
    events = Transcript(scope, scope.encoder(meta, row))
    solos = []
    first = True

    def processor(texts):
        lengths = teacher.check(texts)
        events.window(texts, lengths)
        return lengths

    def forward(texts, role):
        values = teacher.encode(texts, role)
        events.forward(texts, role, values)
        # The singleton in the last depth window belongs to the main matrix.
        if first and len(texts) == 1:
            solos.append(values.tobytes())
        return values

    def sync():
        nonlocal first
        teacher.sync()
        first = False

    traced = Teacher(forward, sync, teacher.predict, processor)
    result = dense(panel, traced, markers, guard)
    require(len(solos) == 2 and result.source == scope.source, 'Solo probes')
    body = b''.join((result.vectors.tobytes(), *solos))
    record = dict(version=VERSION, scope=scope, meta=meta, lengths=result.lengths,
                  schedule=result.schedule, floor=result.floor, query=pin(result),
                  trace=events.state.hexdigest(), calls=events.calls, body=sha(body))
    guard()
    return encode(record) + b'\n', body


def _replay(scope, panel, encoder, result, solos, guard):
    """Revisit the returned rows in L2.70a order, not the writer's schedule."""
    audit = Transcript(scope, encoder)
    texts = panel.questions
    n = len(texts)
    boundaries = sorted({0, 32, 256, *range(512, n, 512), n})
    schedule = []
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        guard()
        audit.window(texts[a:b], result.lengths[a:b])
        order = np.argsort(list(map(len, texts[a:b])), kind='stable') + a
        for i in range(0, b - a, 4):
            ids = order[i:i + 4]
            audit.forward([texts[j] for j in ids], 'query', result.vectors[ids])
            schedule.append(ids.tolist())
        if a == 0:
            for i in range(2):
                audit.forward([texts[i]], 'query', solos[i:i + 1])
    require(sha(encode(schedule)) == result.schedule, 'Query permutation')
    return audit


def verify(scope, panel, record, body, expected, guard, *, frozen=None):
    """Separate CPU reader. No second model invocation or vector normalization."""
    guard()
    row = scope.authorize(frozen)
    scope.bind(panel, row)
    require(type(record) is bytes and sha(record) == expected, 'Query receipt')
    info = json.loads(record)
    require(encode(info) + b'\n' == record and info['version'] == VERSION
            and tuple(info['scope']) == scope, 'Query envelope')
    key = scope.encoder(info['meta'], row)
    n = len(panel.topics)
    lengths = tuple(info['lengths'])
    require(len(lengths) == n and all(type(v) is int and 0 < v <= 1024 for v in lengths),
            'Rendered lengths')
    require(type(body) is bytes and len(body) == (n + 2) * 4096 * 4
            and sha(body) == info['body'], 'Query bytes')
    vectors = np.frombuffer(body, dtype='<f4').reshape(n + 2, 4096)
    _unit(vectors, n + 2)
    solos = vectors[n:]
    floor = float((solos.astype(float) * vectors[:2]).sum(1).min())
    require(floor >= .998 and floor == info['floor'], 'Query probes')
    result = Dense(scope.source, vectors[:n], lengths, info['schedule'], floor)
    audit = _replay(scope, panel, key, result, solos, guard)
    require(audit.calls == info['calls'] and audit.state.hexdigest() == info['trace'],
            'Teacher placement')
    require(pin(result) == info['query'], 'Query binding')
    guard()
    return result, info['meta']
