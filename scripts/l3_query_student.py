"""Private development query bridge for the frozen L3.4 comparison.

One worker writes student batches, another replays them on CPU. The caller owns
the process exits, raw source projection and independently held receipt pins.
No FIT, teacher forward, labels, corpus loading or scheduling in this module.
"""

from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import numpy as np

import l3_query_capture as teacher
from l3_query_ledgers import ROLES, bind, head_pins
from l3_query_vectors import pin, sparse, student_inputs
from l3_supply import require
from l3_supply_run import ROOT, encode, sha
from l3_train_heads import trained
from l3_train_terminal import IDENTITY


VERSION = 'L3.4r'
FIELDS = (('keys', '<i4', (64,)), ('weights', '<f4', (64,)),
          ('vectors', '<f4', (2, 64, 128)), ('ties', '<i4', ()))
ROW = sum(np.dtype(dt).itemsize * int(np.prod(shape)) for _, dt, shape in FIELDS)


class Packet(NamedTuple):
    record: bytes
    body: bytes
    expected: str  # from the custodian, never the producing directory


def lexical(root):
    """Replay the pinned v3001 ICU proof without loading document postings."""
    from l3_lex_cache_run import WITNESS, verified
    from l3_lex_coverage import Probe, regex
    from l3_visibility_pilot import checked

    require(root == ROOT, 'Lexical root')
    evidence = verified('y3001', WITNESS)
    work = verified('w3001', evidence['parent'])
    spec = verified('v3001', work['parent'])
    lib = root / 'tmp/v3001/probe.so'
    require(sha(checked(lib)) == spec['build']['library']
            and regex.__version__ == spec['regex'], 'Query tokenizer')
    for name, digest in spec['build']['icu'].items():
        path = Path('/usr/lib/x86_64-linux-gnu') / name
        require(sha(path.read_bytes()) == digest, 'ICU dependency')
    return Probe(lib)


def cpu_tokenizer():
    from l3_visibility_pilot import tokenizer

    return tokenizer()[0]


def _panel(scope, frozen, read):
    require(scope.role in ROLES, 'Reuse FIT')
    row = scope.authorize(frozen)
    panel = read()
    scope.bind(panel, row)
    return panel


def _receipt(scope, result, inputs, body):
    n = len(result.terms)
    require(len(inputs) == n and len(body) == n * ROW
            and sha(encode(inputs)) == result.tokens, 'Prediction order')
    proof = dict(version=VERSION, scope=scope, identity=IDENTITY, tokens=result.tokens,
                 batches=(n + 7) // 8, output=pin(result), payload=sha(body))
    return encode(proof) + b'\n'


def capture(root, scope, frozen, read, guard):
    """Call the original query extractor once per batch. Never reload tb3101."""
    guard()
    panel = _panel(scope, frozen, read)
    probe = lexical(root)
    tok, predict = student_inputs(root.parent)
    stream, inputs = BytesIO(), []

    def forward(codes):
        count = len(codes)
        require(count == min(8, len(panel.topics) - len(inputs)) and count, 'Batch size')
        inputs.extend(map(sha, codes))
        values = predict(codes)
        for key, dt, shape in FIELDS:
            x = values[key]
            require(x.shape == (count, *shape) and x.dtype.str == dt, 'Batch layout')
            stream.write(x.tobytes())
        return values

    result = sparse(panel, tok, probe, forward, guard)
    body = stream.getvalue()
    record = _receipt(scope, result, inputs, body)
    guard()
    return record, body


def _student(root, scope, panel, packet, guard):
    n = len(panel.topics)
    raw, body, expected = packet
    require(type(raw) is bytes and sha(raw) == expected and type(body) is bytes
            and len(body) == n * ROW, 'Student envelope')
    offset, inputs = 0, []

    def replay(codes):
        nonlocal offset
        count = min(8, n - len(inputs))
        require(len(codes) == count and count, 'Replay schedule')
        inputs.extend(map(sha, codes))
        batch = {}
        for key, dt, shape in FIELDS:
            size = count * int(np.prod(shape))
            x = np.frombuffer(body, dt, count=size, offset=offset)
            batch[key] = x.reshape(count, *shape)
            offset += x.nbytes
        return batch

    result = sparse(panel, cpu_tokenizer(), lexical(root), replay, guard)
    require(offset == len(body) and _receipt(scope, result, inputs, body) == raw,
            'Student replay')
    return result


def receive(root, scope, frozen, read, student, dense, guard):
    """One CPU-only role; each packet requires its own external terminal pin."""
    guard()
    panel = _panel(scope, frozen, read)
    codes = _student(root, scope, panel, student, guard)
    vectors, meta = teacher.verify(scope, panel, *dense, guard, frozen=frozen)
    joined = bind(panel, codes, vectors, sparse_pin=pin(codes), dense_pin=pin(vectors))
    guard()
    return joined, meta


def readers(root, scopes, frozen, reads, students, teachers, guard):
    """Yield the exact roles, encoders and trained bank consumed by frozen.plan."""
    guard()
    require(tuple(s.role for s in scopes) == ROLES and all(
        len(x) == len(ROLES) for x in (reads, students, teachers)), 'Role inventory')
    for scope in scopes:
        scope.authorize(frozen)
    bank = trained(root)
    head_pins(bank)
    pairs = [receive(root, s, frozen, read, sp, dp, guard)
             for s, read, sp, dp in zip(scopes, reads, students, teachers, strict=True)]
    first, second = (x[0] for x in pairs)
    require(first.origin == second.origin and set(first.topics).isdisjoint(second.topics),
            'Role overlap')
    return (first, second), tuple(x[1] for x in pairs), bank
