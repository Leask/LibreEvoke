"""Document-only WeMM inventory. Never remove a position from the corpus."""

from hashlib import sha256
import json
import os
from typing import NamedTuple

import numpy as np

from l3_supply import require


WITNESSES = (
    'ed4f195df32603a5aa9dd4270108c446a75020ed7eed757467b4486ad860bb1f',
    '69c9db950d23a1184866a95d788b15c3d259c3e68281003206ad016391ea1eae',
)
WIDTH = 768
BLOCK = 512


class Source(NamedTuple):
    size: int
    digest: str
    order: str
    rows: int
    unique: int
    clipped: int
    trimmed: int


class Slots(NamedTuple):
    slot: np.ndarray
    first: np.ndarray
    offset: np.ndarray
    key: np.ndarray


def contract(text, teacher):
    for raw, pin in zip((text, teacher), WITNESSES, strict=True):
        require(sha256(raw).hexdigest() == pin, 'Summary receipt')
    u, e = json.loads(text), json.loads(teacher)
    origin = u['origins']['collection.tsv']
    doc = e['roles']['document']
    require(origin['sha256'] == e['sources']['collection.tsv']
            and u['corpus']['count'] == doc['count']
            and doc['unsafe'] == doc['prefix']['split_keys'] == 0, 'Corpus ancestry')
    return Source(origin['bytes'], origin['sha256'], e['order']['documents'],
                  doc['count'], doc['prefix']['unique'], u['corpus']['clipped'],
                  doc['trimmed'])


def field(line):
    pid, sep, data = line.partition(b'\t')
    require(sep and pid.isdigit(), 'PID')
    text = data.decode('utf8').strip()
    require(text, 'Empty document')
    return pid, text


def identity(prefix):
    return sha256(prefix.encode('utf8')).digest()


def inventory(stream, spec):
    """Only seek back on a duplicate digest; compare the actual input too."""
    require(stream.tell() == 0 and 0 < spec.unique <= spec.rows < 2 ** 31, 'Origin')
    slot = np.empty(spec.rows, dtype='<i4')
    first = np.empty(spec.unique, dtype='<i4')
    offset = np.empty(spec.unique, dtype='<i8')
    key = np.empty(spec.unique, dtype='V32')
    header = stream.readline()
    require(header.rstrip(b'\r\n') == b'pid\ttext', 'Header')
    source, order = sha256(header), sha256()
    seen = {}
    clipped = trimmed = 0
    previous = -1
    for i in range(spec.rows):
        pos = stream.tell()
        line = stream.readline()
        source.update(line)
        pid, text = field(line)
        value = int(pid)
        require(value > previous, 'PID order')
        previous = value
        order.update(pid + b'\0')
        prefix = text[:WIDTH]
        clipped += len(text) > WIDTH
        trimmed += prefix[-1].isspace()
        raw = identity(prefix)
        j = seen.get(raw)
        if j is None:
            j = len(seen)
            require(j < spec.unique, 'New input')
            seen[raw] = j
            first[j], offset[j], key[j] = i, pos, raw
        else:
            stream.seek(int(offset[j]))
            require(field(stream.readline())[1][:WIDTH] == prefix, 'Prefix collision')
            stream.seek(pos + len(line))
        slot[i] = j
    require(stream.tell() == spec.size and not stream.read(1)
            and source.hexdigest() == spec.digest and order.hexdigest() == spec.order,
            'Source identity')
    require((len(seen), clipped, trimmed) == (spec.unique, spec.clipped, spec.trimmed),
            'Prefix census')
    return Slots(slot, first, offset, key)


def inspect(plan, spec):
    """Every first occurrence has a slot and no alias points forward."""
    result = {}
    sizes = (spec.rows, spec.unique, spec.unique, spec.unique)
    types = ('<i4', '<i4', '<i8', '|V32')
    for name, array, n, dtype in zip(Slots._fields, plan, sizes, types, strict=True):
        require(array.shape == (n,) and array.dtype.str == dtype
                and array.flags.c_contiguous, 'Mapping type')
        result[name] = sha256(array).hexdigest()
    slot, first, offset, key = plan
    require(0 <= slot.min() and slot.max() < spec.unique
            and first[0] == 0 and first[-1] < spec.rows
            and (first[1:] > first[:-1]).all()
            and offset[0] > 0 and offset[-1] < spec.size
            and (offset[1:] > offset[:-1]).all(), 'Mapping bounds')
    require(np.array_equal(slot[first], np.arange(spec.unique))
            and (first[slot] <= np.arange(spec.rows)).all()
            and len(np.unique(key)) == spec.unique, 'First occurrence')
    for array in plan:
        array.flags.writeable = False
    return result


def audit(plan, rows, spec):
    """Exhaust the independent records() reader, including its terminal checks."""
    chain = sha256()
    total = 0
    for i, text in rows:
        require(i == total and total < spec.rows, 'Replay order')
        raw = identity(text[:WIDTH])
        require(plan.key[plan.slot[i]].tobytes() == raw, 'Replay mismatch')
        chain.update(raw)
        total += 1
    require(total == spec.rows, 'Incomplete replay')
    return chain.hexdigest()


def samples(size):
    """Disjoint midpoint windows over first-occurrence slots, not PID ordinals."""
    count = size // BLOCK
    require(count >= 16, 'Pilot population')
    return [((2 * i + 1) * count // 32) * BLOCK for i in range(16)]


def read_window(stream, plan, start, stop):
    """Check exact first-occurrence boundaries, including gaps left by aliases."""
    require(0 <= start < stop <= len(plan.key) and stop - start <= BLOCK, 'Window')
    texts = []
    for j in range(start, stop):
        pos = int(plan.offset[j])
        if j == start or plan.first[j] != plan.first[j - 1] + 1:
            stream.seek(pos - 1)
            require(stream.read(1) == b'\n', 'Line boundary')
        require(stream.tell() == pos, 'Offset')
        raw = field(stream.readline())[1][:WIDTH]
        require(identity(raw) == plan.key[j].tobytes(), 'Window identity')
        texts.append(raw)
    return texts


def restore(path, spec, hashes):
    require(path.resolve() == path and path.is_file(), 'Mapping path')
    with np.load(path, allow_pickle=False) as data:
        require(tuple(data.files) == Slots._fields, 'Mapping fields')
        plan = Slots(*(data[name] for name in Slots._fields))
    require(inspect(plan, spec) == hashes, 'Mapping fingerprint')
    return plan


def persist(path, plan, spec):
    hashes = inspect(plan, spec)
    with path.open('xb') as f:
        np.savez(f, **plan._asdict())
        f.flush()
        os.fsync(f.fileno())
    copy = restore(path, spec, hashes)
    for a, b in zip(plan, copy, strict=True):
        require(np.array_equal(a, b), 'Readback')
    return hashes


def prepare(root, out):
    """Private producer only; the supervisor owns locks, budgets and terminal."""
    from l3_visibility_run import records

    inputs = [root / 'results' / run / 'receipt.json' for run in ('u3001', 'e3001')]
    require(all(f.resolve() == f and f.is_file() for f in inputs), 'Summary path')
    spec = contract(*(f.read_bytes() for f in inputs))
    path = root / 'cache/t2' / spec.digest
    require(path.resolve() == path and path.is_file() and path.stat().st_size == spec.size,
            'Document source')
    with path.open('rb') as stream:
        plan = inventory(stream, spec)
    hashes = persist(out / 'mapping.npz', plan, spec)
    rows = records(path, 0, spec.rows, spec.digest, spec.order)
    sequence = audit(plan, rows, spec)
    starts = samples(spec.unique)
    with path.open('rb') as stream:
        for start in starts:
            read_window(stream, plan, start, start + BLOCK)
    return dict(source=spec._asdict(), mapping=hashes, sequence=sequence, starts=starts,
                witnesses=list(WITNESSES), prefix=WIDTH, vectors_bytes=spec.unique * 4096 * 4)
