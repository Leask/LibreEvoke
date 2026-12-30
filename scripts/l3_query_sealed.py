"""Document-only offer after the approved FIT seal. No text on the scoring side."""

from io import BytesIO
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

import l3_query_corpus as sparse
from l3_dense_batches import windows
from l3_dense_inventory import BLOCK, inspect
from l3_dense_pilot import read
from l3_dense_readout import Corpus, check_vectors
from l3_query_load import WIDTH, bound
from l3_supply import require
from l3_supply_run import encode, sha
from l3_wemm_stream import layout


class File(NamedTuple):
    path: str
    checksum: str
    matrix: str


class Offer(NamedTuple):
    slot: bytes
    first: bytes
    summary: bytes
    files: tuple

    def parents(self, previous):
        """Retain all prior approvals; this digest must be frozen externally."""
        require(type(previous) is str and len(previous) == 64 and len(bytes.fromhex(previous)) == 32
                and type(self.files) is tuple and all(type(f) is File for f in self.files)
                and all(type(b) is bytes for b in self[:3]), 'Offer format')
        pins = tuple(map(sha, self[:3]))
        return sha(encode(['L3.4n', previous, pins, self.files]))


def issue(ref, segments, summary, seal, guard):
    """Custodian only. Use the independently verified chain, never rebuild the seal."""
    guard()
    data = encode(summary)
    require(sha(data) == seal and summary['anchor'] == ref.anchor
            and summary['order'] == ref.spec.order and summary['slots'] == ref.spec.unique
            and summary['rows'] == ref.spec.rows and segments
            and summary['tail'] == segments[-1].pin
            and inspect(ref.plan, ref.spec) == ref.mapping, 'Document lineage')
    rest, at, _, owners = layout(ref, segments)
    require(at == len(rest), 'Incomplete coverage')
    files = []
    for a, b in windows(ref.spec.unique):
        guard()
        folder, pin = owners[a]
        path = folder / f'document-{a:07d}.npy'
        side = read(path.with_suffix('.json'))
        require(sha(side) == pin, 'Owner manifest')
        meta = json.loads(side)
        row = meta['row']
        require(row['start'] == a and row['count'] == b - a, 'Window')
        output = row['chars']['output'] if folder == ref.pilot else row['output']
        files.append(File(str(path), meta['vector'], output))
    offer = Offer(ref.plan.slot.tobytes(), ref.plan.first.tobytes(), data, tuple(files))
    require(sha(offer.slot) == ref.mapping['slot'] and sha(offer.first) == ref.mapping['first']
            and layout(ref, segments)[3] == owners, 'Custody changed')
    guard()
    return offer


def _matrix(entry, a, b):
    path = Path(entry.path)
    require(path.name == f'document-{a:07d}.npy'
            and path.resolve() == path and path.is_file()
            and 0 < path.stat().st_size - 4 * WIDTH * (b - a) <= 65536, 'Window file')
    blob = read(path)
    require(sha(blob) == entry.checksum, 'Window bytes')
    source = BytesIO(blob)
    values = np.load(source, allow_pickle=False)
    require(source.tell() == len(blob), 'Trailing data')
    check_vectors(values, (b - a, WIDTH), entry.matrix)
    return values


def _stream(offer, ref, guard):
    """Seal is logical; the first three physical windows are not three blocks."""
    slots = len(ref.first)
    prefix = np.empty((BLOCK, WIDTH), dtype='<f4')
    seen = 0
    for (a, b), f in zip(windows(slots), offer.files, strict=True):
        guard()
        x = _matrix(f, a, b)
        if a < BLOCK:
            prefix[a:b] = x
            if b < BLOCK:
                continue
            a, x = 0, prefix
        require(a == seen and sha(x) == ref.vectors[a // BLOCK], 'Logical block')
        x.flags.writeable = False
        seen = b
        yield a, x
    require(seen == slots, 'Stream coverage')
    guard()


def receive(offer, previous, parents, seal, guard):
    """Only the immutable mapping and approved vector windows enter grading."""
    guard()
    require(offer.parents(previous) == parents and sha(offer.summary) == seal, 'Offer pins')
    doc = json.loads(offer.summary)
    require(encode(doc) == offer.summary
            and set(doc) == {'anchor', 'tail', 'order', 'slots', 'rows', 'vectors'},
            'Seal schema')
    mapping = dict(slot=sha(offer.slot), first=sha(offer.first))
    ref = Corpus(doc['order'], np.frombuffer(offer.slot, '<i4'), np.frombuffer(offer.first, '<i4'),
                 mapping, tuple(doc['vectors']))
    bound(ref, doc, seal, mapping)
    guard()
    return ref, _stream(offer, ref, guard)


def produce(root, proof, expected, study, roles, bank, offer, guard, *,
            previous, parents, seal, calibration, accepted_pin, inputs, encoders):
    """The scorer has no parameter for a substitute vector iterator."""
    ref, source = receive(offer, previous, parents, seal, guard)
    complete = False

    def checked():
        nonlocal complete
        yield from source
        complete = True

    result = sparse.produce(root, proof, expected, study, roles, bank, ref, checked(), guard,
                            calibration=calibration, accepted_pin=accepted_pin, inputs=inputs,
                            seal=seal, parents=parents, encoders=encoders)
    require(complete and offer.parents(previous) == parents, 'Signed EOF')
    guard()
    return result
