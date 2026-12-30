"""Single-arm input contract. No source IDs, split keys or other signs."""

from base64 import b64decode, b64encode
from hashlib import sha256
import json
import math

from l3_blind_inputs import View
from l3_supply import require
from l3_visibility import CONTENT, ROLES


def serialize(view, offsets):
    raws = [view.query, *view.documents]
    return [[b64encode(x).decode('ascii') for x in raws], list(offsets)]


def restore(row, pair, mask):
    require(type(row) is list and len(row) == 2, 'Row')
    raw, offsets = row
    require(type(raw) is list and len(raw) == 6 and all(type(t) is str for t in raw),
            'Inputs')
    blobs = tuple(b64decode(t, validate=True) for t in raw)
    for i, x in enumerate(blobs):
        role = ROLES['document' if i else 'query']
        require(16 <= len(x) <= (CONTENT + 3) * 4 and len(x) % 4 == 0
                and x[:8] == b'\x02\0\0\0' + role.to_bytes(4, 'little')
                and x[-4:] == b'\x01\0\0\0', 'Token envelope')
    require(len(set(blobs[1:])) == 5 and type(offsets) is list
            and len(offsets) == 5 and all(type(v) is float and math.isfinite(v)
                                         and v >= 0 for v in offsets), 'Positions')
    require(type(pair) is list and len(pair) == 2 and len(mask) == 2
            and all(type(v) is int and abs(v) == m
                    for v, m in zip(pair, mask, strict=True)), 'Disclosure')
    view = View(blobs[0], blobs[1:], tuple(pair))
    require(serialize(view, offsets) == row, 'Noncanonical base64')
    return view, tuple(offsets)


def read(inputs, labels, mask, count):
    """Caller supplies only pinned bytes for the chosen rows and one arm."""
    rows, signs = json.loads(inputs), json.loads(labels)
    require(type(rows) is list and type(signs) is list
            and len(rows) == len(signs) == count > 0, 'Panel size')
    out = tuple(restore(row, sign, mask) for row, sign in zip(rows, signs, strict=True))
    require(len({v.query for v, _ in out}) == count, 'Repeated question')
    return out


def pinned(path, expected):
    require(path.resolve() == path and path.is_file(), 'Input file')
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, 'Input checksum')
    return raw
