"""Isolated custodian for five previously exposed document inputs per fit row."""

from base64 import b64decode, b64encode
from io import BytesIO
import json
import os

import numpy as np

from l3_lex_verify import raw
from l3_supply import require
from l3_supply_run import sha
from l3_train_replay import prior_codes
from l3_train_terminal import IDENTITY, projection


DRAW = 'f0f506bb03166623ff9e13d65adb2c484f4f142367b24cf4cdd8a234f08ec125'


def parent(root, run, pin):
    base = root / 'results' / run
    log = root / 'logs' / run
    receipt = raw(base / 'receipt.json')
    status = json.loads(raw(log.with_suffix('.exit.json')))
    require(sha(receipt) == pin and json.loads(raw(base / 'done.json')) == dict(sha256=pin)
            and not os.path.lexists(base / 'failure.json')
            and not os.path.lexists(log.with_suffix('.stop'))
            and status['code'] == 0 and status['cause'] is None
            and status['log_sha256'] == sha(raw(log.with_suffix('.log'))), 'Input terminal')
    return json.loads(receipt)['result']


def documents(data, draw):
    """Pinned minified [ [ [base64 x 6], [floats] ], ... ], not general JSON."""
    require(sha(data) == draw['files']['inputs.json'] and draw['fit'] == 2048
            and data.startswith(b'[[['), 'Input file')
    # The delimiter cannot occur inside a base64 field or an array of floats.
    start = 3
    spans = []
    for n in range(1, 257):
        end = data.index(b']],[[', start)
        spans.append((start, end))
        if n in (32, 256):
            pin = draw['prefixes'][str(n)]['inputs']
            require(sha(data[:end + 2] + b']') == pin, 'Input prefix')
        start = end + 5
    tokens = []
    for start, end in spans:
        fields = data[start:data.index(b'],[', start, end)].split(b',')
        require(len(fields) == 6, 'Document columns')
        for field in fields[1:]:
            token = b64decode(field[1:-1], validate=True)
            require(field == b'"' + b64encode(token) + b'"', 'Document encoding')
            tokens.append(token)
    return tokens


def project(load, draw, features):
    require(features['draw'] == DRAW and features['model'] == IDENTITY['model']
            and features['source'] == IDENTITY['source']
            and draw['sources']['collection.tsv'] == IDENTITY['corpus']
            and draw['order']['documents'] == IDENTITY['order'], 'Input lineage')
    tokens = documents(load('ta3103', 'inputs.json'), draw)
    parts = []
    for a, b in ((0, 32), (32, 256)):
        name = f'block-{a}-{b}.npz'
        data = load('tb3101', name)
        require(sha(data) == features['files'][name], 'Feature file')
        with np.load(BytesIO(data), allow_pickle=False) as group:
            require(group.files.count('dk') == group.files.count('dw') == 1, 'Features')
            k, w = group['dk'], group['dw']
            require(k.shape == w.shape == (b - a, 5, 192)
                    and k.dtype.str == '<i4' and w.dtype.str == '<f4', 'D192 columns')
            parts.append((k, w))
    keys, weights = (np.concatenate(v).reshape(-1, 192) for v in zip(*parts, strict=True))
    expected = prior_codes(tokens, keys, weights)
    order = sorted(range(len(tokens)), key=tokens.__getitem__)
    ptr = np.zeros(len(tokens) + 1, dtype='<i4')
    np.cumsum([len(tokens[i]) // 4 for i in order], out=ptr[1:])
    ids = np.frombuffer(b''.join(tokens[i] for i in order), dtype='<u4')
    out = BytesIO()
    np.savez(out, parent=IDENTITY['parent'], ptr=ptr, ids=ids,
             keys=keys[order], weights=weights[order])
    blob = out.getvalue()
    require(projection(blob, sha(blob)) == expected, 'Projection readback')
    return blob


def extract(root):
    """Private output only. The caller must pin the projection before its use."""
    draw = parent(root, 'ta3103', DRAW)
    features = parent(root, 'tb3101', IDENTITY['parent'])
    return project(lambda run, name: raw(root / 'results' / run / name), draw, features)
