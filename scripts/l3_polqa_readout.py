"""Rebind the private CPU packet to its original verified TRAIN population."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np

from l3_polqa_bank import SIZES, digest, frame, hashes, limits, validate
from l3_polqa_scores import ALPHA, experiment
from l3_supply import require


def unpack(raw, receipt):
    require(sha256(raw).hexdigest() == receipt['packet'] and len(raw) == receipt['size'],
            'Not the frozen packet')
    values = {}
    with np.load(BytesIO(raw), allow_pickle=False) as packet:
        require(sorted(packet.files) == ['document_k', 'document_w', 'query_k', 'query_w'],
                'Packet entries')
        for role, n in SIZES.items():
            k, w = packet[role + '_k'], packet[role + '_w']
            validate(k, w, role, n)
            stages = receipt['stages'][role]
            require(set(stages) == {'32', '256', str(n)}, 'Incomplete series')
            for end, meta in stages.items():
                require(hashes(k[:int(end)], w[:int(end)]) == meta['pins'], 'Prefix')
            values[role] = (k, w)
    return values


def run(path, receipt, pin):
    start = time.monotonic()
    require(path.is_absolute() and path.resolve() == path and path.is_file()
            and path.stat().st_size < 12 * 2 ** 20 and digest(receipt) == pin, 'Receipt')
    bank = unpack(path.read_bytes(), receipt)
    texts, layout, _, scope = frame()
    require(scope == receipt['scope'], 'Order')
    result = experiment(texts, layout, bank['query'], bank['document'])
    return dict(receipt=pin, alpha=ALPHA, metrics=result, **limits(start, 600))


if __name__ == '__main__':
    report = run(Path(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3])
    print(json.dumps(report, sort_keys=True, allow_nan=False))
