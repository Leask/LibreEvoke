"""Single-threaded, full-size ordinal test. No passage data, model or GPU."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from l3_dense_inventory import (
    BLOCK, Source, audit, contract, inspect, inventory, read_window, samples,
)
from l3_supply import require


def ordinals(count, extra, step):
    # Only the inserted positions are absent from the first-occurrence list.
    rows = np.arange(count)
    repeats = np.arange(1, extra + 1) * step
    expected = rows - np.minimum(rows // step, extra)
    expected[repeats] = np.arange(extra)
    return expected, np.delete(rows, repeats)


def check():
    start = time.monotonic()
    reports = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
    source = contract(*(reports.joinpath(f'l3-0-{name}.json').read_bytes()
                        for name in ('u3001', 'e3001')))
    count, unique = source.rows, source.unique
    extra = count - unique
    step = count // extra
    require((count, unique, step) == (2303643, 2301297, 981), 'Census drift')

    expected, first = ordinals(count, extra, step)
    raw, order = BytesIO(), sha256()
    raw.write(b'pid\ttext\n')
    for i, slot in enumerate(expected):
        pid = str(3 * i + 1).encode()
        order.update(pid + b'\0')
        raw.write(pid + b'\tT' + str(int(slot)).encode() + b'\n')
    spec = Source(raw.tell(), sha256(raw.getbuffer()).hexdigest(), order.hexdigest(),
                  count, unique, 0, 0)
    raw.seek(0)
    plan = inventory(raw, spec)
    mapping = inspect(plan, spec)
    require(np.array_equal(plan.slot, expected) and np.array_equal(plan.first, first),
            'Ordinal drift')
    replay = ((i, 'T' + str(int(k))) for i, k in enumerate(expected))
    sequence = audit(plan, replay, spec)
    chunks = 0
    for a in range(0, unique, BLOCK):
        b = min(a + BLOCK, unique)
        values = read_window(raw, plan, a, b)
        require(values == [f'T{i}' for i in range(a, b)], 'Offset mismatch')
        chunks += 1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = rss if sys.platform == 'darwin' else rss * 1024
    elapsed = time.monotonic() - start
    require(peak < 2 ** 31 and elapsed < 180, 'Synthetic budget')
    return dict(synthetic=True, positions=count, unique=unique, aliases=extra,
                chunks=chunks, last=unique % BLOCK, sample_starts=samples(unique),
                mapping=mapping, prefix_chain=sequence, bytes=spec.size,
                mapping_bytes=sum(x.nbytes for x in plan), peak_bytes=peak,
                seconds=elapsed, platform=sys.platform, numpy=np.__version__)


if __name__ == '__main__':
    print(json.dumps(check(), sort_keys=True))
