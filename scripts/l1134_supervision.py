"""Count transfer supervision on assigned development slates only."""

from hashlib import sha256

import numpy as np
import pyarrow.parquet as pq

from l1_encode import check
from l13_data import GAINS
from l14_data import US, raw

ORDER = 'ICSE'


def decode(bank, source):
    wanted = {(q, p) for q, row in bank for p in row}
    check(len(wanted) == 8 * len(bank) and all(len(row) == 8 for q, row in bank), 'Slate size')
    labels = {}
    for q, p, y in source:
        if (q, p) not in wanted:
            continue
        check((q, p) not in labels and y in GAINS, 'Invalid label')
        labels[q, p] = ORDER.index(y)
    check(set(labels) == wanted, 'Incomplete judgments')
    check(list(sorted(GAINS, key=GAINS.get)) == list(ORDER), 'Grade order')
    return np.array([[labels[q, p] for p in row] for q, row in bank], dtype=np.uint8)


def judgments(bank):
    filters = US[:1] + [('split', '=', 'train'), ('small_version', '=', 0),
                        ('query_id', 'in', [q for q, row in bank]),
                        ('product_id', 'in', [p for q, row in bank for p in row])]
    cols = ['query_id', 'product_id', 'esci_label']
    t = pq.read_table(raw('examples'), filters=filters, columns=cols, use_threads=False)
    return decode(bank, zip(*t.to_pydict().values(), strict=True))


def fingerprint(y):
    return sha256(np.ascontiguousarray(y, dtype=np.uint8).tobytes()).hexdigest()


def supply(y):
    check(y.ndim == 2 and y.shape[1] == 8 and np.isin(y, np.arange(4)).all(), 'Codes')
    counts = (y[:, :, None] == np.arange(4)).sum(1)
    # Pair unlike grades, never using more than the minority supply.
    disjoint = np.minimum(4, 8 - counts.max(1))
    n = ((y[:, :, None] > y[:, None, :]).sum((1, 2))).astype(np.int64)
    check(np.array_equal(n * 2, 64 - (counts ** 2).sum(1)), 'Pair accounting')
    exact = counts[:, 3] * (8 - counts[:, 3])
    return dict(n=len(y), labels=fingerprint(y), grades=dict(zip(ORDER, counts.sum(0).tolist())),
                strict=int(n.sum()), exact=int(exact.sum()), lower=int((n - exact).sum()),
                disjoint=int(disjoint.sum()), at_least=[int((disjoint >= i).sum()) for i in range(1, 5)],
                effective=float(n.sum() ** 2 / max(n @ n, 1)))


def budget(records):
    low = np.min([v['at_least'] for v in records], axis=0)
    return 2 if low[1] >= 256 else int(low[0] >= 256)
