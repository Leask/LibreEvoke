"""Map pooled query activations to their first winning token."""

import numpy as np

from l1_encode import check


def trace(ids, index, value, gate, returned):
    """One masked query at a time; token and atom axes are disjoint."""
    check(len(np.unique(ids)) == len(ids) and len(ids) > 0, 'Repeated slot')
    check(index.shape == value.shape and index.ndim == 2, 'Token shape')
    check(np.all((index >= 0) & (index < len(gate))), 'Token IDs')
    check(np.all((ids >= 0) & (ids < len(gate))), 'Slot IDs')
    check(np.isfinite(value).all(), 'Nonfinite activation')
    lookup = np.full(len(gate), -1, dtype=np.int32)
    lookup[ids] = np.arange(len(ids))
    dest = lookup[index]
    token, col = np.where((value > 0.) & (dest >= 0))
    hit, amount = dest[token, col], value[token, col].astype('f')
    peak = np.zeros(len(ids), dtype='f')
    np.maximum.at(peak, hit, amount)
    check((peak > 0.).all(), 'Unmatched slot')
    weight = (peak * gate[ids].clip(min=0.)).astype('e').astype('f')
    check((weight > 0.).all() and np.array_equal(weight, returned[ids]), 'Gate replay')
    won = amount == peak[hit]
    first = np.full(len(ids), len(index), dtype=np.int32)
    np.minimum.at(first, hit[won], token[won])
    check((first < len(index)).all(), 'Missing winner')
    near = np.abs(token - first[hit]) <= 2
    total = np.bincount(hit, amount)
    local = np.bincount(hit, amount * near)
    depth = np.bincount(hit)
    tied = np.bincount(hit[won]) > 1
    pos = first / max(1, len(index) - 1)
    stats = np.column_stack((peak / total, local / total, np.log1p(depth), pos, tied))
    return first, stats.astype('f')


def check_rows(selected, ids, slots, weight, origin, owners, h):
    valid = weight > 0.
    check(len(np.unique(ids)) == len(ids) == len(selected), 'Inventory')
    check(np.all((origin >= 0) == valid), 'Padding')
    check(origin[valid].max() < len(h) and np.unique(origin[valid]).size == len(h), 'Coverage')
    check(np.array_equal(owners[origin[valid]], np.where(valid)[0]), 'Crossed query')
    check(np.all(np.isfinite(h)), 'State')
    weak = np.argsort(weight[:, :64], axis=1, kind='stable')[:, :16]
    anchor = np.ones((len(ids), 64), dtype=bool)
    np.put_along_axis(anchor, weak, False, axis=1)
    referenced = np.zeros(len(h), dtype=bool)
    referenced[origin[:, :64][anchor]] = True
    tail = origin[:, 64:][valid[:, 64:]]
    check(np.all(slots[valid] >= 0), 'Negative atom')
    return int((~referenced[tail]).sum())
