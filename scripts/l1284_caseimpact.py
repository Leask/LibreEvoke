"""Exact whole-episode influence on the paired direction diagnostic."""

from itertools import combinations

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1281_solidangle import decode

ARMS = ('first', 'second')
FIELDS = ('chosen', 'active', 'radius_w', 'radius_p', 'nonnegative_p', 'empty')
CHUNK = 64


def native(rows):
    w, _, _, d = evidence(rows)
    y = rows['target']
    sign = np.sign((w * d).sum(1)) * np.column_stack([y, -y]).reshape(-1)
    return decode(sign.astype(np.int8) + 1)[:, :2]


def summarize(gap, size):
    gap = gap.reshape(-1, 2)
    size = np.broadcast_to(size, gap.shape[:-1])
    use = size > 0
    scaled = gap[use] / size[use, None]
    return dict(count=len(use), empty=int((~use).sum()),
                nonnegative=(gap[use] >= 0).sum(0).tolist(),
                low=scaled.min(0).tolist() if use.any() else None,
                high=scaled.max(0).tolist() if use.any() else None)


def radius(parts):
    """Smallest destination-only deletion leaving a nonnegative sum."""
    total = parts.sum(0)
    remaining = total - np.sort(parts, axis=0).cumsum(0)
    return np.where(total >= 0, 0, (remaining >= 0).argmax(0) + 1)


def margins(source, base):
    # Four exact integer inequalities per signed axis and episode.
    s = source.astype(np.int32)
    g = np.concatenate([s - base, s - s[:, ::-1]], axis=-1)
    return g.transpose(2, 0, 1, 3).reshape(len(base), -1, 4)


def after_two(g, total, reward):
    """Group zero rows, but count every distinct omitted pair."""
    active = g[np.any(g, axis=(1, 2))]
    m, n = len(active), len(g) - len(active)
    indices = np.array(list(combinations(range(m), 2)), dtype=int).reshape(-1, 2)
    masks = []
    for start in range(0, len(indices), CHUNK):
        a, b = indices[start:start + CHUNK].T
        masks.append(((total - active[a] - active[b]) > 0).all(-1))
    masks.extend([((total - active) > 0).all(-1), (total > 0).all(-1)[None]])
    repeat = np.array([1] * len(indices) + [n] * m + [n * (n - 1) // 2])
    u = np.concatenate(masks).astype(np.int32)
    values = np.column_stack([u @ reward, u.sum(1)])
    out = np.repeat(values, repeat, axis=0)
    check(len(out) == len(g) * (len(g) - 1) // 2, 'Origin pairs')
    return summarize(out[:, :2], out[:, 2])


def measure(source, dest, base):
    g = margins(source, base)
    total = g.sum(0, dtype=np.int32)
    current = (total > 0).all(-1).astype(np.int32)
    one = ((total - g) > 0).all(-1).astype(np.int32)
    d = dest.astype(np.int32)
    v = (d - d[:, ::-1]).reshape(len(current), -1, 2)
    parts = v.reshape(len(current), -1)
    reward = v.sum(1, dtype=np.int32)
    original = (current @ parts).reshape(-1, 2)
    full = original.sum(0)
    single = (one @ parts).reshape(len(one), -1, 2)
    origin = single.sum(1)
    mixed = origin[:, None] - single
    size = int(current.sum())
    n = len(original)
    i, j = np.triu_indices(n, 1)
    both = full - original[i] - original[j]
    sizes = one.sum(1)
    summaries = dict(origin=summarize(origin, sizes),
                     dest=summarize(full - original, size),
                     two_origin=after_two(g, total, reward),
                     two_dest=summarize(both, size),
                     mixed=summarize(mixed, np.repeat(sizes, n)))
    count = sum(x['count'] for x in summaries.values())
    t = len(one) + n
    check(count == t * (t + 1) // 2, 'All subsets')
    rw, rp = radius(original).tolist()
    info = dict(chosen=size, active=int(g.any((1, 2)).sum()), radius_w=rw, radius_p=rp,
                nonnegative_p=sum(x['nonnegative'][1] for x in summaries.values()),
                empty=sum(x['empty'] for x in summaries.values()))
    stable = bool(size and full[1] < 0 and not info['nonnegative_p'] and not info['empty'])
    return info, dict(original=full.tolist(), strata=summaries, stable=stable)


def run_site(source, dest, base):
    tables, learned = {}, {}
    for arm, s, t in zip(ARMS, source, dest, strict=True):
        learned[arm], tables[arm] = measure(decode(s)[..., :2], decode(t)[..., :2], base)
    return dict(learned=learned, tables=tables, stable=all(t['stable'] for t in tables.values()))
