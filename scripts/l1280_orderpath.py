"""Exact endpoint-order interpolation, without an additional rounding step."""

from collections import defaultdict
from fractions import Fraction

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import score
from l1276_jointfloor import encode

ARMS = ('base', 'raw', 'bands', 'duals', 'global_max', 'oracle')
FIELDS = ('wins', 'net', 'private')
START = (Fraction(0), 0)
END = (Fraction(1), 0)


def crossings(a, b):
    """Every interior event in rational order, as reduced int64 pairs."""
    bound = max(abs(int(v)) for v in (*a, *b))
    check(4 * bound * bound < 2 ** 63, 'Integer range')
    i, j = np.triu_indices(len(a), 1)
    left, right = a[i] - a[j], b[i] - b[j]
    cross = ((left > 0) & (right < 0)) | ((left < 0) & (right > 0))
    num = abs(left[cross])
    den = num + abs(right[cross])
    common = np.gcd(num, den)
    # Fraction also merges simultaneous intersections exactly.
    events = {Fraction(int(p), int(q)) for p, q in zip(num // common, den // common, strict=True)}
    return [START[0], *sorted(events), END[0]]


def path(ids, w, a, b):
    events = crossings(a, b)
    num = np.array([v.numerator for v in events], dtype=np.int64)[:, None]
    den = np.array([v.denominator for v in events], dtype=np.int64)[:, None]
    val = (den - num) * a + num * b
    order = np.empty((2 * len(events) - 1, len(w)), dtype=int)
    keys = np.broadcast_to(ids, val.shape)
    order[::2] = np.lexsort((keys, val), axis=1)
    order[1::2] = np.lexsort((keys[:-1], np.broadcast_to(b, keys[:-1].shape), val[:-1]), axis=1)
    order[::2][val.max(1) == val.min(1)] = np.lexsort((ids, w))
    if np.all(a == a[0]) and np.all(b == b[0]):
        order[:] = np.lexsort((ids, w))

    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1].astype(float)) - w) / unit).astype(int)
    limit = min(int(.025 * w.sum() / unit), (cap.sum() - cap.max()) // 2)

    def take(c):
        return np.clip(limit - np.cumsum(c, axis=1) + c, 0, c)

    c = cap[order]
    moves = np.empty_like(c)
    np.put_along_axis(moves, order, take(c[:, ::-1])[:, ::-1] - take(c), axis=1)
    check(not moves.sum(1).any() and (abs(moves).sum(1) == 2 * limit).all(), 'Cost')
    changed = np.r_[0, 1 + np.flatnonzero(np.any(moves[1:] != moves[:-1], axis=1))]
    delta = moves[changed] * unit
    check(np.array_equal(w + delta, (w + delta).astype('e')), 'FP16')
    keys = [(events[j // 2], int(j % 2)) for j in changed]
    return keys, delta, len(events) - 2


def states(margins):
    win = int(all(x[0] > 0 for x in margins))
    loss = int(all(x[0] < 0 for x in margins))
    return np.array([win, win - loss, sum(int((x[1:] > 0).sum()) for x in margins)])


def episode(sides):
    current = [None, None]
    changes = defaultdict(list)
    for i, rows in enumerate(sides):
        for key, value in rows.items():
            changes[key].append((i, value))
    timeline = {}
    previous = None
    for key in sorted(changes):
        for i, value in changes[key]:
            current[i] = value
        result = states(current)
        if previous is None or not np.array_equal(previous, result):
            timeline[key] = result
        previous = result
    return timeline


def combine(traces):
    updates = defaultdict(lambda: np.zeros(3, dtype=int))
    updates[END]
    for history in traces:
        prev = np.zeros(3, dtype=int)
        for key, row in sorted(history.items()):
            updates[key] += row - prev
            prev = row
    current = np.zeros(3, dtype=int)
    points = []
    nodes = sorted({v for v, _ in updates})
    for t, end in zip(nodes, nodes[1:] + [None], strict=True):
        current = current + updates[t, 0]
        points.append((t, t, current))
        if end is not None:
            current = current + updates[t, 1]
            points.append((t, end, current))
    return points


def screen(front, floor):
    allowed = np.array([bool(np.all(row >= floor)) for _, _, row in front])
    widths = [hi - lo for lo, hi, _ in front]
    span = sum((w for w, ok in zip(widths, allowed, strict=True) if ok), Fraction(0))
    return dict(any=bool(allowed.any()), stable=bool(span > 0), length=float(span))


def encode_rows(traces):
    return np.array([[i, t.numerator, t.denominator, right, *row]
                     for i, history in enumerate(traces) for (t, right), row in sorted(history.items())],
                    dtype=np.int64)


def run_site(rows, bank, params):
    w, ids, priv, d = evidence(rows)
    steps, predictions = encode(ids, w, bank, params)
    signs = np.column_stack([rows['target'], -rows['target']]).reshape(-1, 1)
    contrast = np.concatenate([(signs * d)[:, None], rows['labels'][:, :, None] * priv], axis=1)
    level = np.rint(predictions[:, [4, 1]] * 2 ** 32).astype(np.int64)
    traces, work = [], []
    for r in range(len(rows['target'])):
        sides = []
        for j in (2 * r, 2 * r + 1):
            keys, delta, n = path(ids[j], w[j], *level[j])
            check(np.array_equal(delta[0], steps['bands'][j]), 'A action')
            check(np.array_equal(delta[-1], steps['duals'][j]), 'B action')
            work.append([n, len(keys)])
            value = (w[j] + delta) @ contrast[j].T
            changed = np.r_[0, 1 + np.flatnonzero(np.any(np.sign(value[1:]) != np.sign(value[:-1]), axis=1))]
            sides.append({keys[i]: value[i] for i in changed})
        traces.append(episode(sides))

    front = combine(traces)
    stats, _ = score(rows, {k: steps[k] for k in ARMS[:4]})
    counts = {k: np.array([v[f] for f in FIELDS]) for k, v in stats.items()}
    check(np.array_equal(counts['bands'], front[0][2]), 'A totals')
    check(np.array_equal(counts['duals'], front[-1][2]), 'B totals')
    table = np.stack([row for _, _, row in front])
    counts['global_max'] = table.max(0)
    counts['oracle'] = np.sum([np.max(list(h.values()), axis=0) for h in traces], axis=0)
    baseline, raw = counts['base'], counts['raw']
    floor = baseline + [1, 1, 0]
    floor[2] = max(floor[2], raw[2])
    strict = floor.copy()
    for k in ('bands', 'duals'):
        strict[:2] = np.maximum(strict[:2], counts[k][:2] + 1)
    eligible = table[table[:, 2] >= floor[2]]
    revised = {k: dict(zip(FIELDS, v.tolist(), strict=True)) for k, v in counts.items()}
    info = dict(learned=revised, crossings=int(np.sum(work, axis=0)[0]),
                allocations=int(np.sum(work, axis=0)[1]), knots=len(front) // 2 + 1,
                retained=eligible.max(0).tolist() if len(eligible) else None,
                improved=screen(front, [*floor[:2], 0]), protected=screen(front, floor),
                strict=screen(front, strict), movable=sum(len(h) > 1 for h in traces))
    return info, dict(level=level, events=encode_rows(traces), work=np.asarray(work, dtype=np.int64))
