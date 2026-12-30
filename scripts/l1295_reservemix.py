"""Sparse, label-assisted limits for replacing one query coordinate."""

import numpy as np

from l1_encode import check
from l1202_crosscodes import WIDTH

ARMS = ('drop', 'inside', 'query', 'document', 'union', 'free')
FIELDS = ('moves', 'word_a', 'word_b', 'gram_a', 'gram_b', 'common', 'necessary')
PILOT = 16


def reserve(full, ids, size=64):
    check(np.isfinite(full).all(), 'Nonfinite scores')
    values = full.copy()
    np.put_along_axis(values, ids, 0., axis=1)
    order = np.argsort(-values, axis=1, kind='stable')[:, :size]
    return np.where(np.take_along_axis(values, order, axis=1) > 0., order, -1).astype('i4')


def chunk(qs, model, tokenizer, ids, old):
    order = np.argsort(list(map(len, qs)), kind='stable')
    result = []
    for i in range(0, len(qs), 16):
        r = order[i:i + 16]
        pair = []
        for role, index in [('query', 0), ('document', 3)]:
            prefix = model.settings['prompts'][role]
            data = tokenizer([prefix + qs[j] for j in r], padding=True,
                             truncation=False, return_tensors='pt').to('cuda')
            check(data.input_ids.shape[1] <= 8192, 'Tokens')
            out = model(input_ids=data.input_ids, attention_mask=data.attention_mask, task=role)
            full = out['sentence_embedding'].float().cpu().numpy()
            check(np.array_equal(np.take_along_axis(full, ids[r], axis=1), old[r, index]), 'Role replay')
            pair.append(reserve(full, ids[r]))
        result.append(np.stack(pair, axis=1))
    return np.concatenate(result)[np.argsort(order)]


def choices(ids, w, shadow, df, gap, margins):
    """Return signed shift, donor and receiver atom (-1 for absent)."""
    donors = np.flatnonzero(w <= w.sum() * .025)
    check(len(donors) > 0, 'No donor')
    query, document = (x[x >= 0] for x in shadow)
    both = np.union1d(query, document)
    check(not np.intersect1d(ids, both).size, 'Not a reserve')
    floors = np.min(np.where(margins[:, 1:] > 0., margins[:, 1:], np.inf), axis=0)
    picks = []
    for name, receiver in zip(ARMS, ([-1], ids, query, document, both, both), strict=True):
        src = np.repeat(donors, len(receiver))
        dst = np.tile(receiver, len(donors))
        mass = w[src]
        if name == 'inside':
            merged = mass + np.tile(w, len(donors))
            legal = (ids[src] != dst) & (merged == merged.astype('e'))
        elif name in ('free', 'drop'):
            legal = np.ones_like(dst, dtype=bool)
        else:
            legal = (df[dst] > 0) & (df[dst] <= df[ids[src]])
        shift = (gap[dst] - gap[ids[src]]) * mass[:, None]
        legal &= (shift[:, 0] > 0.) & (shift[:, 1:] + floors > 0.).all(1)
        if not legal.any():
            picks.append((0., -1, -1))
            continue
        k = np.argmax(np.where(legal, shift[:, 0], -np.inf))
        picks.append((shift[k, 0], ids[src[k]], dst[k]))
    return np.array(picks)


def compare(base, radius, gain):
    """All arms include no-op. The envelope may choose controls by side."""
    m = base[:, :, :, 0]
    win = (m > 0.).all(2)
    control = np.maximum(radius, gain[:, :2].max(1)).reshape(-1, 1, 2)
    beyond = (m + control <= 0.).any((1, 2))
    rows = {}
    for name, d in zip(ARMS, gain.T, strict=True):
        repair = (m + d.reshape(-1, 1, 2) > 0.).all(2) & ~win
        common = repair.all(1)
        vals = [(d > 0.).sum(), *repair.sum(0), common.sum(), (common & beyond).sum()]
        rows[name] = dict(zip(FIELDS, map(int, vals), strict=True))
    check((gain[:, 4] == gain[:, 2:4].max(1)).all(), 'Union')
    check((gain[:, 5] >= gain[:, 4]).all(), 'Free')
    return rows


def evaluate(rows, shadow, df, base, radius):
    signs = np.column_stack([np.column_stack([rows['target'], -rows['target']]).ravel(),
                             rows['labels']])
    answer = []
    # The final zero row encodes the missing receiver for deletion.
    gap = np.zeros((WIDTH + 1, 3))
    for q, ids in enumerate(rows['qi']):
        main = q // 2 * 10
        side = main + 2 + 4 * (q % 2)
        gap.fill(0.)
        for k, j in enumerate([main, side, side + 2]):
            for t in (j, j + 1):
                gap[rows['di'][t], k] += signs[q, k] * (1 if t == j else -1) * rows['dw'][t]
        check(not gap[-1].any(), 'Padding')
        w = rows['qw'][q].astype(float)
        answer.append(choices(ids, w, shadow[q], df, gap, base[q // 2, :, q % 2]))
    picks = np.stack(answer)
    return compare(base, radius, picks[:, :, 0]), picks
