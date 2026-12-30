"""Attribute real opposing flips along the path from eligible to refit."""

import numpy as np

from l1_encode import check
from l1174_signcredit import value
from l1184_setchoice import NEW

FIELDS = ('gain', 'loss', 'rescue', 'protected', 'other', 'both', 'either', 'one',
          'isolated', 'interaction', 'max_link', 'max_item')


def worlds(first, base, new):
    return tuple(value(a, b, first, True)[:, 0].astype(bool)
                 for a, b in [(base, base), (new, base), (base, new), (new, new)])


def concentration(items, links, mask):
    if not mask.any():
        return dict(max_link=0, max_item=0, links=0)
    _, sizes = np.unique(links[mask], return_counts=True)
    _, count = np.unique(items[mask, :2], return_counts=True)
    return dict(max_link=int(sizes.max()), max_item=int(count.max()), links=len(sizes))


def account(before, crossed, items, links):
    live, a, b, original = before
    zero, x, y, final = crossed
    check(np.array_equal(zero, original), 'Bridge mismatch')
    lost = original & ~final
    gained = final & ~original
    protect = original & live & ~(a & b)

    def w(m):
        return int(np.count_nonzero(m))

    single = w(x) + w(y) - 2 * w(original)
    interaction = w(original) + w(final) - w(x) - w(y)
    rec = dict(gain=w(gained), loss=w(lost), rescue=w(lost & ~live),
               protected=w(lost & protect), other=w(lost & live & ~protect),
               both=w(lost & x & y), either=w(lost & ~x & ~y), one=w(lost & (x ^ y)),
               isolated=single, interaction=interaction, **concentration(items, links, lost))
    check(rec['gain'] - rec['loss'] == single + interaction, 'Bridge identity')
    check(rec['loss'] == rec['rescue'] + rec['protected'] + rec['other'], 'Status')
    check(rec['loss'] == rec['both'] + rec['either'] + rec['one'], 'Endpoint class')
    return rec, lost


def summarize(rows, keys, scores, links):
    items = keys[rows, 1]
    first = items == items[:, :1]
    check((first[:, ::2] != first[:, 1::2]).all(), 'Endpoints')
    check((first | (items == items[:, 1:2])).all(), 'Different products')
    live, original = scores['live'][rows], scores['eligible'][rows]
    baseline = worlds(first, live, original)
    keep = baseline[0] & baseline[3] & ~(baseline[1] & baseline[2])
    records, masks = {}, []
    for k in NEW:
        after = scores[k][rows]
        bridge = worlds(first, original, after)
        stats, mask = account(baseline, bridge, items, links)
        back = worlds(first, after, original)
        check(np.array_equal(back[0] & ~back[3], bridge[3] & ~bridge[0]), 'Reverse gains')
        check(np.array_equal(back[1], bridge[2]) and np.array_equal(back[2], bridge[1]), 'Reverse arms')
        raw = worlds(first, live, after)
        for tag, (u, v, x, y) in [('eligible', baseline), (k, raw)]:
            s = int(v.sum()) + int(x.sum()) - 2 * int(u.sum())
            delta = int(y.sum()) - int(u.sum())
            stats[tag] = [delta, s, delta - s]
        records[k] = stats
        masks.append(mask)
    shared = np.logical_and.reduce(masks)
    union = np.logical_or.reduce(masks)
    return dict(arms=records, compensated=int(keep.sum()), shared=int(shared.sum()),
                shared_protected=int((shared & keep).sum()), union=int(union.sum()),
                concentration=concentration(items, links, shared),
                gate=all(r['loss'] > 0 and 2 * r['protected'] >= r['loss'] for r in records.values()))
